"""Exercise the checked-in notebook cells, with all report I/O under tmp_path."""
import json
import math
import os
import sys
import warnings
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
BOOK = ROOT / "data/raw/TelCo-QA-Dataset.xlsx"
YAMA_REVISION = "9e9174fc43f93cb01a05989d9f0f0c8465b1ee91"


def cell(metric, index):
    path = ROOT / f"notebooks/Metric{metric}.ipynb"
    return "".join(json.loads(path.read_text(encoding="utf8"))["cells"][index]["source"])


def v5_namespace(tmp_path):
    pytest.importorskip("regex")
    pytest.importorskip("tqdm")
    ns = {}
    exec(compile(cell(1, 7), "Metric1.ipynb[7]", "exec"), ns)
    ns["OUTPUT_DIR"] = tmp_path / "reports"
    return ns


def cached_v5_namespace(tmp_path):
    import fasttext
    import numpy as np
    from importlib.metadata import version

    assert sys.version_info[:2] == (3, 12)
    assert np.__version__ == "1.26.4" and version("fasttext-wheel") == "0.9.2"
    ns = v5_namespace(tmp_path)
    ns["download_and_extract_models"] = lambda: tuple(
        fasttext.load_model(os.environ[key]) for key in ("TELCO_FTN", "TELCO_FTR")
    )
    return ns


@pytest.mark.skipif(os.getenv("TELCO_INDICLID") != "1", reason="opt in to local FTN/FTR inference")
def test_v5_smoke(tmp_path):
    ns = cached_v5_namespace(tmp_path)
    path = tmp_path / "smoke.csv"
    pd.DataFrame({"text": [
        "తెలుగు భాష", "This is a simple English sentence",
        "मुझे किताबें पढ़ना पसंद है", "nenu intiki velthunnanu",
        "తెలుగు team", None,
    ]}).to_csv(path, index=False)
    records, _, segments, summary = ns["run_metric"](path)
    assert len(records) == 6
    assert list(segments.model_type) == ["ScriptRule", "FTR", "FTN", "FTR", "ScriptRule", "FTR"]
    model_rows = segments[segments.model_type.isin(["FTN", "FTR"])]
    # Raw FastText scores can slightly exceed 1. Preserve them as returned by V5.
    assert model_rows.model_confidence.map(math.isfinite).all()
    assert model_rows.prediction_accepted.all()
    # Snapshot of model behavior, not gold labels.
    assert list(model_rows.raw_model_label) == ["eng_Latn", "mai_Deva", "tel_Latn", "guj_Latn"]
    assert summary["language_segment_count"] == 6
    print(model_rows[["model_type", "raw_model_label", "model_confidence", "prediction_accepted"]])


@pytest.mark.skipif(os.getenv("TELCO_INDICLID") != "1", reason="opt in to local FTN/FTR inference")
def test_v5_cached(tmp_path):
    ns = cached_v5_namespace(tmp_path)
    records, _, segments, summary = ns["run_metric"](BOOK)
    assert len(records) == 7223
    assert len(segments) == summary["language_segment_count"]
    assert "FTR" in set(segments.model_type)
    print(summary["descriptive_measures"])


def test_v5_workbook_scripts(tmp_path):
    """Measure model-independent outputs only. Never infer language from the stub."""
    ns = v5_namespace(tmp_path)
    abstain = SimpleNamespace(predict=lambda text, k: ([], []))
    ns["download_and_extract_models"] = lambda: (abstain, abstain)
    records, tokens, segments, summary = ns["run_metric"](BOOK)
    measures = summary["descriptive_measures"]
    print("Script baseline", len(records), len(tokens), len(segments),
          {k: v for k, v in measures.items() if "script" in k or "unicode" in k})
    assert (len(records), len(tokens), len(segments)) == (7223, 84509, 11722)
    assert measures["script_character_detection_coverage_pct"] == 100
    assert measures["declared_script_agreement_pct"] == 100
    assert measures["unicode_text_validity_pct"] == 100
    assert measures["declared_script_evaluable_record_count"] == 7223


def test_v5_profile(tmp_path):
    ns = v5_namespace(tmp_path)

    def model(label, confidence):
        return SimpleNamespace(predict=lambda text, k: (["__label__" + label], [confidence]))

    ns["download_and_extract_models"] = lambda: (
        model("hin_Deva", 0.59), model("eng_Latn", 0.60)
    )
    path = tmp_path / "sample.csv"
    pd.DataFrame({"text": ["తెలుగు team. hello", "हिन्दी", None]}).to_csv(path, index=False)
    records, tokens, segments, summary = ns["run_metric"](path)
    assert (len(records), len(tokens), len(segments)) == (3, 4, 4)
    assert list(segments.model_type) == ["ScriptRule", "FTR", "FTR", "FTN"]
    assert list(segments.predicted_language) == ["Telugu", "English", "English", "Unknown"]
    measures = summary["descriptive_measures"]
    assert measures["model_segment_prediction_coverage_pct"] == pytest.approx(200 / 3)
    assert measures["identified_language_segment_coverage_pct"] == 75
    assert measures["mean_confidence_of_accepted_model_segments"] == pytest.approx(0.60)
    assert summary["methodology"]["composite_score"] is None
    assert not ns["predict_segment"](model("unsupported", 1), "word", "FTR")["prediction_accepted"]


def run_yama(tmp_path, frame, agent, labelled, target):
    pytest.importorskip("tqdm")
    path = tmp_path / "input.csv"
    frame.to_csv(path, index=False)
    # Only substitute the Colab file transport, output root and injected provider.
    source = cell(5, 2)
    for original, replacement in [
        ("from google.colab import files", "# injected files"),
        ("import thx01", "# preloaded agent"),
        ('OUTPUT_BASE = Path("/content/metric05_results")', "OUTPUT_BASE = reports"),
    ]:
        assert source.count(original) == 1
        source = source.replace(original, replacement)
    prompts = iter(["topic" if labelled else "", target])
    ns = dict(agent=agent, reports=tmp_path / "reports",
              files=SimpleNamespace(upload=lambda: {str(path): None}, download=lambda _: None))
    def answer(prompt):
        value = next(prompts)
        return ns["discovered_domains"][0] if value is None else value
    ns["input"] = answer
    with warnings.catch_warnings():
        exec(compile(source, "Metric5.ipynb[2]", "exec"), ns)
    assert ns["zip_path"].is_file()
    return ns


class FixtureAgent:
    def system_one(self, text, questions):
        return {"answers": {"domain": {"choice": text, "confidence": 0.8}}}

    def predict_batch(self, texts, questions, batch_size):
        raise RuntimeError("Exercise the notebook's single-record fallback")


def test_domain_workbook_arithmetic():
    """Exercise only the notebook distribution block on all original topic labels."""
    import numpy as np

    source = cell(5, 2)
    start = source.index("domain_counts = primary_df")
    end = source.index("agreement = None", start)
    frame = pd.read_excel(BOOK, usecols=["topic"]).rename(columns={"topic": "primary_domain"})
    ns = dict(pd=pd, np=np, primary_df=frame, primary_target="General")
    exec(compile(source[start:end], "Metric5.ipynb[2] distribution", "exec"), ns)
    assert (ns["total_primary"], ns["k"], ns["target_count"]) == (7223, 7, 3900)
    assert ns["ndds"] == pytest.approx(75.67555679)
    assert ns["hhi"] == pytest.approx(0.33226407)
    assert ns["dda"] == pytest.approx(60.29152904)
    assert ns["target_domain_balance_score"] == 0


def test_yama_labelled(tmp_path):
    frame = pd.DataFrame({"text": ["sports", "sports", None, "sports", "general"],
                          "topic": ["sports", "sports", "sports", "general", None]})
    ns = run_yama(tmp_path, frame, FixtureAgent(), True, "general")
    assert ns["total_primary"] == 4
    assert ns["comparison_count"] == 3
    assert ns["agreement"] == pytest.approx(200 / 3)
    assert ns["ndds"] == pytest.approx(81.12781245)
    assert [ns[k] for k in ("hhi", "dci", "dda", "target_share",
                            "target_domain_balance_score", "records_to_become_uniquely_dominant")
            ] == [0.625, 62.5, 75, 25, 50, 3]


def test_yama_unlabelled(tmp_path):
    frame = pd.DataFrame({"text": ["sports", "invalid", None]})
    ns = run_yama(tmp_path, frame, FixtureAgent(), False, "sports")
    assert list(ns["result_df"].prediction_status) == ["success", "parse_error", "empty_text"]
    assert ns["total_primary"] == 1
    assert (ns["ndds"], ns["dci"], ns["dda"]) == (0, 100, 100)


def test_yama_no_success(tmp_path):
    with pytest.raises(RuntimeError, match="No successful Yama"):
        run_yama(tmp_path, pd.DataFrame({"text": ["invalid"]}), FixtureAgent(), False, None)


@pytest.mark.skipif(os.getenv("TELCO_YAMA") != "1", reason="opt in to cached CPU inference")
def test_yama_cached(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    import thx01
    snapshot = (Path.home() / ".cache/huggingface/hub/models--LatentAILabs--yama-indic"
                / "snapshots" / YAMA_REVISION)
    assert (snapshot / "model.safetensors").is_file()
    agent = thx01.load(str(snapshot), device="cpu")
    frame = pd.read_excel(BOOK, nrows=32)
    assert len(frame) == 32
    for labelled in (True, False):
        directory = tmp_path / str(labelled)
        directory.mkdir()
        ns = run_yama(directory, frame, agent, labelled, "General" if labelled else None)
        print("Cached Yama", labelled, ns["domain_counts"].to_dict(), ns["comparison_count"],
              ns["agreement"], ns["mean_confidence"])
        assert len(ns["successful_df"]) == 32
        assert ns["total_primary"] == 32
        if labelled:
            assert ns["domain_counts"].to_dict() == frame.topic.value_counts().to_dict()
            assert ns["comparison_count"] == 24
            assert ns["agreement"] == pytest.approx(87.5)
        else:
            assert ns["domain_counts"].to_dict() == ns["successful_df"].yama_domain.value_counts().to_dict()
            assert ns["domain_counts"].to_dict() == {
                "entertainment": 9, "sports": 7, "general": 7, "other": 2, "food": 2,
                "technology": 2, "travel": 1, "social_issues": 1, "education": 1,
            }
