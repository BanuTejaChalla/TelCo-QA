import json
import os
from pathlib import Path

import pandas as pd
import pytest

from src.data_loader import DATASET_PATH, read_source
from src.engine import Options, evaluate


def test_mapping_and_identity(tmp_path):
    path = tmp_path / "data.csv"
    path.write_text("key,body,tag\n001,  hi  ,yes\n001,  hi  ,yes\n,,\n002,NA,no\n")
    dataset = read_source(path)
    assert dataset.frame.body.iloc[0] == "  hi  "
    assert pd.isna(dataset.frame.body.iloc[2])
    assert dataset.frame.body.iloc[3] == "NA"
    opt = Options(text="body", source_id="key", annotations=("tag",))
    run = evaluate(path, metrics=["M04"], options=opt, output=tmp_path)
    root = tmp_path / run["run_id"]
    assert json.loads((root / "manifest.json").read_text(encoding="utf8")) == run
    assert run["results"]["M04"]["measurements"]["availability"]["value"] == 75
    assert pd.read_csv(root / "records.csv", dtype=str).source_id.iloc[0] == "001"
    assert list(pd.read_csv(root / "M04/records.csv").record_id) == [1, 2, 3, 4]
    again = evaluate(path, metrics=["M04"], options=opt, output=tmp_path)
    assert again["run_id"] != run["run_id"]
    assert (root / "records.csv").read_bytes() == (tmp_path / again["run_id"] / "records.csv").read_bytes()


@pytest.mark.parametrize("contents", ["", "text\n", "text,text\na,b\n"])
def test_invalid_input(tmp_path, contents):
    path = tmp_path / "bad.csv"
    path.write_text(contents)
    with pytest.raises(ValueError):
        evaluate(path, output=tmp_path)


def test_partial_execution(tmp_path):
    path = tmp_path / "only.csv"
    path.write_text("text\nA\nB\n")
    run = evaluate(path, metrics=["M04", "M03"], options=Options(annotations=("absent",)),
                   output=tmp_path)
    assert run["status"] == "partial"
    assert run["results"]["M04"]["status"] == "failed"
    assert run["results"]["M03"]["status"] == "evaluated"


def test_original_spacing(tmp_path):
    path = tmp_path / "data.csv"
    path.write_text("body,other\nhello  team,a\n,b\n")
    run = evaluate(path, metrics=["M03"], options=Options(text="body"), output=tmp_path)
    score = run["results"]["M03"]["measurements"]["text_structure"]
    assert (score["value"], score["denominator"]) == (75, 1)


def test_review_round_trip(tmp_path):
    path = tmp_path / "source.csv"
    path.write_text("text\nbaagundi baagundhi\n" + "baagundi baagundhi\n" * 3)
    def run(review=None):
        return evaluate(path, metrics=["M02"], options=Options(review=review), output=tmp_path)

    pending = run()
    assert pending["status"] == "pending_review"
    exported = tmp_path / pending["run_id"] / "M02/review.csv"
    decisions = pd.read_csv(exported, keep_default_na=False)
    decisions["decision"] = "yes"
    edited = tmp_path / "edited.csv"
    decisions.to_csv(edited, index=False)
    reviewed = run(edited)
    assert reviewed["results"]["M02"]["measurements"]["consistency"]["value"] == 0
    assert pd.read_csv(exported, keep_default_na=False).decision.eq("").all()
    path.write_text(path.read_text() + "baagundi baagundhi\n")
    assert run(edited)["status"] == "failed"


def test_default_baselines(tmp_path):
    run = evaluate(DATASET_PATH, metrics=["M04", "M03", "M02"], output=tmp_path)
    assert run["status"] == "complete"
    results = run["results"]
    assert results["M04"]["measurements"]["availability"]["value"] == 100
    assert results["M03"]["details"] == json.loads(
        (DATASET_PATH.parents[2] / "outputs/metric_03_naturalness.json").read_text(encoding="utf8"))
    assert results["M02"]["coverage"]["eligible_occurrences"] == 9191
    assert results["M02"]["measurements"]["consistency"]["value"] == 19.60


def test_missing_runtime(tmp_path):
    path = tmp_path / "rows.csv"
    path.write_text("text,topic\nhello,a\n")
    options = Options(indic_python=tmp_path / "missing")
    run = evaluate(path, metrics=["M01", "M04"], options=options, output=tmp_path)
    assert run["status"] == "partial"
    assert run["results"]["M01"]["status"] == "blocked"


@pytest.mark.skipif(os.getenv("TELCO_SMOKE") != "1", reason="requires local V5")
def test_integrated_indiclid(tmp_path):
    path = tmp_path / "smoke.csv"
    pd.DataFrame({"body": ["తెలుగు భాష", "This is a simple English sentence",
                          "मुझे किताबें पढ़ना पसंद है", "nenu intiki velthunnanu",
                          "తెలుగు team", None]}).to_csv(path, index=False)
    run = evaluate(path, metrics=["M01"], options=Options(text="body"), output=tmp_path)
    result = run["results"]["M01"]
    assert result["status"] == "evaluated", result["warnings"]
    segments = pd.read_csv(tmp_path / run["run_id"] / "M01/segments.csv")
    assert list(segments.raw_model_label.dropna()) == ["eng_Latn", "mai_Deva", "tel_Latn", "guj_Latn"]
    assert list(segments.model_confidence.dropna()) == pytest.approx(
        [1.000049, 0.999977, 1.000046, 0.999907], abs=1e-6)
    assert result["details"]["outside_unit_interval"] == 2


@pytest.mark.skipif(os.getenv("TELCO_YAMA") != "1", reason="requires cached Yama")
def test_integrated_yama(tmp_path):
    for column, target in [("topic", "General"), (None, "education")]:
        opt = Options(domain=column, target=target, model_limit=32)
        run = evaluate(DATASET_PATH, metrics=["M05"], options=opt, output=tmp_path)
        result = run["results"]["M05"]
        assert result["status"] == "evaluated", result["warnings"]
        assert result["coverage"]["successful_predictions"] == 32
        values = result["measurements"]
        if column:
            assert values["agreement"]["value"] == 87.5
            assert values["agreement"]["denominator"] == 24
            assert values["target_balance"]["value"] == pytest.approx(12.5)
        else:
            counts = {row["domain"]: row["record_count"] for row in result["details"]["distribution"]}
            assert counts == {"entertainment": 9, "sports": 7, "general": 7, "other": 2, "food": 2,
                              "technology": 2, "travel": 1, "social_issues": 1, "education": 1}
        for key, pair in {"ndds": (88.53, 84.95), "dda": (71.88, 61.46),
                          "dci": (23.05, 18.95)}.items():
            assert values[key]["value"] == pytest.approx(pair[0 if column else 1], abs=0.0051)


def test_second_workbook(tmp_path):
    path = DATASET_PATH.with_name("TelCo-QA-Dataset(2).xlsx")
    run = evaluate(path, metrics=["M03", "M04"], output=tmp_path)
    assert run["status"] == "complete"
    assert run["dataset"]["rows"] == 19868
    assert run["results"]["M04"]["details"]["annotation_columns"] == ["sentiment"]
    assert run["results"]["M04"]["measurements"]["availability"]["value"] == 100
    assert run["results"]["M03"]["coverage"]["evaluated_rows"] == 19868


def test_all_metrics_cli_and_blocked_dependencies(tmp_path, monkeypatch):
    from main import main
    from src import models

    def unavailable(path):
        raise ModuleNotFoundError("thx01 unavailable")

    monkeypatch.setattr(models, "load_yama", unavailable)
    path = tmp_path / "tiny.csv"
    path.write_text("body,tag\nbaagundi baagundhi,A\nbaagundi baagundhi,B\n")
    assert main(["--input", str(path), "--text", "body", "--annotations", "tag",
                 "--output", str(tmp_path), "--indic-python", str(tmp_path / "absent")]) == 1
    manifest = next(tmp_path.glob("*/manifest.json"))
    run = json.loads(manifest.read_text(encoding="utf8"))
    assert run["status"] == "partial"
    assert {k: v["status"] for k, v in run["results"].items()} == {
        "M01": "blocked", "M02": "pending_review", "M03": "evaluated",
        "M04": "evaluated", "M05": "blocked"}
    for item in run["results"].values():
        assert all((manifest.parent / p).is_file() for p in item["reports"])


def test_domain_fixture(tmp_path, monkeypatch):
    from src import models

    class Agent:
        def predict_batch(self, *args, **kwargs):
            raise ValueError("force fallback")

        def system_one(self, text, question):
            return {"answers": {"domain": {"choice": text, "confidence": 0.9}}}

    monkeypatch.setattr(models, "load_yama", lambda _: Agent())
    path = tmp_path / "domains.csv"
    path.write_text("text,topic\nsports,sports\nsports,sports\n,sports\nsports,general\ngeneral,\n")
    result = evaluate(path, metrics=["M05"], options=Options(domain="topic", target="general"),
                      output=tmp_path)["results"]["M05"]
    assert result["measurements"]["agreement"]["value"] == pytest.approx(200 / 3)
    assert result["measurements"]["target_balance"]["value"] == 50
    assert result["measurements"]["dda"]["value"] == 75
    assert result["coverage"]["primary_rows"] == 4
    pending = evaluate(path, metrics=["M05"], options=Options(model_limit=2), output=tmp_path)
    assert pending["status"] == "pending_target"
    assert pending["results"]["M05"]["details"]["domains"] == ["sports"]
    assert pending["results"]["M05"]["coverage"]["sample_rows"] == 2


def test_blocked_candidates_match_dense_reference():
    import numpy as np
    from src.metrics import metric_02_transliteration_score as hybrid

    words = ["aaaa", "aaa", "aah", "shiva", "siva", "vaddu", "vadu", "word", "world", "would"]
    config = hybrid.Config(top_k_neighbors=1)
    matrix = hybrid.TfidfVectorizer(analyzer="char", ngram_range=(2, 4),
                                    dtype=np.float32).fit_transform(words)
    sim = hybrid.cosine_similarity(matrix)
    pairs = {}
    for i, a in enumerate(words):
        for j in np.argsort(sim[i])[::-1]:
            if i != j and sim[i, j] >= config.candidate_score_floor:
                pairs[min(i, j), max(i, j)] = float(sim[i, j])
                break
        for j in range(i + 1, len(words)):
            b = words[j]
            if (hybrid.phonetic_key(a) == hybrid.phonetic_key(b)
                    or (abs(len(a) - len(b)) <= 2 and hybrid.edit_similarity(a, b) >= 0.68)):
                pairs[i, j] = float(sim[i, j])
    assert hybrid.candidate_cosines(matrix, words, config, block_size=2) == pairs


def test_reject_foreign_snapshot_and_missing_wordfreq(tmp_path, monkeypatch):
    from src.reviews import SNAPSHOT
    from src.metrics import metric_02_transliteration_score as hybrid

    path = tmp_path / "unrelated.csv"
    path.write_text("text\nbaagundi baagundhi\nbaagundhi baagundi\n")
    result = evaluate(path, metrics=["M02"], options=Options(review=SNAPSHOT), output=tmp_path)
    assert result["status"] == "failed"
    assert "cannot be transferred" in result["results"]["M02"]["warnings"][0]
    monkeypatch.setattr(hybrid, "WORDFREQ_AVAILABLE", False)
    result = evaluate(path, metrics=["M02", "M03"], output=tmp_path)
    assert result["results"]["M02"]["status"] == "blocked"
    assert result["results"]["M03"]["status"] == "evaluated"


def test_no_evidence_and_missing_mappings(tmp_path):
    path = tmp_path / "input.csv"
    path.write_text("text\nhello\nhello\n")
    run = evaluate(path, metrics=["M02", "M04", "M05"], output=tmp_path,
                   options=Options(domain="missing"))
    assert run["results"]["M02"]["status"] == "not_applicable"
    assert run["results"]["M04"]["status"] == "not_applicable"
    assert run["results"]["M05"]["status"] == "failed"
    with pytest.raises(ValueError, match="positive"):
        evaluate(path, options=Options(model_limit=0), output=tmp_path)
    with pytest.raises(ValueError, match="distinct"):
        evaluate(path, metrics=["M03", "M03"], output=tmp_path)


def test_excel_mapping_and_sheet(tmp_path):
    path = tmp_path / "custom.xlsx"
    with pd.ExcelWriter(path, engine="openpyxl") as writer:
        pd.DataFrame({"x": ["a"]}).to_excel(writer, sheet_name="First", index=False)
        pd.DataFrame({"body": ["  text  ", "  text  "], "tags": [0, None]}).to_excel(
            writer, sheet_name="Custom", index=False)
    run = evaluate(path, sheet="Custom", metrics=["M04", "M03"], output=tmp_path,
                   options=Options(text="body", annotations=("tags",)))
    assert run["dataset"]["sheet"] == "Custom"
    assert run["results"]["M04"]["measurements"]["availability"]["value"] == 50
    assert run["results"]["M03"]["coverage"]["evaluated_rows"] == 2

