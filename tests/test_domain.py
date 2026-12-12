"""Synthetic M05 runs only. No snapshot or model runtime required."""
import json

import pandas as pd
import pytest

from main import main
from src import models
from src.engine import Options, evaluate
from src.metrics.yama_indic import YAMA_DOMAINS, available_domains, score_target


@pytest.fixture(autouse=True)
def no_model(monkeypatch):
    monkeypatch.setattr(models, "load_yama", lambda _: pytest.fail("unexpected model load"))


@pytest.fixture
def calls(monkeypatch):
    batches = []

    class Agent:
        def predict_batch(self, texts, prompt, batch_size):
            assert prompt["domain"]["criteria"] == YAMA_DOMAINS
            batches.append(texts)
            return [{"answers": {"domain": {"choice": text, "confidence": 0.8}}} for text in texts]

    monkeypatch.setattr(models, "load_yama", lambda _: Agent())
    return batches


def run_case(tmp_path, csv, **kwargs):
    path = tmp_path / "source.csv"
    path.write_text(csv, encoding="utf8")
    original = path.read_bytes()
    run = evaluate(path, metrics=["M05"], options=Options(**kwargs), output=tmp_path)
    assert path.read_bytes() == original
    root = tmp_path / run["run_id"]
    result = json.loads((root / "manifest.json").read_text(encoding="utf8"))["results"]["M05"]
    assert "agreement" not in json.dumps(result)
    assert not (root / "M05/comparison.csv").exists()
    return result, root / "M05"


def test_existing_full_column(tmp_path):
    csv = "text,వర్గం\nx,  Local News  \ny,\nz,   \n,వ్యవసాయం\nx,Local News\n"
    result, folder = run_case(tmp_path, csv, domain_mode="existing", domain="వర్గం", model_limit=1)
    assert result["status"] == "evaluated"
    rows = pd.read_csv(folder / "records.csv", keep_default_na=False)
    assert rows.original_domain.tolist() == ["  Local News  ", "", "   ", "వ్యవసాయం", "Local News"]
    assert available_domains(rows.original_domain) == result["details"]["domains"] == ["Local News", "వ్యవసాయం"]
    assert result["details"]["label_source"] == "existing"
    assert result["coverage"]["missing_labels"] == 2
    assert result["coverage"]["evaluated_rows"] == 3
    assert result["coverage"]["inference_coverage_pct"] is None
    assert result["measurements"]["hhi"]["value"] == pytest.approx(5 / 9)
    assert "target_count" not in result["measurements"]
    assert "mean_confidence" not in result["measurements"]


def test_unlabelled_rescore_saved_distribution(tmp_path, calls):
    result, folder = run_case(tmp_path, "text,id\nsports,1\ninvalid,2\n,3\nsports,4\nfood,5\ntravel,6\n",
                              model_limit=5)
    info, coverage = result["details"], result["coverage"]
    assert info["domains"] == available_domains() == list(YAMA_DOMAINS)
    assert info["target"] is None and "target_count" not in result["measurements"]
    assert coverage["prediction_counts"] == {"success": 3, "parse_error": 1, "empty_text": 1}
    assert coverage["unsampled_rows"] == 1 and coverage["missing_labels"] == 2
    assert coverage["attempted_rows"] == 4 and coverage["inference_coverage_pct"] == 60
    assert any("Sample only" in warning for warning in result["warnings"])
    assert result["measurements"]["equal_share"]["value"] == 50
    assert result["measurements"]["dda"]["value"] == pytest.approx(100 * 5 / 6)
    assert len(pd.read_csv(folder / "distribution.csv")) == len(YAMA_DOMAINS)
    table = info["distribution"]
    assert score_target(table, "sports")["target_count"] == 2
    assert score_target(table, "Food")["target_count"] == 1
    assert score_target(table, "education") == dict(target_count=0, target_share=0, target_gap=-50,
                                                    target_ratio=0, target_balance=0, additions_for_dominance=3)
    with pytest.raises(ValueError, match="target"):
        score_target(table, "invalid")
    assert calls == [["sports", "invalid", "sports", "food"]]


def test_yama_override(tmp_path, calls):
    result, folder = run_case(tmp_path, "text,topic\nsports,Custom\ninvalid,food\n",
                              domain_mode="yama", domain="topic", target="food")
    assert result["details"]["label_source"] == "yama"
    assert result["measurements"]["target_count"]["value"] == 0
    assert result["measurements"]["ndds"]["value"] == 0
    assert result["coverage"]["evaluated_rows"] == 1
    rows = pd.read_csv(folder / "records.csv")
    assert "original_domain" not in rows and rows.yama_domain_label.dropna().tolist() == ["sports"]
    assert "Custom" not in result["details"]["domains"]


@pytest.mark.parametrize("options", [
    dict(domain_mode="existing"), dict(domain="missing"), dict(domain_mode="unknown"),
    dict(domain="topic", target="sports"), dict(domain_mode="yama", target="Custom"),
])
def test_invalid_selection_before_loading(tmp_path, options):
    result, _ = run_case(tmp_path, "text,topic\nsports,Custom\n", **options)
    assert result["status"] == "failed"
    assert "ValueError" in result["warnings"][0]


def test_no_existing_labels(tmp_path):
    result, _ = run_case(tmp_path, "text,topic\nsports,\nfood,  \n", domain="topic")
    assert result["status"] == "not_applicable"
    assert result["coverage"]["missing_labels"] == 2
    assert not result["measurements"]


def test_no_predictions(tmp_path, calls):
    result, _ = run_case(tmp_path, "text\ninvalid\n")
    assert result["status"] == "failed"
    assert result["coverage"]["missing_labels"] == 1


def test_existing_cli(tmp_path, capsys):
    path = tmp_path / "labels.csv"
    path.write_text("text,field\nsports,Custom\n")
    assert main(["--metrics", "M05", "--input", str(path), "--output", str(tmp_path),
                 "--domain-mode", "existing", "--domain", "field", "--target", "custom"]) == 0
    out = capsys.readouterr().out
    assert "M05 evaluated" in out and "agreement" not in out.lower()
