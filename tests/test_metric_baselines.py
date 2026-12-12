"""Workbook regression checks for the selected local implementations."""
import hashlib
import json
import shutil
from pathlib import Path

import pandas as pd
import pytest

from src.metrics import metric_02_transliteration_score as hybrid
from src.metrics import metric_03_naturalness as naturalness
from src.metrics.metric_04_annotation_availability import calculate_annotation_availability

ROOT = Path(__file__).resolve().parents[1]
BOOK = ROOT / "data/raw/TelCo-QA-Dataset.xlsx"
SECOND = BOOK.with_name("TelCo-QA-Dataset(2).xlsx")
REVIEW = ROOT / "data/reviews/metric_02/transliteration_candidates_reviewed.csv"


def test_hybrid_review_states():
    vocab = pd.DataFrame({"token": ["aaa", "aah", "aha"], "frequency": [3, 1, 4]})
    pairs = pd.DataFrame({"token_a": ["aaa", "aah"], "token_b": ["aah", "aha"]})
    def score(decisions):
        clusters = hybrid.build_approved_clusters(pairs.assign(decision=decisions), vocab)
        return hybrid.calculate_cluster_scores(clusters, vocab, 5)

    assert score(["no", "unsure"])[1]["status"] == "no_approved_clusters"
    rows, result = score(["yes", "no"])
    assert result["status"] == "insufficient_frequency"
    assert result["dataset_consistency_pct"] is None
    assert rows.iloc[0].entropy_consistency_pct == 18.87
    rows, result = score(["yes", "yes"])
    assert len(rows) == 1 and rows.iloc[0].variant_count == 3
    assert result["eligible_occurrences"] == 8
    assert hybrid.entropy_consistency([4, 4]) == (1, 0)


def test_review_snapshot():
    assert hashlib.sha256(REVIEW.read_bytes()).hexdigest() == (
        "685bc4b2d8fbecb7bd45f2559d009fee16b2b79a32e7227188383a4efeed0e59"
    )
    review = pd.read_csv(REVIEW)
    assert review.decision.value_counts().to_dict() == {"yes": 51, "no": 494, "unsure": 1}
    assert len({tuple(sorted(pair)) for pair in zip(review.token_a, review.token_b)}) == 546


@pytest.mark.filterwarnings("error:.*is not supported as a fill value")
def test_hybrid_workbook(tmp_path):
    if not hybrid.WORDFREQ_AVAILABLE:
        pytest.skip("Reference review requires wordfreq, not the fallback list")
    shutil.copyfile(REVIEW, tmp_path / REVIEW.name)
    result = hybrid.run(BOOK, tmp_path, hybrid.Config())
    assert result["english_filter"]["method"] == "wordfreq_zipf_en"
    assert result["candidate_pairs"] == 546
    assert result["english_like_pairs_filtered"] == 318
    assert result["reviewed_decision_counts"] == {"yes": 51, "no": 494, "unsure": 1, "unreviewed": 0}
    assert result["approved_pairs"] == 51
    scoring = result["scoring"]
    assert scoring["approved_clusters"] == scoring["eligible_clusters"] == 23
    assert scoring["eligible_occurrences"] == 9191
    assert scoring["dataset_consistency_pct"] == 19.60


def test_naturalness_edges():
    assert naturalness.evaluate_sentence("   ")["naturalness_score"] is None
    assert naturalness.calculate_switching_stability(["telugu", "english", "telugu"]) == 0
    assert naturalness.calculate_switching_stability(["telugu", "unknown", "english", "telugu"]) == 100
    assert naturalness.calculate_text_structure("one  two  three") == 75
    assert naturalness.calculate_repetition(["one", "ONE"]) == 0
    assert naturalness.calculate_script_compatibility("తెలుగుword") == 0
    assert [naturalness.assign_quality_tier(x) for x in (59.99, 60, 80)] == ["Low", "Medium", "High"]


def test_naturalness_workbook(tmp_path, monkeypatch):
    records = tmp_path / "records.csv"
    summary = tmp_path / "summary.json"
    monkeypatch.setattr(naturalness, "RECORD_REPORT_PATH", records)
    monkeypatch.setattr(naturalness, "SUMMARY_PATH", summary)
    naturalness.main()
    result = json.loads(summary.read_text(encoding="utf8"))
    assert result["evaluated_records"] == 7223
    assert result["overall_score"] == 90.79
    assert result["quality_tier_distribution"] == {
        "High": 6898, "Medium": 325, "Low": 0, "Not Evaluated": 0
    }
    outputs = ROOT / "outputs"
    assert result == json.loads((outputs / "metric_03_naturalness.json").read_text(encoding="utf8"))
    pd.testing.assert_frame_equal(pd.read_csv(records),
                                  pd.read_csv(outputs / "metric_03_naturalness_records.csv"))


@pytest.mark.parametrize("path,size,columns", [
    (BOOK, 7223, ["sentiment", "topic"]),
    (SECOND, 19868, ["sentiment"]),
])
def test_annotation_workbooks(path, size, columns, tmp_path):
    data = pd.read_excel(path)
    result = calculate_annotation_availability(data, output_dir=tmp_path)
    summary = result["summary"]
    assert summary["annotation_columns"] == columns
    assert summary["total_records"] == summary["records_with_all_annotations"] == size
    assert summary["overall_score"] == 100
    assert summary["column_availability"] == dict.fromkeys(columns, 100)
    pd.testing.assert_frame_equal(data, result["record_report"][data.columns])
    assert all(Path(p).is_file() for p in summary["output_files"].values())
