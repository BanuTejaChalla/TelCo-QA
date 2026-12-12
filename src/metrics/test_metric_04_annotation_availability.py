"""Regression checks for the current availability API."""
import pandas as pd
import pytest

from src.metrics.metric_04_annotation_availability import (
    calculate_annotation_availability,
    get_quality_tier,
)


@pytest.mark.parametrize("data,expected", [
    ({"sentiment": ["pos", "neg"]}, 100),
    ({"intent": ["buy", None, "help"]}, 66.67),
    ({"label": ["ok", " "]}, 50),
    ({"labels": [None, ""]}, 0),
    ({"rating": [False, 0, "N/A", "unlabelled"]}, 50),
])
def test_availability(data, expected):
    summary = calculate_annotation_availability(pd.DataFrame(data))["summary"]
    assert summary["status"] == "Evaluated"
    assert summary["overall_score"] == expected


@pytest.mark.parametrize("data", [{"text": ["a"], "label_source": ["manual"]}, {"label": []}])
def test_not_applicable(data):
    result = calculate_annotation_availability(pd.DataFrame(data))
    assert result["summary"]["status"] == "N/A"
    assert result["summary"]["overall_score"] is None


def test_explicit_columns_override_detection():
    df = pd.DataFrame({"topic": [None], "custom": ["x"]})
    result = calculate_annotation_availability(df, annotation_columns=["custom"])
    assert result["summary"]["annotation_columns"] == ["custom"]
    assert result["summary"]["overall_score"] == 100
    with pytest.raises(ValueError):
        calculate_annotation_availability(df, annotation_columns=["missing"])


def test_complementary_missing_and_tiers():
    df = pd.DataFrame({"topic": ["A", None], "sentiment": [None, "positive"]})
    summary = calculate_annotation_availability(df)["summary"]
    assert summary["overall_score"] == 50
    assert summary["records_with_any_annotation"] == 2
    assert summary["records_with_all_annotations"] == 0
    assert [get_quality_tier(x) for x in (59.99, 60, 89.99, 90)] == [
        "Low", "Medium", "Medium", "High"
    ]
