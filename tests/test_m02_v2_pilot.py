"""No checkpoint, neural execution or corpus required."""
from pathlib import Path

import pytest

from experiments.m02_v2_pilot import (
    Pilot, collision_diagnostic, compare, consistency, contradictions, group, read_rows,
)


def test_unique_cache_and_language_gate():
    calls = []

    def decode(word, k):
        calls.append((word, k))
        return [("అ", -.11), ("ఆ", -.5), ("ఇ", -.7)]

    p = Pilot(decode)
    rows = [dict(token="Qa", frequency=2, language="te"),
            dict(token="qa", frequency=1, language="te"),
            dict(token="qb", frequency=1, language="te"),
            dict(token="qc", frequency=10, language="en"),
            dict(token="qd", frequency=9, language="ambiguous"),
            dict(token="qe", frequency=20)]
    result = group(rows, p)
    assert len(calls) == 5 and p.hits == 1
    assert result["eligible_occurrences"] == 4
    assert result["families"]["అ"] == {"qa": 3, "qb": 1}
    assert result["scores"]["agreement"] == 50
    assert result["scores"]["dominance"] == 75
    assert result["scores"]["entropy_consistency"] == pytest.approx(18.87218755)
    assert len(p.cache["qc"]["alternatives"]) == 3


def test_weighting_single_spelling_and_insufficient_evidence():
    assert consistency({"a": {"one": 1}})["scores"] is None
    assert consistency({"a": {"one": 1, "two": 1}})["scores"]["agreement"] == 0
    scores = consistency({"a": {"one": 4, "two": 1}, "b": {"three": 5}})
    assert scores["scores"]["agreement"] == 80
    assert scores["scores"]["dominance"] == 90
    assert scores["scores"]["entropy_consistency"] == pytest.approx(63.903595)


@pytest.mark.parametrize("options,reason", [
    ([], "missing"), ([("అ", -.2)], "no_runner_up"),
    ([("అ", -.2), ("ఆ", -.21)], "small_gap"),
    ([("other", -.1), ("ఆ", -.5)], "non_telugu_output"),
])
def test_abstention_preserves_alternatives(options, reason):
    p = Pilot(lambda *_: options)
    assert p.predict("foo") == dict(alternatives=options, hypothesis=None, status=reason)
    assert group([dict(token="foo", frequency=3, language="te")], p)["scores"] is None


def test_configurable_margin_and_limits():
    def decode(*args):
        return [("అ", -.2), ("ఆ", -.25)]
    p = Pilot(decode, cap=1, margin=.04)
    assert p.predict("x")["hypothesis"] == "అ"
    with pytest.raises(ValueError):
        p.predict("y")
    assert Pilot(decode).predict("x")["hypothesis"] is None
    assert Pilot(decode).predict("a" * 33)["status"] == "unsupported_input"
    for params in [dict(cap=301), dict(k=1), dict(margin=float("nan"))]:
        with pytest.raises(ValueError):
            Pilot(decode, **params)


def test_review_metrics_and_endpoint_deduplication():
    rows = [dict(token_a=a, token_b=b, frequency_a=2, frequency_b=2, decision=d)
            for a, b, d in [("a", "b", "yes"), ("a", "c", "yes"),
                            ("b", "c", "no"), ("d", "e", "unsure")]]
    pred = {k: dict(hypothesis=v) for k, v in zip("abcde", ["X", "X", None, "Y", "Y"])}
    metrics = compare(rows, pred)
    assert metrics["coverage"] == pytest.approx(1 / 3)
    assert metrics["selective_recall"] == metrics["precision"] == 1
    assert metrics["recall"] == .5 and metrics["f1"] == pytest.approx(2 / 3)
    assert metrics["counts"]["unsure"] == 1
    assert collision_diagnostic(rows, pred)["occurrences"] == 10
    assert contradictions(rows) == [["b", "a", "c"]]


def test_frozen_review_graph():
    path = Path(__file__).resolve().parents[1] / "data/reviews/metric_02/transliteration_candidates_reviewed.csv"
    rows = read_rows(path)
    assert len(rows) == 546
    assert len(contradictions(rows)) == 6
