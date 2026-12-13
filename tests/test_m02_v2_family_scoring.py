"""Small, model-free 6F regression fixtures."""
from itertools import combinations

import pytest

from experiments import m02_v2_family_scoring as f


def fixture(words="abc"):
    decisions = {p: (True, "phonetic") for p in combinations(words, 2)}
    predictions = {w: {"hypothesis": "అ", "alternatives": [("అ", 1)]} for w in words}
    return decisions, predictions, dict.fromkeys(words, "te")


@pytest.mark.parametrize("end", [False, None, "missing", "blocked"])
def test_no_transitive_or_contradictory_merges(end):
    graph, preds, labels = fixture()
    if end == "missing":
        del graph["a", "c"]
    elif end != "blocked":
        graph["a", "c"] = (end, "check")
    blocked = [("c", "a")] if end == "blocked" else []
    result = f.recover(graph, preds, labels, blocked)
    assert result == ({("a", "b")}, set())
    assert result == f.recover(dict(reversed(list(graph.items()))), preds, labels, blocked)


def test_partial_component_retains_valid_subfamily():
    graph, preds, labels = fixture()
    labels["b"] = "en"
    assert not f.strict(graph, preds, labels)
    assert f.recover(graph, preds, labels) == ({("a", "c")}, set())


def test_anchor_and_beam():
    graph, preds, labels = fixture("ab")
    preds["b"] = {"hypothesis": None, "alternatives": [("ఆ", 1), ("అ", 0)]}
    assert not f.recover(graph, preds, labels, allow_beam=False)[0]
    assert f.recover(graph, preds, labels)[0] == set(graph)
    preds["a"]["hypothesis"] = None
    assert not f.recover(graph, preds, labels)[0]
    preds["a"]["hypothesis"] = "అ"
    preds["b"]["hypothesis"] = "ఆ"
    assert not f.recover(graph, preds, labels)[0]


def test_uncertainty_never_confirms_or_bridges(monkeypatch):
    monkeypatch.setattr(f, "zipf_frequency", lambda *_: 0)
    graph, preds, labels = fixture()
    labels["b"] = "uncertain"
    assert f.recover(graph, preds, labels) == ({("a", "c")}, {("a", "b"), ("b", "c")})
    del graph["a", "c"]
    assert f.recover(graph, preds, labels) == (set(), set())
    del graph["b", "c"]
    assert f.recover(graph, preds, labels)[1] == {("a", "b")}
    monkeypatch.setattr(f, "zipf_frequency", lambda *_: 4)
    assert not f.recover(graph, preds, labels)[1]


@pytest.mark.parametrize("label", ["en", "other", "conflict", None])
def test_language_exclusion(label):
    graph, preds, labels = fixture("ab")
    labels["a"] = label
    assert f.recover(graph, preds, labels) == (set(), set())


def test_attribution_and_denominators():
    graph, preds, labels = fixture()
    del graph["a", "c"]
    labels["b"] = "other"
    targets = dict.fromkeys(labels, "same")
    report = f.component_study(graph, preds, labels, targets)
    assert report["losses"] == {"incomplete": 2, "retrieval": 1}
    assert report["overlap"] == {"incomplete+language": 2}
    assert report["ablations"]["language"]["tp"] == 0
    m = f.metrics({("a", "b")}, graph, targets)
    assert m["recall"] == 1/3 and m["abstained"] == 1
    assert m["any_family"] == 1 and m["full_family"] == 0
    with pytest.raises(ValueError):
        f.metrics({("a", "c")}, graph, targets)


def test_false_merge_counts_and_undefined_precision():
    graph, _, labels = fixture("ab")
    targets = {"a": "x", "b": "y"}
    assert f.metrics(set(graph), graph, targets)["fp"] == 1
    assert f.metrics(set(), graph, targets)["precision"] is None


def test_distinct_occurrences_and_unsupported_singletons():
    cases = f.scoring()
    assert all(item["dataset_score"] is None for item in cases.values())
    assert cases["tiny"]["conditional"]["scores"]["agreement"] == 0
    assert cases["split"]["conditional"]["scores"] is None
    assert cases["unsupported"]["occurrence_coverage"] == 0
    assert cases["verified"]["conditional"]["scores"]["agreement"] == 100
    assert cases["both"]["conditional"]["scores"]["agreement"] == pytest.approx(560/9)


@pytest.mark.parametrize("score", ["agreement", "dominance", "entropy_consistency"])
def test_selection_bias_in_both_directions(score):
    cases = f.scoring()
    values = {k: x["conditional"]["scores"][score] for k, x in cases.items()
              if x["conditional"]["scores"] is not None}
    assert cases["lost_balanced"]["occurrence_coverage"] == .5
    assert cases["lost_dominant"]["occurrence_coverage"] == .5
    assert values["lost_balanced"] > values["both"] > values["lost_dominant"]
    assert values["partial"] > values["reference"]
    assert values["merged"] < values["both"]
    assert values["balanced"] == values["unresolved"]
