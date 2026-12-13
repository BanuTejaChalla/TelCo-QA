"""Offline checks, no model or external corpus needed."""
import pytest

from experiments import m02_v2_independent_validation as v


def test_fixed_inputs_and_disjoint_selection():
    v.verify_freeze()
    groups = {"X": {"ab", "bc", "cd"}, "Y": {"cd", "de"}}
    result = v.select_words(groups, {"ab"}, 2)
    assert result == {"bc": "X", "de": "Y"}
    assert list(result) == list(v.select_words(dict(reversed(groups.items())), {"ab"}, 2))
    with pytest.raises(ValueError):
        v.select_words(groups, set(), 4)


def test_partial_ranges_and_sentence_boundaries(tmp_path):
    path = tmp_path / "slice"
    path.write_bytes(b"X\tFiRsT\t1\nY\tlast\t2\nY\tcut")
    assert v.lexicon(path) == {"X": {"first"}}
    path.write_bytes(b"one en\ntwo te\n\nthree te\n! univ\nfour ne\ncut")
    assert v.cm_examples(path) == [("one", "one two", "en"),
                                   ("two", "one two", "te"), ("three", "three", "te")]


def test_uncertainty_and_script_are_separate():
    def fail(*args):
        pytest.fail("Should abstain before prediction")

    assert v.token_class("loan", fail, ambiguous=True) == "uncertain"
    assert v.token_class("ABCలో", fail) == "mixed_script"
    assert v.token_class("", fail) == "uncertain"
    assert v.token_class("a b", lambda w, native: "Unknown") == "uncertain"
    assert v.token_class("అ", lambda w, native: "Telugu" if native else "Unknown") == "native"
    assert v.token_class("foo", lambda w, native: "Hindi") == "other"


def test_abstentions_do_not_leave_recall_denominator():
    report = v.label_report(["te", "te", "en"], ["te", "uncertain", "other"])
    assert report["coverage"] == 2/3
    assert report["classes"]["te"]["recall"] == .5
    assert report["classes"]["en"]["precision"] is None
    assert report["classes"]["en"]["f1"] == 0


def cluster_inputs():
    decisions = {pair: (True, "phonetic") for pair in [("a", "b"), ("b", "c"), ("a", "c")]}
    return decisions, {w: {"hypothesis": "X"} for w in "abc"}, dict.fromkeys("abc", "te")


@pytest.mark.parametrize("edge", [False, None, "absent"])
def test_one_bad_bridge_propagates(edge):
    decisions, preds, langs = cluster_inputs()
    del decisions["a", "c"]
    if edge != "absent":
        decisions["a", "c"] = (edge, "check")
    gold = {"a": "X", "b": "X", "c": "Y"}
    assert v.closure_report(decisions, gold) == dict(links=3, errors=2, contaminated=1)
    assert v.safe_families(decisions, preds, langs) == ([], {"incomplete_or_contradictory": 1})


def test_complete_component_requires_consistent_evidence():
    decisions, preds, langs = cluster_inputs()
    assert v.safe_families(decisions, preds, langs)[0] == [["a", "b", "c"]]
    assert not v.safe_families(decisions, preds, langs, [("c", "a")])[0]
    for key in [None, "Y"]:
        preds["a"]["hypothesis"] = key
        assert not v.safe_families(decisions, preds, langs)[0]


@pytest.mark.parametrize("label", ["en", "other", "uncertain", "mixed_script", None])
def test_language_quarantine(label):
    decisions, preds, langs = cluster_inputs()
    langs["b"] = label
    assert v.safe_families(decisions, preds, langs) == ([], {"language": 1})


def test_missed_links_and_spelling_strata():
    gold = {"aa": "X", "a": "X", "b": "X", "c": "Y"}
    decisions = {("a", "aa"): (True, "matched"), ("b", "c"): (True, "error")}
    summary = v.link_report(list(decisions), gold)
    assert summary["precision"] == .5 and summary["recall"] == 1/3
    assert v.variant_report(gold, decisions) == {"vowel_repetition": {"linked": 1},
                                                 "remaining": {"unretrieved": 2}}


def test_robustness():
    rows = v.robustness()
    assert all(row["dataset_score"] is None for row in rows.values())
    scores = {k: row["conditional"]["scores"] for k, row in rows.items()}
    assert scores["verified"]["agreement"] == 100
    assert scores["unsupported"] is scores["missed"] is None
    assert scores["tiny"]["agreement"] == 0
    assert scores["large"]["dominance"] == 50
    assert scores["large"]["entropy_consistency"] == 0
    assert scores["dominant"]["agreement"] == 98
    assert scores["partial"]["agreement"] > scores["reference"]["agreement"]
    assert scores["intrusion"]["agreement"] < scores["reference"]["agreement"]
    assert scores["merge"]["agreement"] == pytest.approx(400/9)
    assert rows["unresolved"]["occurrence_coverage"] == 4/204
    assert scores["balanced"] == scores["unresolved"]
