"""Controlled hybrid checks, with no checkpoints or annotated vocabulary."""
from itertools import combinations

import pytest

from experiments.m02_v2_hybrid import (
    classify, components, discover, evaluate_panel, family_diagnostic, from_texts, metrics, retrieve,
)


def prediction(*choices, accepted=True):
    return dict(hypothesis=choices[0] if accepted else None,
                alternatives=[(text, -rank) for rank, text in enumerate(choices)])


def test_ranked_context_and_independent_language_gate():
    preds = {"meka": prediction("మేక", "మెక"), "mika": prediction("మెక", "మిక")}
    assert classify("meka", "mika", preds)[0] is None
    assert classify("meka", "mika", preds, .3) == (True, "ranked + context")
    assert classify("meka", "mika", preds, .3, {"meka": "te", "mika": "en"})[0] is None
    assert classify("meka", "mika", preds, .3, {"meka": "te"})[0] is None
    assert classify("meka", "mika", preds, .3, dict.fromkeys(preds, "te"))[0]
    assert classify("ab", "abb", preds)[0] is None


def test_retrieval_bounded_and_order_invariant():
    words = ["abc" + chr(i) + "def" for i in range(97, 123)]
    pairs, overflow = retrieve(words, {}, limit=2)
    assert overflow > 0 and len(pairs) < len(words)
    assert (pairs, overflow) == retrieve(reversed(words), {}, limit=2)
    x = {"foo": prediction("క"), "bar": prediction("క")}
    assert ("bar", "foo") in retrieve(x, x)[0]
    assert classify("bar", "foo", x)[0] is None  # unsupported canonical collision
    assert discover(["qwwa", "qwa"], {})[0]["qwa", "qwwa"] == (True, "phonetic")


def test_arbitrary_text_and_no_automatic_language_label():
    result = from_texts(["XYZ zetta", None, "xyz zeta", "తెలుగు"], {})
    assert result["frequencies"] == {"xyz": 2, "zetta": 1, "zeta": 1}
    assert result["language_mode"] == "spelling only"
    assert result["decisions"]["zeta", "zetta"][0]


def edge(a, b, decision="yes"):
    return dict(token_a=a, token_b=b, decision=decision)


def test_retrieval_miss_abstention_and_unsure_are_separate():
    rows = [edge("a", "b"), edge("b", "c"), edge("a", "c"), edge("c", "d", "unsure"),
            edge("a", "d", "no")]
    result = metrics(rows, {("a", "b"): (True, "match"), ("a", "c"): (None, "weak"),
                            ("a", "d"): (False, "different")})
    assert result["retrieval_recall"] == 2 / 3
    assert result["selective_recall"] == 1 and result["recall_given_retrieval"] == .5
    assert result["recall"] == 1 / 3 and result["f1"] == .5
    assert result["abstention"] == .25 and result["coverage"] == .5
    assert result["family_coverage"] == dict(groups=1, any_link=1, all_links=0)


def test_quarantine_is_symmetric_and_components_disjoint():
    rows = [edge("a", "b"), edge("b", "c"), edge("a", "c", "no"), edge("c", "d", "no"),
            edge("e", "f")]
    groups = components(rows)
    assert all(not a & b for a, b in combinations(groups, 2))
    report = evaluate_panel(rows, {}, {}, {})
    assert report["quarantined"] == ["a", "b", "c"]
    assert report["panels"]["raw"]["hybrid"]["counts"]["miss_yes"] == 3
    assert report["panels"]["conflict_free"]["hybrid"]["counts"]["miss_yes"] == 1


@pytest.mark.parametrize("counts,expected", [
    ({"a": 10}, (100, 100, 100)),
    ({"a": 2, "b": 2}, (100/3, 50, 0)),
    ({"a": 99, "b": 1}, (98, 99, 91.9206864)),
])
def test_conditional_measures(counts, expected):
    result = family_diagnostic({"g": counts}, verified_single={"g"})
    assert list(result["conditional"]["scores"].values()) == pytest.approx(expected)
    assert result["dataset_score"] is None


def test_missed_variants_and_ambiguous_membership_cannot_earn_credit():
    split = family_diagnostic({"g": {"a": 50}, "h": {"b": 50}})
    assert split["conditional"]["scores"] is None and split["occurrence_coverage"] == 0
    mixed = family_diagnostic({"x": {"a": 10, "b": 10}, "y": {"c": 2, "d": 2}}, ambiguous={"x"})
    assert mixed["occurrence_coverage"] == 4 / 24 and mixed["multi_form_families"] == 1
    assert mixed["dataset_score"] is None
    with pytest.raises(ValueError):
        family_diagnostic({"x": {"a": 1}, "y": {"a": 2}})
