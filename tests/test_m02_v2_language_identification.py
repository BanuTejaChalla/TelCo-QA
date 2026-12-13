"""Offline Phase 6E rules and sampling tests."""
import pytest

from experiments import m02_v2_language_identification as lang


def test_cross_domain_disjoint_split_and_boundaries(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    a.write_bytes(b"Word te\nend en\n\nrepeat te\nFIRST te\nnext en\n\nlast en\n")
    b.write_bytes(b"Repeat en\n\nWORD en\nend en\nnew te\n")
    split = lang.split_samples({"a": a, "b": b}, 1, 1)
    assert split["development"]["a"] == [("Word", ("end",), "te")]
    assert split["evaluation"]["a"] == [("FIRST", ("repeat", "next"), "te")]
    assert split["evaluation"]["b"] == [("new", ("end",), "te")]
    with pytest.raises(ValueError):
        lang.split_samples({"a": a}, 1, 10)


def test_optional_hint_and_lexical_confirmation():
    predictions = {"sample": {"hypothesis": "తెలుగు"}}
    for hint in (None, "other", "uncertain"):
        assert lang.identify("Sample", (), predictions, {"తెలుగు"}, lambda w: 0, hint) == "te"
    assert lang.identify("sample", (), predictions, set(), lambda w: 0) == "uncertain"
    assert lang.identify("sample", (), {}, set(), lambda w: 5) == "en"
    assert lang.identify("sample", (), predictions, {"తెలుగు"}, lambda w: 0, ambiguous=True) == "uncertain"


def test_context_only_supports_weak_lexical_matches():
    p = {"left": {"hypothesis": "అ"}, "right": {"alternatives": [["ఆ", -1]]}}
    def call(neighbors):
        return lang.identify("right", neighbors, p, {"అ", "ఆ"}, lambda w: 0)
    assert call([]) == "uncertain"
    assert call(["left"]) == "te"
    assert lang.identify("xyz", ["left"], p, {"అ"}, lambda w: 0) == "uncertain"


@pytest.mark.parametrize("word, expected", [
    ("తెలుగు", "te"), ("ಕನ್ನಡ", "other"), ("हिन्दी", "other"),
    ("nameలో", "uncertain"), ("123", "uncertain"), ("", "uncertain"),
])
def test_script_routing(word, expected):
    assert lang.identify(word, (), {}, set(), lambda w: 0) == expected


def test_other_and_abstention_are_distinct():
    report = lang.summarize([("x", (), "te"), ("y", (), "en"), ("z", (), "te")],
                            ["te", "other", "uncertain"])
    assert report["classes"]["te"]["recall"] == .5
    assert report["classes"]["en"]["precision"] is None
    assert report["binary"] == 1 and report["coverage"] == 2/3


def test_conflicting_cues_abstain():
    preds = {"word": {"hypothesis": "అ"}}
    assert lang.identify("word", (), preds, {"అ"}, lambda _: 2.1) == "uncertain"
    assert lang.identify("word", (), preds, {"అ"}, lambda _: 5, "te") == "uncertain"
    assert lang.identify("word", (), preds, {"అ"}, lambda _: 0, "en") == "uncertain"


def test_labels_do_not_enter_prediction():
    a = [("language", (), "te")]
    b = [("language", (), "en")]
    assert lang.predict_rows(a, {}, set(), {}) == lang.predict_rows(b, {}, set(), {})


def test_family_audit_separates_contamination_and_reference_recall(monkeypatch):
    from experiments import m02_v2_hybrid as hybrid
    # Force an ambiguous English distractor and verify that all its uses must pass.
    decisions = {("aaa", "aaaa"): (True, "test"), ("bbb", "bbbb"): (True, "test")}
    monkeypatch.setattr(hybrid, "discover", lambda *args: (decisions, 0))
    targets = {"aaa": "x", "aaaa": "x", "bbb": "y"}
    predictions = {w: {"hypothesis": "అ"} for w in (*targets, "bbbb")}
    extra = [("bbbb", (), "en"), ("BBBB", (), "en")]
    hints = dict.fromkeys(predictions, "te")
    hints["BBBB"] = "en"
    report = lang.family_test(targets, predictions, hints, set(), extra)
    assert report["ftr"]["english_admitted"] == 0
    assert report["ftr"]["english_links"] == 0
    hints["BBBB"] = "te"
    report = lang.family_test(targets, predictions, hints, set(), extra)
    assert report["ftr"]["english_links"] == 1
    assert report["ftr"]["links"]["recall"] == 1
    assert report["ftr"]["links"]["proposed"] == 1


def test_cache_protection(tmp_path):
    path = tmp_path / "cache.json"
    lang.save(path, {"old": True})
    with pytest.raises(FileExistsError):
        lang.save(path, {})
    with pytest.raises(ValueError):
        lang.fill_cache(["token"] * 769, tmp_path / "large")
    assert lang.load(path) == {"old": True}
