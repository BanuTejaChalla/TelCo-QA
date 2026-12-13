"""Streamlit runs against synthetic, in-memory reports and a mocked evaluator."""
from copy import deepcopy
from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from src.engine import rescore_manifest
from src.master_score import DEFAULT_WEIGHTS, FrozenProfile, freeze_profile, score_manifest
from ui import evaluation, report_loader


@pytest.fixture
def manifest():
    return dict(schema_version=1, run_id="mock-run", status="partial", dataset=dict(name="Demo", rows=4),
                results={
                    "M02": dict(version="7c40028", status="pending_review",
                                coverage=dict(input_rows=4, pending_pairs=1)),
                    "M03": dict(version="V1", status="evaluated",
                                coverage=dict(input_rows=4, evaluated_rows=4, empty_rows=0),
                                measurements=dict(naturalness=dict(value=80, unit="percent", denominator=4,
                                                                   population="nonblank records"))),
                    "M04": dict(version="02aface", status="not_applicable", coverage=dict(input_rows=4)),
                    "M05": dict(version="3.1B", status="evaluated",
                                coverage=dict(input_rows=4, evaluated_rows=4, primary_rows=4,
                                              label_source="existing", missing_labels=0),
                                details=dict(label_source="existing", domains=["Books", "Music"],
                                             distribution=[dict(domain="Books", record_count=3),
                                                           dict(domain="Music", record_count=1)]))})


def app(manifest):
    at = AppTest.from_string(
        'import streamlit as st\nfrom ui.overview import overview\noverview(st.session_state["mock"])',
        default_timeout=20)
    at.session_state["mock"] = manifest
    return check(at)


def check(at):
    at.run()
    assert not at.exception, at.exception
    return at


def widget(items, label):
    return next(item for item in items if item.label == label)


def assessment(at):
    return at.session_state["mqs:mock-run:assessment"]


def test_defaults_partial_pending_and_reset(manifest, monkeypatch):
    monkeypatch.setattr(evaluation, "evaluate", lambda *a, **kw: pytest.fail("Unexpected evaluation"))
    at = app(manifest)
    defaults = json.loads((Path(__file__).resolve().parents[1] / "config/metric_weights.json").read_bytes())
    assert assessment(at)["profile"]["weights"] == defaults
    assert widget(at.metric, "Completion range / 100").value == "24.00 – 94.00"
    assert assessment(at)["mqs"] is None and assessment(at)["components"]["M02"]["score"] is None
    assert any("Pending candidate reviews" in c.value for c in at.caption)
    widget(at.number_input, "M03").set_value(60.)
    check(at)
    assert assessment(at)["weight_coverage"] == pytest.approx(60/130)
    widget(at.button, "Reset weights to defaults").click()
    check(at)
    assert assessment(at)["profile"]["weights"] == defaults
    for code in defaults:
        widget(at.number_input, code).set_value(0.)
    check(at)
    assert at.error and not at.download_button


def test_documented_exclusion(manifest):
    at = app(manifest)
    at.checkbox[0].check()
    check(at)
    assert at.error
    widget(at.text_input, "Exclusion justification").set_value("No supervision")
    widget(at.text_input, "Supporting evidence").set_value("Protocol section 1")
    check(at)
    assert assessment(at)["components"]["M04"]["effective_weight"] == 0
    assert assessment(at)["components"]["M03"]["effective_weight"] == pytest.approx(30/90)
    assert "N/A" in at.dataframe[0].value["Score"].tolist()


def test_target_needs_minimum_and_switches(manifest):
    at = app(manifest)
    at.selectbox[0].select("Target-domain dataset")
    check(at)
    widget(at.selectbox, "Scoring target").select("Books")
    check(at)
    assert "M05" in assessment(at)["unresolved"]
    widget(at.number_input, "Minimum target share (%)").set_value(80.)
    check(at)
    assert widget(at.metric, "Observed target share").value == "75.00%"
    assert widget(at.metric, "Target attainment / 100").value == "93.75"
    widget(at.selectbox, "Scoring target").select("Music")
    check(at)
    assert assessment(at)["components"]["M05"]["score"] == 31.25


def test_explicit_reference_and_custom_validation(manifest):
    at = app(manifest)
    at.selectbox[0].select("General-purpose dataset")
    check(at)
    assert at.radio[0].value is None
    assert "M05" in assessment(at)["unresolved"]
    at.radio[0].set_value("Uniform")
    widget(at.text_input, "Intended use").set_value("Mixed catalogue")
    check(at)
    widget(at.text_input, "Reference provenance").set_value("Independent plan")
    check(at)
    assert assessment(at)["components"]["M05"]["score"] == 75
    at.radio[0].set_value("Custom")
    check(at)
    widget(at.number_input, "Books (%)").set_value(60.)
    widget(at.number_input, "Music (%)").set_value(30.)
    check(at)
    assert "M05" in assessment(at)["unresolved"]
    widget(at.number_input, "Music (%)").set_value(40.)
    check(at)
    assert assessment(at)["components"]["M05"]["score"] == pytest.approx(85)


def test_legacy_auto_overview_replay_and_export(manifest, monkeypatch):
    from src.m02_protocol import POPULATION, POLICY
    manifest["config"] = {"m02_version": "auto"}
    manifest["results"]["M02"] = dict(
        status="evaluated", version="auto-7",
        measurements=dict(conditional_agreement=dict(value=40, unit="percent", denominator=5,
                                                     population=POPULATION)),
        details=dict(family_counts=[[2, 3]], evidence_protocol=POLICY),
        coverage=dict(input_rows=4, evaluated_rows=2, sample_rows=2, eligible_occurrences=5,
                      roman_occurrences=500, occurrence_coverage=.01, overflow=2, selected_types=10,
                      predicted_types=10, supported_families=1, unresolved_relationships=123),
        warnings=["Oversized postings skipped"])
    profile = dict(weights=dict(M01=0, M02=1, M03=1, M04=0, M05=0))
    manifest["master_score"] = dict(mode="exploratory", profile=profile, state="partial",
                                    mqs=None, completion_range=[40, 90], components={})
    original = deepcopy(manifest)
    exports = []
    download = st.download_button

    def capture(label, data, **kwargs):
        exports.append(json.loads(data))
        return download(label, data, **kwargs)

    monkeypatch.setattr(st, "download_button", capture)
    monkeypatch.setattr(evaluation, "evaluate", lambda *a, **kw: pytest.fail("Unexpected evaluation"))
    at = app(manifest)
    assert assessment(at)["mqs"] == 60
    assert any("123 unresolved links" in c.value and "1.00%" in c.value for c in at.caption)
    widget(at.number_input, "M02").set_value(3.)
    check(at)
    score = exports[-1]
    assert score["mqs"] == 50 and score["state"] == "provisional" and score["mode"] == "exploratory"
    assert score["config"] == manifest["config"]
    assert score["components"]["M02"]["warnings"] == ["Oversized postings skipped"]
    assert score["components"]["M02"]["coverage"]["overflow"] == 2
    assert original == manifest


def test_frozen_copy_export_and_history(manifest, monkeypatch):
    manifest["dataset"]["sha256"] = "a" * 64
    manifest["config"] = {"text": "body"}
    manifest["results"]["M02"]["warnings"] = ["Review needed"]
    settings = dict(weights=dict.fromkeys(DEFAULT_WEIGHTS, 0), purpose="Naturalness",
                    sampling_plan="Full", review_policy="No review")
    settings["weights"]["M03"] = 1
    manifest["master_score"] = score_manifest(manifest, freeze_profile(settings))
    original = deepcopy(manifest)
    exports = []
    real_download = st.download_button

    def capture(label, payload, **kwargs):
        exports.append(json.loads(payload))
        return real_download(label, payload, **kwargs)

    monkeypatch.setattr(st, "download_button", capture)
    at = app(manifest)
    assert assessment(at)["state"] == "complete"
    assert rescore_manifest(manifest, freeze_profile(exports[-1]["profile"])) == exports[-1]
    at.radio[0].set_value("Explore a copy")
    check(at)
    assert assessment(at)["state"] == "provisional"
    widget(at.number_input, "M02").set_value(1.)
    check(at)
    assert exports[-1] == assessment(at)
    assert exports[-1]["completion_range"] == [40, 90]
    assert exports[-1]["components"]["M02"]["coverage"]["pending_pairs"] == 1
    assert exports[-1]["components"]["M02"]["warnings"] == ["Review needed"]
    assert exports[-1]["dataset"]["sha256"] == manifest["dataset"]["sha256"]
    assert exports[-1]["config"] == manifest["config"]
    assert rescore_manifest(manifest, exports[-1]["profile"]) == exports[-1]
    at.radio[0].set_value("Saved assessment")
    check(at)
    assert exports[-1] == original["master_score"]
    assert manifest == original


@pytest.mark.parametrize("domain", [
    {"source": "existing", "target": "Books", "minimum": 2.0},
    {"source": "existing", "reference": {"Books": -0.1, "Music": 1.1}, "provenance": "Design"},
    None,
])
def test_invalid_saved_domain_is_editable(manifest, domain):
    manifest["master_score"] = score_manifest(manifest, {"domain": domain, "purpose": "Study"})
    original = deepcopy(manifest)
    at = app(manifest)
    at.radio[0].set_value("Explore a copy")
    check(at)
    assert any("M05" in w.value for w in at.warning)
    assert "M05" in assessment(at)["unresolved"]
    assert manifest == original


@pytest.mark.parametrize("domain", [
    {"source": "existing", "target": "Books", "minimum": 1},
    {"source": "existing", "reference": {"Books": 1, "Music": 0}, "provenance": "Design"},
])
def test_integer_proportions_survive_exploratory_copy(manifest, domain):
    manifest["master_score"] = score_manifest(manifest, {"domain": domain, "purpose": "Study"})
    at = app(manifest)
    at.radio[0].set_value("Explore a copy")
    check(at)
    assert assessment(at)["components"]["M05"]["score"] == 75


def test_historical_unavailable_and_sampling(manifest):
    manifest["results"] = {"M01": dict(status="blocked", warnings=["No snapshot"],
                                       coverage=dict(input_rows=4, sample_rows=2))}
    at = app(manifest)
    assert widget(at.metric, "Master Quality Score / 100").value == "—"
    assert any("No snapshot" in w.value for w in at.warning)
    assert any("Sampled" in c.value for c in at.caption)
    assert "master_score" not in manifest


def test_navigation(monkeypatch, manifest):
    monkeypatch.setattr(report_loader, "discover_runs", lambda _: ({"mock-run": manifest}, []))
    at = AppTest.from_file(str(Path(__file__).resolve().parents[1]/"dashboard.py"), default_timeout=20)
    check(at)
    assert at.title[0].value == "New evaluation"
    for page in ("Overview", "M03 — Naturalness", "Run History", "Export Reports"):
        widget(at.sidebar.radio, "Navigation").set_value(page)
        check(at)
    assert len(at.download_button) == 2


@pytest.fixture
def upload_root():
    # Leave space for the SHA-256 upload directory under Windows path limits.
    with TemporaryDirectory(dir=Path.cwd()) as folder:
        yield folder


def test_research_before_run_and_no_repeat(upload_root, manifest, monkeypatch):
    upload = BytesIO(b"text\nhi\nhello\nhi\nhello\n")
    upload.name = "test.csv"
    calls = []

    def fake(*args, scoring, **kwargs):
        assert isinstance(scoring, FrozenProfile)
        calls.append(scoring)
        return dict(manifest, master_score=score_manifest(manifest, scoring))

    monkeypatch.setattr(st, "file_uploader", lambda *a, **kw: None if kw.get("key") else upload)
    monkeypatch.setattr(evaluation, "evaluate", fake)
    at = AppTest.from_string(
        f"from pathlib import Path\nfrom ui.evaluation import evaluation_page\nevaluation_page(Path({upload_root!r}))",
        default_timeout=20)
    check(at)
    at.multiselect[0].set_value(["M03"])
    check(at)
    widget(at.checkbox, "Use a frozen research profile").check()
    check(at)
    assert widget(at.button, "Run evaluation").disabled
    widget(at.text_input, "Intended use").set_value("Naturalness")
    widget(at.text_input, "Review policy").set_value("No review")
    for code in ("M01", "M02", "M04", "M05"):
        widget(at.number_input, code).set_value(0.)
    check(at)
    widget(at.button, "Run evaluation").click()
    check(at)
    assert len(calls) == 1 and assessment(at)["mode"] == "frozen"
    widget(at.radio, "Assessment").set_value("Explore a copy")
    check(at)
    at.number_input(key="mqs:mock-run:M03").set_value(10.)
    check(at)
    assert len(calls) == 1 and assessment(at)["mode"] == "exploratory"
    assert json.loads(calls[0].canonical)["weights"]["M03"] == DEFAULT_WEIGHTS["M03"]
