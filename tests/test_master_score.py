"""Synthetic v0.1 evidence only. No model, dataset or engine execution."""
from copy import deepcopy
import json

import pytest

from src.master_score import freeze_profile, score_manifest


def pct(value, n, population):
    return dict(value=value, unit="percent", denominator=n, population=population)


@pytest.fixture
def plan():
    return dict(purpose="Specialist corpus", sampling_plan="All rows", review_policy="All pairs",
                domain=dict(source="existing", target="A", minimum=1))


@pytest.fixture
def run():
    def result(version, coverage, measurements, **details):
        return dict(version=version, status="evaluated", coverage=dict(input_rows=10, **coverage),
                    measurements=measurements, details=details)

    return dict(dataset=dict(rows=10, sha256="fixture"), results={
        "M01": result("V5", dict(sample_rows=10, evaluated_rows=10, segment_letters=1000,
                                 alphabetic=1000, characters=1100), {
            "latin_plus_telugu_character_share_pct": pct(100, 1000, "alphabetic characters"),
            "unicode_text_validity_pct": pct(100, 1100, "characters")},
            language_segment_character_distribution={
                "Telugu": dict(alphabetic_character_count=512),
                "Odia": dict(alphabetic_character_count=488)}, weights_sha256={"ftn": "abc"}),
        "M02": result("7c40028", dict(eligible_occurrences=40, candidate_pairs=8,
                                     reviewed_pairs=8, pending_pairs=0),
                      {"consistency": pct(60, 40, "eligible reviewed occurrences")}),
        "M03": result("V1", dict(evaluated_rows=10, empty_rows=0),
                      {"naturalness": pct(90, 10, "nonblank records")}),
        "M04": result("02aface", dict(evaluated_rows=10, columns=1),
                      {"availability": pct(100, 1, "annotation columns")}),
        "M05": result("3.1B", dict(label_source="existing", primary_rows=10, evaluated_rows=10,
                                  missing_labels=0), {}, label_source="existing", domains=["A", "B"],
                      distribution=[dict(domain="A", record_count=7), dict(domain="B", record_count=3)])
    })


def test_frozen_and_exploratory_rescoring(run, plan):
    original = deepcopy(run)
    frozen = freeze_profile(plan)
    plan["domain"]["minimum"] = 0.5
    research = score_manifest(run, frozen)
    assert research["state"] == "complete"
    assert research["mqs"] == pytest.approx(78.5)
    assert research["components"]["M01"]["provenance"]["weights_sha256"]["ftn"] == "abc"
    exploratory = score_manifest(run, plan)
    assert exploratory["state"] == "provisional"
    assert exploratory["mqs"] == pytest.approx(89)
    assert exploratory["profile_id"] != research["profile_id"]
    assert score_manifest(run, frozen) == research
    assert run == original
    json.dumps(research, allow_nan=False)


@pytest.mark.parametrize("status,pending,reviewed", [
    ("pending_review", 0, 8), ("evaluated", 1, 7), ("evaluated", 0, 7), ("blocked", 0, 8),
    ("failed", 0, 8), ("not_applicable", 0, 8)])
def test_unresolved_review_never_renormalized(run, plan, status, pending, reviewed):
    m = run["results"]["M02"]
    m["status"] = status
    m["coverage"].update(pending_pairs=pending, reviewed_pairs=reviewed)
    report = score_manifest(run, freeze_profile(plan))
    assert report["state"] == "partial" and report["mqs"] is None
    assert report["components"]["M02"]["contribution"] is None
    assert report["weight_coverage"] == pytest.approx(.85)
    assert report["unresolved_weight"] == pytest.approx(.15)
    assert report["known_points"] == pytest.approx(69.5)
    assert report["completion_range"] == pytest.approx([69.5, 84.5])


def test_documented_exclusion_only(run, plan):
    run["results"]["M04"]["status"] = "not_applicable"
    assert score_manifest(run, plan)["unresolved_weight"] == .10
    plan["exclusions"] = {"M04": {"reason": "Unsupervised task"}}
    assert score_manifest(run, plan)["state"] == "unavailable"
    plan["exclusions"]["M04"]["evidence"] = "Annotation-free protocol, section 2"
    report = score_manifest(run, freeze_profile(plan))
    assert report["mqs"] == pytest.approx(68.5 / .90)
    assert "M04" not in report["applicable"]
    assert report["components"]["M05"]["effective_weight"] == pytest.approx(35/90)


def test_m01_conditional_and_abstentions(run, plan):
    r = run["results"]["M01"]
    r["details"]["language_segment_character_distribution"] = {
        k: dict(alphabetic_character_count=v) for k, v in
        dict(Telugu=400, English=100, Unknown=200, Odia=200, Other=100).items()}
    r["measurements"]["mean_confidence_of_accepted_model_segments"] = {"value": 1.1}
    report = score_manifest(run, freeze_profile(plan))
    m = report["components"]["M01"]
    assert report["state"] == "provisional"
    assert m["identified_fraction"] == .8 and m["unknown_letters"] == 200
    assert m["conditional_language_fit"] == 62.5
    assert m["language_counts"]["Odia"] == 200
    assert m["score"] == pytest.approx(625000 ** (1/3))
    assert m["language_bounds"] == [50, 70]
    assert m["score_bounds"] == pytest.approx([500000 ** (1/3), 700000 ** (1/3)])
    assert m["measurements"]["mean_confidence_of_accepted_model_segments"]["value"] == 1.1


@pytest.mark.parametrize("letters", [0, 999, 1000])
def test_m01_missing_or_mismatched_evidence(run, plan, letters):
    run["results"]["M01"]["details"]["language_segment_character_distribution"] = {
        "Unknown": dict(alphabetic_character_count=letters)}
    assert score_manifest(run, plan)["unresolved"] == ["M01"]


def test_zero_and_unavailable(run, plan):
    plan["weights"] = dict(M01=0, M02=1, M03=0, M04=0, M05=0)
    m = run["results"]["M02"]["measurements"]["consistency"]
    m["value"] = 0
    assert score_manifest(run, plan)["mqs"] == 0
    m["value"] = None
    report = score_manifest(run, plan)
    assert report["state"] == "unavailable" and report["mqs"] is None


def test_explicit_reference_and_unseen_mass(run, plan):
    assert score_manifest(run)["unresolved"] == ["M05"]
    plan["domain"] = dict(source="existing", reference={"A": .5, "B": .3, "C": .2},
                          provenance="Independent deployment mix")
    assert score_manifest(run, plan)["components"]["M05"]["score"] == pytest.approx(80)
    plan["domain"]["reference"] = {"A": 1}
    assert score_manifest(run, plan)["unresolved"] == ["M05"]
    plan["domain"]["mapping"] = {"B": "A"}
    assert score_manifest(run, plan)["components"]["M05"]["score"] == 100


def test_sample_and_evidence_requirement(run, plan):
    run["results"]["M01"]["coverage"].update(sample_rows=5, evaluated_rows=5)
    assert score_manifest(run, freeze_profile(plan))["state"] == "provisional"
    plan["evidence"] = {"M01": {"require_full": True}, "M03": {"min_denominator": 11}}
    report = score_manifest(run, freeze_profile(plan))
    assert report["unresolved"] == ["M01", "M03"]
    assert report["completion_range"] == pytest.approx([43.5, 83.5])


def test_pending_review_cannot_be_excluded(run, plan):
    plan["exclusions"] = {"M02": {"reason": "No relevant variation", "evidence": "Pilot study"}}
    run["results"]["M02"]["coverage"].update(pending_pairs=1, reviewed_pairs=7)
    report = score_manifest(run, freeze_profile(plan))
    assert report["conflicting_exclusions"] == ["M02"]
    assert report["state"] == "partial" and report["mqs"] is None
    assert report["unresolved_weight"] == pytest.approx(.15)


def test_yama_zero_target_and_failed_prediction(run, plan):
    r = run["results"]["M05"]
    r["coverage"].update(label_source="yama", sample_rows=8, unsampled_rows=2,
                         attempted_rows=8, successful_predictions=7, primary_rows=7,
                         evaluated_rows=7, missing_labels=1)
    r["details"].update(label_source="yama", snapshot="test-revision")
    r["details"]["distribution"][1]["record_count"] = 0
    plan["domain"] = dict(source="yama", target="B", minimum=.8)
    report = score_manifest(run, freeze_profile(plan))
    assert report["state"] == "provisional"
    m = report["components"]["M05"]
    assert m["score"] == 0 and m["contribution"] == 0
    assert len(m["flags"]) == 2
    assert m["provenance"]["snapshot"] == "test-revision"
    plan["domain"]["target"] = "Absent"
    assert score_manifest(run, plan)["unresolved"] == ["M05"]


@pytest.mark.parametrize("objective", [
    {"target": "A"}, {"target": "A", "minimum": 0}, {"minimum": .8},
    {"reference": {"A": .7, "B": .3}},
    {"reference": {"A": .7, "B": .4}, "provenance": "Design"},
])
def test_no_implicit_domain_objective(run, plan, objective):
    plan["domain"] = dict(source="existing", **objective)
    report = score_manifest(run, plan)
    assert report["mqs"] is None and report["unresolved"] == ["M05"]
    assert report["unresolved_weight"] == .35


def test_omitted_metrics_and_invalid_profile(run, plan):
    run["results"] = {"M04": run["results"]["M04"]}
    report = score_manifest(run, plan)
    assert report["completion_range"] == pytest.approx([10, 100])
    plan["weights"] = dict(M01=0, M02=0, M03=0, M04=0, M05=0)
    assert score_manifest(run, plan)["state"] == "unavailable"
    plan["weights"]["M04"] = -1
    assert score_manifest(run, plan)["state"] == "unavailable"
