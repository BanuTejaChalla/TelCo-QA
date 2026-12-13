"""Tiny local runs only. Historical rescoring uses temporary manifests."""
import json
from pathlib import Path

import pytest

from main import main
from src import engine, master_score
from src.engine import Options, evaluate, rescore_manifest
from src.master_score import freeze_profile, score_manifest


@pytest.fixture
def data(tmp_path):
    path = tmp_path / "test.csv"
    path.write_text("text,topic\nhello,A\nhi,B\n", encoding="utf8")
    return path


def manifest_path(root, run):
    return root / run["run_id"] / "manifest.json"


def test_opt_in_single_execution_and_partial_bounds(tmp_path, data, monkeypatch):
    plain = evaluate(data, output=tmp_path, metrics=["M04"], scoring=None)
    assert "master_score" not in plain
    assert "master_score" not in json.loads(manifest_path(tmp_path, plain).read_bytes())
    calls = []
    handler = engine.HANDLERS["M04"]

    def counted(*args):
        calls.append("M04")
        return handler(*args)

    monkeypatch.setitem(engine.HANDLERS, "M04", counted)
    run = evaluate(data, output=tmp_path, metrics=["M04"], scoring={})
    assert calls == ["M04"]
    assert run["results"] == plain["results"]
    assert run["status"] == plain["status"] == "complete"
    assert json.loads(manifest_path(tmp_path, run).read_bytes()) == run
    score = run["master_score"]
    assert score == score_manifest(run, {})
    defaults = Path(__file__).resolve().parents[1] / "config/metric_weights.json"
    assert score["profile"]["weights"] == json.loads(defaults.read_bytes()) == master_score.DEFAULT_WEIGHTS
    assert score["state"] == "partial" and score["mqs"] is None
    assert score["components"]["M04"]["contribution"] == score["known_points"] == 10
    assert score["weight_coverage"] == .10 and score["unresolved_weight"] == .90
    assert score["completion_range"] == [10, 100]


def test_pending_review_keeps_weight(tmp_path):
    path = tmp_path / "review.csv"
    path.write_text("text,tag\n" + "baagundi baagundhi,A\n" * 4)
    run = evaluate(path, output=tmp_path, metrics=["M02", "M04"], options=Options(annotations=("tag",), m02_version="v1"),
                   scoring={"weights": dict(M01=0, M02=3, M03=0, M04=2, M05=0)})
    result = run["results"]["M02"]
    score = run["master_score"]
    assert result["status"] == "pending_review"
    assert score["state"] == "partial" and score["completion_range"] == [40, 100]
    m = score["components"]["M02"]
    assert m["contribution"] is None and m["effective_weight"] == .6
    assert m["coverage"]["pending_pairs"] > 0
    assert m["warnings"] == result["warnings"]
    assert (tmp_path / run["run_id"] / "M02/review.csv").is_file()


def test_documented_exclusion_frozen(tmp_path):
    path = tmp_path / "plain.csv"
    path.write_text("text\nhello\nhi\n")
    settings = dict(purpose="Unsupervised text", review_policy="No pairs in scope",
                    sampling_plan="All rows", weights=dict(M01=0, M02=0, M03=3, M04=1, M05=0),
                    exclusions={"M04": dict(reason="No annotations required", evidence="Study plan sec 2")})
    frozen = freeze_profile(settings)
    run = evaluate(path, metrics=["M03", "M04"], output=tmp_path, scoring=frozen)
    assert run["status"] == "partial" and run["results"]["M04"]["status"] == "not_applicable"
    score = run["master_score"]
    assert score["mode"] == "frozen" and score["state"] == "complete"
    assert score == rescore_manifest(manifest_path(tmp_path, run), frozen)
    assert score["profile"]["exclusions"] == settings["exclusions"]
    assert score["components"]["M03"]["effective_weight"] == 1
    assert score["mqs"] == run["results"]["M03"]["measurements"]["naturalness"]["value"]
    del settings["exclusions"]
    assert rescore_manifest(run, settings)["unresolved"] == ["M04"]


def test_target_alone_is_not_an_objective(tmp_path, data):
    run = evaluate(data, output=tmp_path, metrics=["M05"], options=Options(domain="topic", target="A"),
                   scoring={})
    assert run["status"] == "complete"
    assert run["results"]["M05"]["measurements"]["target_share"]["value"] == 50
    assert run["master_score"]["state"] == "unavailable"
    assert run["master_score"]["mqs"] is None
    assert "source" in run["master_score"]["components"]["M05"]["reason"]


def test_rescore_saved_manifest_read_only(tmp_path, data, monkeypatch):
    run = evaluate(data, output=tmp_path, metrics=["M05"], options=Options(domain="topic"), scoring=None)
    path = manifest_path(tmp_path, run)
    original = path.read_bytes()
    data.unlink()
    monkeypatch.setattr(engine, "HANDLERS", {})
    settings = dict(weights=dict(M01=0, M02=0, M03=0, M04=0, M05=1),
                    domain=dict(source="existing", target="B", minimum=.8))
    score = rescore_manifest(path, settings)
    assert score["state"] == "provisional" and score["mqs"] == 62.5
    assert score == rescore_manifest(run, settings) == rescore_manifest(str(path), settings)
    assert json.loads(json.dumps(score, allow_nan=False)) == score
    assert "master_score" not in run
    assert path.read_bytes() == original


@pytest.mark.parametrize("failure", ["exception", "nonfinite"])
def test_scoring_failure_isolated(tmp_path, data, monkeypatch, failure):
    def broken(manifest, profile):
        assert manifest["status"] == "complete" and manifest["finished"]
        manifest["results"].clear()
        if failure == "exception":
            raise RuntimeError("scoring unavailable")
        return {"state": "complete", "mqs": float("nan")}

    monkeypatch.setattr(master_score, "score_manifest", broken)
    run = evaluate(data, output=tmp_path, metrics=["M04"], scoring={})
    assert run["status"] == "complete"
    assert run["master_score"]["state"] == "unavailable" and run["master_score"]["mqs"] is None
    assert run["results"]["M04"]["measurements"]["availability"]["value"] == 100
    assert (tmp_path / run["run_id"] / "M04/columns.csv").is_file()
    assert json.loads(manifest_path(tmp_path, run).read_bytes()) == run


def test_cli_exploratory_and_frozen_history(tmp_path, data, capsys):
    profile = tmp_path / "settings.json"
    settings = dict(purpose="Labels", review_policy="None", sampling_plan="All",
                    weights=dict(M01=0, M02=0, M03=0, M04=1, M05=0))
    profile.write_text(json.dumps(settings))
    assert main(["--input", str(data), "--metrics", "M04", "--output", str(tmp_path),
                 "--scoring", str(profile)]) == 0
    assert "MQS provisional 100.00" in capsys.readouterr().out
    path = next(tmp_path.glob("*/manifest.json"))
    original = path.read_bytes()
    frozen = tmp_path / "frozen.json"
    frozen.write_text(freeze_profile(settings).canonical)
    assert main(["--rescore", str(path), "--frozen-profile", str(frozen)]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["state"] == "complete" and report["mode"] == "frozen"
    assert path.read_bytes() == original
