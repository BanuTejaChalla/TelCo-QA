"""Bounded Phase 7 integration fixtures. No model or external dataset required."""
from copy import deepcopy
from io import BytesIO
import json
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory

import pandas as pd
import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from main import main
from src import m02_evidence as evidence, m02_v2, models
from src.engine import Options, evaluate, rescore_manifest
from src.indic_worker import CachedModel
from src.master_score import freeze_profile


def prediction(w):
    form = "అ" if w.startswith("z") else "ఆ"
    return dict(hypothesis=form, alternatives=[[form, -1], ["ఇ", -2]])


@pytest.fixture
def synthetic(monkeypatch):
    def cached(words, size, python, notify):
        notify("Cached vocabulary", len(words), len(words))
        return {w: prediction(w) for w in words}, dict.fromkeys(words, "te"), {"అ", "ఆ"}, 0

    monkeypatch.setattr(m02_v2, "automatic_evidence", cached)
    monkeypatch.setattr(m02_v2, "frequency", lambda _: 0)
    return pd.DataFrame({"novel": ["zaara zara khema khemaa"] * 4, "topic": ["X", "X", "X", "Y"]})


SETTINGS = dict(weights=dict(M01=0, M02=15, M03=0, M04=0, M05=35),
                purpose="Uniform design", domain=dict(source="existing", reference={"X": .5, "Y": .5},
                                                      provenance="Prior study design"))


@pytest.mark.parametrize("ext", ["csv", "xlsx"])
def test_no_review_needed(synthetic, tmp_path, ext):
    path = tmp_path / ("new." + ext)
    (synthetic.to_csv if ext == "csv" else synthetic.to_excel)(path, index=False)
    events = []
    run = evaluate(path, metrics=["M02", "M05"], output=tmp_path, options=Options(text="novel", domain="topic"),
                   scoring=SETTINGS, progress=lambda *event: events.append(event))
    assert any(e[1] == "Cached vocabulary" for e in events)
    score = run["master_score"]
    assert run["status"] == "complete" and score["state"] == "provisional"
    assert score["components"]["M05"]["contribution"] == pytest.approx(52.5)
    assert score["components"]["M02"]["score"] == pytest.approx(300/7)
    assert score["components"]["M02"]["provenance"]["evidence_protocol"]["id"] == "exploratory-7.1"
    assert not list((tmp_path / run["run_id"]).rglob("*review*"))
    frozen = freeze_profile(dict(SETTINGS, sampling_plan="All", review_policy="Review required"))
    assert rescore_manifest(run, frozen)["unresolved"] == ["M02"]
    stricter = dict(SETTINGS, evidence={"M02": {"require_full": True}})
    assert rescore_manifest(run, stricter)["state"] == "partial"
    damaged = deepcopy(run)
    damaged["results"]["M02"]["coverage"]["eligible_occurrences"] = 15
    assert rescore_manifest(damaged, SETTINGS)["mqs"] is None
    assert rescore_manifest(run, dict(SETTINGS, weights=dict(SETTINGS["weights"], M02=0)))["mqs"] == 75


@pytest.mark.parametrize("text", ["zaara", "zaara zara", "zaara zara khema khemaa"])
def test_insufficient(synthetic, text, tmp_path):
    path = tmp_path / "tiny.csv"
    path.write_text("text\n" + (text + "\n") * (4 if "kh" not in text else 1))
    run = evaluate(path, metrics=["M02"], output=tmp_path, scoring={})
    result = run["results"]["M02"]
    assert result["details"]["limitations"]
    assert run["master_score"]["components"]["M02"]["score"] == result["measurements"]["conditional_agreement"]["value"]
    if "zara" not in text or "kh" in text:
        assert result["measurements"]["conditional_agreement"]["value"] is None


def test_beyond_256_and_resume(tmp_path, monkeypatch):
    for name in ("CACHE", "PILOT", "VALIDATION"):
        monkeypatch.setattr(evidence, name, tmp_path / name)
    calls = []

    class Process:
        def __init__(self, cmd, **kwargs):
            self.action = cmd[-1]
            self.stdin = self.stdout = self

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def write(self, message):
            self.payload = json.loads(message)

        def flush(self):
            pass

        def readline(self):
            if self.action == "auto-xl":
                calls.extend(self.payload)
                return json.dumps({w: prediction(w) for w in self.payload})
            return json.dumps({w: {"prediction": p, "hint": "te", "native": ["ఆ"]}
                               for w, p in self.payload.items()})

    monkeypatch.setattr(evidence.subprocess, "Popen", Process)
    words = ["sample"+chr(97+i//26)+chr(97+i%26) for i in range(270)]

    def interrupt(stage, done, total):
        if stage == "Checkpointed types" and done == 64:
            raise RuntimeError("interruption")

    with pytest.raises(RuntimeError, match="interruption"):
        evidence.automatic_evidence(words, 64, None, interrupt)
    path = tmp_path / "text.csv"
    path.write_text("text\n" + "\n".join(words))
    for expected in (206, 0):
        run = evaluate(path, metrics=["M02"], options=Options(full=True, m02_batch_size=64), output=tmp_path)
        c = run["results"]["M02"]["coverage"]
        assert c["predicted_types"] == 270 and c["inferred_types"] == expected
    assert calls == words


def test_release_low_coverage_scoring_and_replay(tmp_path, synthetic, monkeypatch):
    from src import engine

    # One supported family, plus unrelated Roman occurrences outside the denominator.
    synthetic["novel"] = "zaara zara " + "x " * 40
    path = tmp_path / "sparse.csv"
    synthetic.to_csv(path, index=False)
    r = evaluate(path, output=tmp_path, metrics=["M02", "M05"], options=Options(text="novel", domain="topic"))
    assert r["master_score"]["mode"] == "exploratory"
    m = r["results"]["M02"]
    assert 0 < m["coverage"]["occurrence_coverage"] < .1
    m["coverage"].update(overflow=3, unresolved_relationships=22)
    m["warnings"].append("Candidate retrieval skipped oversized postings.")
    r["master_score"]["profile"] = SETTINGS
    historical = tmp_path / "historical.json"
    historical.write_text(json.dumps(r))
    original = historical.read_bytes()
    monkeypatch.setattr(engine, "HANDLERS", {})
    monkeypatch.setattr(m02_v2, "automatic_evidence", lambda *a: pytest.fail("Unexpected inference"))
    score = rescore_manifest(historical)
    assert score["state"] == "provisional"
    assert score["mqs"] == pytest.approx(.3 * 300/7 + .7 * 75)
    assert any("oversized" in flag for flag in score["components"]["M02"]["flags"])
    assert score["components"]["M02"]["coverage"]["unresolved_relationships"] == 22
    frozen = freeze_profile(dict(SETTINGS, sampling_plan="Full", review_policy="Reviewed only"))
    research = rescore_manifest(historical, frozen)
    assert research["mqs"] is None and research["unresolved"] == ["M02"]
    assert historical.read_bytes() == original
    for value in (None, float("nan"), float("inf")):
        m["measurements"]["conditional_agreement"]["value"] = value
        assert rescore_manifest(r, SETTINGS)["mqs"] is None


def test_release_low_coverage_all_five(synthetic, tmp_path, monkeypatch):
    from src import engine

    def language(data, opt, folder, result, notify):
        result.coverage.update(sample_rows=4, evaluated_rows=4, segment_letters=100,
                               alphabetic=100, characters=100)
        result.details["language_segment_character_distribution"] = {"English": {"alphabetic_character_count": 100}}
        result.measure("latin_plus_telugu_character_share_pct", 100, "percent", 100, "alphabetic characters")
        result.measure("unicode_text_validity_pct", 100, "percent", 100, "characters")

    monkeypatch.setitem(engine.HANDLERS, "M01", language)
    synthetic["novel"] = "zaara zara " + "x " * 40
    path = tmp_path / "all.xlsx"
    synthetic.to_excel(path, index=False)
    r = evaluate(path, output=tmp_path, options=Options(text="novel", domain="topic", annotations=("topic",)),
                 scoring=dict(purpose="Equal allocation", domain=SETTINGS["domain"]))
    score = r["master_score"]
    assert r["status"] == "complete" and score["state"] == "provisional"
    assert score["components"]["M02"]["contribution"] == pytest.approx(.15 * 300/7)
    assert score["components"]["M05"]["contribution"] == pytest.approx(.35 * 75)
    assert score["mqs"] == pytest.approx(sum(c["contribution"] for c in score["components"].values()))


def test_yama_resume_and_duplicate_record_ids(tmp_path, monkeypatch):
    path = tmp_path / "rows.csv"
    path.write_text("text\n" + "alpha\n"*64 + "beta\n")
    snapshot = tmp_path / "weights"
    snapshot.mkdir()
    (snapshot / "model.safetensors").touch()
    calls = []

    class Fake:
        def predict_batch(self, texts, prompt, batch_size):
            calls.append(len(texts))
            return [{"answers": {"domain": {"choice": "sports"}}}] * len(texts)

    monkeypatch.setattr(models, "load_yama", lambda _: Fake())

    def interrupt(code, stage, done, *args):
        if stage == "Yama records" and done == 64:
            raise RuntimeError("interrupted")

    def run(callback=None):
        return evaluate(path, metrics=["M05"], output=tmp_path, progress=callback,
                        options=Options(yama_path=str(snapshot), full=True))

    interrupted = run(interrupt)
    assert interrupted["status"] == "failed", interrupted["results"]["M05"]["warnings"]
    second = run()
    assert second["results"]["M05"]["coverage"]["cached_rows"] == 64
    assert run()["results"]["M05"]["coverage"]["cached_rows"] == 65
    assert calls == [64, 1]
    rows = pd.read_csv(tmp_path / second["run_id"] / "M05/records.csv")
    assert rows.record_id.tolist() == list(range(1, 66))


def test_indic_segment_cache_preserves_raw_confidence(tmp_path):
    db = sqlite3.connect(tmp_path / "test.db")
    db.execute("CREATE TABLE predictions(key TEXT PRIMARY KEY, reply TEXT)")

    class Raw:
        def predict(self, text, k):
            return ["unexpected"], [1.021]

    first = CachedModel(db, "ftr", Raw).predict("a")
    replay = CachedModel(db, "ftr", lambda: pytest.fail("duplicate call"))
    assert replay.predict("a") == first == [["unexpected"], [1.021]]
    db.close()


@pytest.mark.parametrize("args,score", [(["--uniform-reference"], 75), (["--target", "Y", "--target-minimum", ".5"], 50)])
def test_cli_objective(synthetic, tmp_path, args, score):
    path = tmp_path / "data.csv"
    synthetic.to_csv(path, index=False)
    assert main(["--input", str(path), "--metrics", "M05", "--domain", "topic", "--text", "novel",
                 "--output", str(tmp_path), *args]) == 0
    saved = json.loads(next(tmp_path.glob("*/manifest.json")).read_bytes())
    assert saved["master_score"]["components"]["M05"]["score"] == score


def test_configure_before_evaluation(synthetic, monkeypatch):
    upload = BytesIO(synthetic.rename(columns={"novel": "text", "topic": "domain"}).to_csv(index=False).encode())
    upload.name = "new.csv"
    monkeypatch.setattr(st, "file_uploader", lambda *a, **kw: upload)
    with TemporaryDirectory(dir=Path.cwd()) as tmp:
        app = AppTest.from_string(
            f"from pathlib import Path\nfrom ui.evaluation import evaluation_page\nevaluation_page(Path({tmp!r}))",
            default_timeout=25).run()
        app.multiselect[0].set_value(["M02", "M05"])
        app.run()
        next(w for w in app.selectbox if w.label == "M05 scoring objective").select("General-purpose dataset")
        app.run()
        next(w for w in app.radio if w.label == "Reference design").set_value("Uniform")
        app.run()
        next(w for w in app.button if w.label == "Run evaluation").click()
        app.run()
        assert not app.exception
        score = app.session_state["completed_evaluation"][1]["master_score"]
        assert score["components"]["M05"]["score"] == 75
        assert score["components"]["M02"]["score"] is not None
