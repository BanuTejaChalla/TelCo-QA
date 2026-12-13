"""Tiny engine + Streamlit checks. No downloads or neural execution."""
from copy import deepcopy
import json
from io import BytesIO
from itertools import combinations
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd
import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from src import m02_evidence, m02_v2 as v2
from src.engine import Options, evaluate


@pytest.fixture
def sample(tmp_path, monkeypatch):
    path = tmp_path / "sample.csv"
    path.write_text("custom,alt\nzaara zara,zara\nzaraa zaara,zara\nzara,zara\n", encoding="utf8")

    def cached(words, budget, python):
        forms = {w: dict(hypothesis="జారా", alternatives=[["జారా", -1], ["జర", -2]])
                 for w in words}
        return forms, dict.fromkeys(words, "te"), {"జారా"}, 0

    monkeypatch.setattr(v2, "evidence", cached)
    monkeypatch.setattr(v2, "frequency", lambda _: 0)
    return path


def run(path, review=None, text="custom", sheet=0):
    output = path.parent / "runs"
    r = evaluate(path, output=output, sheet=sheet, metrics=["M02"], scoring={},
                 options=Options(text=text, m02_version="v2", review=review))
    return r, output / r["run_id"]


def read(folder, name="family_review"):
    return json.loads((folder / "M02" / (name+".json")).read_bytes())


def test_engine_confirmation_and_mqs(sample):
    r, folder = run(sample)
    assert r["status"] == "pending_review"
    review = read(folder)
    packet = read(folder, "families")
    family, = packet["families"]
    assert family["occurrences"] == 5
    assert family["canonical"] == "జారా"
    assert packet["members"]["zaara"]["examples"][0]["record_id"] == 1
    assert v2.summarize(packet, review)["agreement"] is None
    item = review["decisions"][family["id"]]
    item.update(action="confirm", members=["zara", "zaara"])
    progress = sample.parent / "progress.json"
    progress.write_text(json.dumps(review))
    rerun, _ = run(sample, progress)
    result = rerun["results"]["M02"]
    assert result["status"] == "evaluated"
    assert result["coverage"]["occurrence_coverage"] == .8
    assert result["measurements"]["conditional_agreement"]["value"] == pytest.approx(100/3)
    assert "consistency" not in result["measurements"]
    assert rerun["master_score"]["components"]["M02"]["score"] is None
    assert "unresolved" in rerun["master_score"]["components"]["M02"]["reason"]
    assert read(folder) != review


@pytest.mark.parametrize("change", ["sheet", "text", "bytes"])
def test_binding(sample, change):
    path = sample.with_suffix(".xlsx")
    with pd.ExcelWriter(path) as writer:
        for sheet in ["one", "two"]:
            pd.read_csv(sample).to_excel(writer, sheet_name=sheet, index=False)
    r, folder = run(path)
    assert r["status"] == "pending_review"
    if change == "bytes":
        path = sample
    r, _ = run(path, folder / "M02/family_review.json",
               text="alt" if change == "text" else "custom", sheet=1 if change == "sheet" else 0)
    assert r["status"] == "failed"
    assert "fingerprint" in r["results"]["M02"]["warnings"][0]


def test_invalid_import_and_no_singleton_credit(sample):
    _, folder = run(sample)
    packet, original = read(folder, "families"), read(folder)
    for members in [["zara"], ["zara", "zara"], ["zara", "wrong"]]:
        review = deepcopy(original)
        next(iter(review["decisions"].values())).update(action="confirm", members=members)
        with pytest.raises(ValueError):
            v2.summarize(packet, review)
    original["decisions"].clear()
    with pytest.raises(ValueError):
        v2.summarize(packet, original)


def test_no_cache(sample, monkeypatch):
    monkeypatch.setattr(v2, "evidence", lambda *args: ({}, {}, set(), 0))
    r, folder = run(sample)
    result = r["results"]["M02"]
    assert result["coverage"]["predicted_types"] == 0
    assert result["coverage"]["unresolved_relationships"] == 3
    assert read(folder, "families")["families"] == []
    assert result["measurements"]["conditional_agreement"]["value"] is None


def test_bounded_cache_reuse(tmp_path, monkeypatch):
    for name in ["CACHE", "PILOT", "VALIDATION"]:
        monkeypatch.setattr(m02_evidence, name, tmp_path / name)
    calls = []

    def fake(words, python):
        calls.append(words)
        return ({w: {"alternatives": []} for w in words},
                {"native": [], "baseline": dict.fromkeys(words, "uncertain")})

    monkeypatch.setattr(m02_evidence, "infer", fake)
    words = ["abc", "def", "ghi"]
    assert m02_evidence.evidence(words)[3] == 0
    assert m02_evidence.evidence(words, 32)[3] == 2
    assert len(m02_evidence.evidence(words)[0]) == 2
    assert calls == [words[:2]]
    with pytest.raises(ValueError):
        m02_evidence.evidence(words, 33)


def test_dashboard_resume_remove_and_reject(sample):
    r, folder = run(sample)
    original = (folder / "manifest.json").read_bytes()
    code = """from ui.details import details_page
from pathlib import Path
import streamlit as st
details_page(st.session_state['run'], 'M02', Path(st.session_state['folder']))"""

    def open_page():
        app = AppTest.from_string(code, default_timeout=20)
        app.session_state["run"] = r
        app.session_state["folder"] = str(folder)
        return app.run()

    app = open_page()

    def click(label):
        next(b for b in app.button if b.label == label).click()
        app.run()
        assert not app.exception

    click("Defer family")
    app = open_page()
    assert any("1 deferred" in c.value for c in app.caption)
    assert app.metric[0].value == "N/A"
    app.multiselect[0].set_value(["zaara"])
    click("Confirm family")
    assert app.error
    app.multiselect[0].set_value(["zaara", "zara"])
    click("Confirm family")
    app = open_page()
    assert app.metric[0].value == "33.33%"
    from ui.report_loader import live_review
    live = live_review(r, folder)
    assert live["results"]["M02"]["measurements"]["conditional_agreement"]["value"] == pytest.approx(100/3)
    assert live["status"] == "complete" and r["status"] == "pending_review"
    assert app.metric[1].value == "80.0%"
    click("Reject family")
    assert open_page().metric[0].value == "N/A"
    assert original == (folder / "manifest.json").read_bytes()


def test_cached_workload(tmp_path, monkeypatch):
    """Previously public Dakshina development forms, repeated artificial counts."""
    if not (m02_evidence.VALIDATION / "6e-lid.json").exists():
        pytest.skip("Needs local 6D/6E caches")
    monkeypatch.setattr(m02_evidence, "infer", lambda *a: pytest.fail("Unexpected inference"))
    groups = ["aerpadaka erpadaka yerpadaka", "chaeyu cheeyu cheyu",
              "gramddhaalayam grandhaalayam granthaalayam granthalayam",
              "kaavatamtho kaavatamto kaavatamtoo", "kavitalalo kavitalaloe kavithalaloo",
              "teelchaali telchali thelchali", "tejaswini thaejaswini thejasvini"]
    path = tmp_path / "sample.csv"
    path.write_text("custom\n" + "\n".join(groups * 3) + "\n")
    base = evaluate(path, output=tmp_path, metrics=["M02"], options=Options(text="custom", m02_version="v1"))
    assert base["results"]["M02"]["version"] == "7c40028"
    candidates = pd.read_csv(tmp_path / base["run_id"] / "M02/review.csv")
    pairs = {tuple(sorted(p)) for p in candidates[["token_a", "token_b"]].values}
    r, folder = run(path)
    packet = read(folder, "families")
    assert pairs == {p for f in packet["families"] for p in combinations(f["members"], 2)}
    assert len(pairs) == 24 and len(packet["families"]) == 7
    assert r["results"]["M02"]["coverage"]["inferred_types"] == 0
    review = read(folder)
    for item in review["decisions"].values():
        item["action"] = "defer"
    summary = v2.summarize(packet, review)
    assert summary["family_actions"] == 7 and summary["agreement"] is None
    for item in review["decisions"].values():
        item["action"] = "confirm"
    assert v2.summarize(packet, review)["reviewed"] == 7


def test_tentative_not_added_by_confirmation(sample, monkeypatch):
    monkeypatch.setattr(v2, "identify", lambda w, *args: "uncertain" if w == "zaraa" else "te")
    monkeypatch.setattr("experiments.m02_v2_family_scoring.zipf_frequency", lambda *_: 0)
    _, folder = run(sample)
    packet, review = read(folder, "families"), read(folder)
    assert sum(r["state"] == "tentative" for r in packet["relationships"]) == 2
    item, = review["decisions"].values()
    item["action"] = "confirm"
    counts = v2.summarize(packet, review)
    assert counts["unresolved_relationships"] == 2
    assert counts["eligible_occurrences"] == 4
    item["members"].append("zaraa")
    with pytest.raises(ValueError):
        v2.summarize(packet, review)


def test_upload_and_choose_v2(sample, monkeypatch):
    upload = BytesIO(sample.read_bytes().replace(b"custom", b"text"))
    upload.name = "tiny.csv"
    monkeypatch.setattr(st, "file_uploader", lambda *a, **kw: None if kw.get("key") else upload)
    with TemporaryDirectory(dir=Path.cwd()) as root:
        app = AppTest.from_string(
            f"from pathlib import Path\nfrom ui.evaluation import evaluation_page\nevaluation_page(Path({root!r}))",
            default_timeout=20).run()
        app.multiselect[0].set_value(["M02"])
        app.run()
        method = next(w for w in app.radio if w.label == "M02 method")
        assert method.value == "auto"
        method.set_value("v2")
        app.run()
        next(b for b in app.button if b.label == "Run evaluation").click()
        app.run()
        assert not app.exception
        result = app.session_state["completed_evaluation"][1]["results"]["M02"]
        assert result["version"] == "V2-6G" and result["status"] == "pending_review"
