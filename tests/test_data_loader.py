"""Synthetic ingestion and preflight checks. No model or benchmark inputs."""
import json

import pandas as pd
import pytest

from main import main
from src.data_loader import DatasetValidationError, load_dataset, profile_dataset, read_source
from src.engine import Options, evaluate


@pytest.mark.parametrize("suffix", [".csv", ".xlsx"])
def test_manual_mapping_and_profile(tmp_path, suffix):
    path = tmp_path / ("input" + suffix)
    frame = pd.DataFrame({
        "సందేశం": ["  తెలుగు hi  ", None, "  తెలుగు hi  ", "తెలుగు hi", " \t ", "NA"],
        "other field": ["one", "two", "three", "four", "five", "six"],
        "LABEL": ["yes", None, "no", "no", "yes", "yes"],
    })
    if suffix == ".csv":
        frame.to_csv(path, index=False, encoding="utf-8-sig")
    else:
        frame.to_excel(path, index=False, engine="openpyxl")
    source = read_source(path, text_column="సందేశం")
    profile = source.profile
    assert profile["columns"] == frame.columns.tolist()
    assert profile["column_count"] == 3
    assert profile["total_records"] == 6
    assert profile["empty_text_count"] == 2
    assert profile["valid_text_count"] == 4
    assert profile["unique_nonblank_text_count"] == 3
    assert profile["duplicate_text_count"] == 1
    assert profile["duplicate_rate"] == 0.25
    assert profile["suggestions"]["annotations"] == ["LABEL"]
    assert source.frame.iloc[0, 0] == "  తెలుగు hi  "
    assert source.frame.iloc[4, 0] == " \t "
    assert source.frame.iloc[5, 0] == "NA"
    assert source.frame.iloc[1].isna().tolist() == [True, False, True]
    assert source.frame["other field"].tolist() == frame["other field"].tolist()
    pd.testing.assert_frame_equal(load_dataset(path, text_column="సందేశం"), source.frame)


def test_direct_profile_is_nonmutating():
    frame = pd.DataFrame({"Message": [pd.NA, "Hi", "hi", "Hi", "Hi", " Hi"]})
    original = frame.copy(deep=True)
    profile = profile_dataset(frame)
    assert profile["text_column"] == "Message"
    assert profile["duplicate_text_count"] == 2
    assert profile["duplicate_rate"] == pytest.approx(2 / 5)
    pd.testing.assert_frame_equal(frame, original)
    json.dumps(profile, allow_nan=False)


def test_arbitrary_header_suggestion_does_not_select_known_metadata():
    frame = pd.DataFrame({"topic": ["current affairs"], "సందేశం": ["కొత్త update"]})
    profile = profile_dataset(frame)
    assert profile["suggestions"]["text"] == ["సందేశం"]
    assert profile["text_column"] == "సందేశం"


def test_one_column_without_optional_fields(tmp_path):
    path = tmp_path / "single.csv"
    path.write_text("User Text\nhello\n\nhello\n", encoding="utf8")
    source = read_source(path)
    assert source.keys().tolist() == [1, 2, 3]
    assert source.profile["suggestions"] == {
        "text": ["User Text"], "annotations": [], "domain": [], "source_id": [], "script": []
    }
    run = evaluate(path, metrics=["M04"], output=tmp_path)
    assert run["config"]["text"] == "User Text"
    assert run["dataset"]["profile"] == source.profile
    assert run["results"]["M04"]["status"] == "not_applicable"


def test_ambiguous_suggestions_and_override(tmp_path):
    path = tmp_path / "many.csv"
    path.write_text("Sentence,body,Record ID,Domain,Script\nhello,,001,news,Latin\n")
    with pytest.raises(DatasetValidationError, match="Select a text") as error:
        read_source(path)
    assert error.value.suggestions["text"] == ["Sentence", "body"]
    assert error.value.suggestions["source_id"] == ["Record ID"]
    assert error.value.suggestions["domain"] == ["Domain"]
    assert error.value.suggestions["script"] == ["Script"]
    assert read_source(path, text_column="Sentence").profile["valid_text_count"] == 1
    with pytest.raises(DatasetValidationError, match="no nonblank"):
        read_source(path, text_column="body")


@pytest.mark.parametrize("content,selected,message", [
    ("", None, "empty"),
    ("text\n", None, "no records"),
    ("  ,other\na,b\n", None, "nonblank and unique"),
    ("topic\nnews\n", None, "Select a text"),
    ("message\nhello\n", "missing", "was not found"),
    ("text,message\n ,hello\n,hi\n", None, "no nonblank text"),
    ("text,alt\nhello,\nworld,  \n", "alt", "no nonblank text"),
    ('text\n"unclosed\n', None, "quoting"),
])
def test_validation_precedes_run_creation(tmp_path, content, selected, message):
    path = tmp_path / "bad.csv"
    path.write_text(content)
    with pytest.raises(DatasetValidationError, match=message):
        evaluate(path, metrics=["M04"], options=Options(text=selected), output=tmp_path / "runs")
    assert not (tmp_path / "runs").exists()


def test_workbook_validation(tmp_path):
    path = tmp_path / "input.xlsx"
    with pd.ExcelWriter(path, engine="openpyxl") as writer:
        pd.DataFrame(columns=["text"]).to_excel(writer, sheet_name="Empty", index=False)
        pd.DataFrame({"Body": [None, "  "], "id": [1, 2]}).to_excel(
            writer, sheet_name="Blank", index=False)
    with pytest.raises(DatasetValidationError, match="no records"):
        read_source(path)
    with pytest.raises(DatasetValidationError, match="no nonblank"):
        read_source(path, sheet="Blank")
    with pytest.raises(DatasetValidationError, match="Available sheets"):
        read_source(path, sheet="Absent")


def test_cli_profile_only(tmp_path, capsys):
    path = tmp_path / "example.csv"
    path.write_text("text,custom\nhello,one\nhello,two\n")
    args = ["--input", str(path), "--profile-only", "--output", str(tmp_path / "runs")]
    assert main(args) == 0
    assert json.loads(capsys.readouterr().out)["duplicate_rate"] == 0.5
    assert main(args + ["--text", "custom"]) == 0
    assert json.loads(capsys.readouterr().out)["duplicate_rate"] == 0
    assert not (tmp_path / "runs").exists()
