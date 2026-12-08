import json

import pytest
from pydantic import BaseModel, Field

from aikit.errors import format_error
from aikit.io import load_json_file, parse_json_output, save_json, strip_code_fences
from aikit.validation import describe_errors, fail, ok, validate


# --- errors -----------------------------------------------------------------
def test_format_error_has_what_where_how():
    msg = format_error("load", FileNotFoundError("nope"), location="file x", suggestion="check path")
    assert "ERROR in load(): FileNotFoundError" in msg
    assert "Location: file x" in msg and "Suggestion: check path" in msg


# --- io ---------------------------------------------------------------------
def test_save_and_load_roundtrip(tmp_path):
    path = tmp_path / "sub" / "data.json"
    save_json({"a": [1, "é"]}, path)
    assert load_json_file(path) == {"a": [1, "é"]}


def test_load_missing_file_logs_location(tmp_path, caplog):
    with pytest.raises(FileNotFoundError):
        load_json_file(tmp_path / "missing.json")
    assert "Location: File" in caplog.text


def test_load_malformed_file_logs_line(tmp_path, caplog):
    bad = tmp_path / "bad.json"
    bad.write_text('{"a": 1}\n{"b": ', encoding="utf-8")
    with pytest.raises(json.JSONDecodeError):
        load_json_file(bad)
    assert "line 2, column" in caplog.text


@pytest.mark.parametrize("text", ['{"a": 1}', '```json\n{"a": 1}\n```', '```\n{"a": 1}\n```'])
def test_parse_json_output_handles_code_fences(text):
    assert parse_json_output(text) == {"a": 1}


def test_parse_json_output_raises_value_error():
    with pytest.raises(ValueError, match="not valid JSON"):
        parse_json_output("Sure! Here is the JSON: {")


def test_strip_code_fences_leaves_plain_text():
    assert strip_code_fences("  hello ") == "hello"


# --- validation ---------------------------------------------------------------
class Item(BaseModel):
    name: str
    price: float = Field(gt=0)


def test_validate_success():
    item, errors = validate(Item, {"name": "x", "price": 2})
    assert item.price == 2 and errors == []


def test_validate_failure_lists_every_field():
    item, errors = validate(Item, {"price": -1})
    assert item is None
    assert {e["field"] for e in errors} == {"name", "price"}
    assert "price" in describe_errors(errors)


def test_envelopes_share_keys():
    success, error = ok({"x": 1}), fail("boom", stage="api")
    assert {"status", "data", "errors", "warnings"} <= success.keys() & error.keys()
    assert success["errors"] == [] and error["data"] is None
    assert error["errors"][0]["message"] == "boom" and error["stage"] == "api"
