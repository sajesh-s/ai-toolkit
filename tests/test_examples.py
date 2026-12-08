"""End-to-end run of examples/product_generator.py with a fake API (no key, no network)."""

import json
import sys
from pathlib import Path

import openai
import pytest

from aikit.llm import LLMClient
from tests.conftest import FakeClient, status_error

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
sys.path.insert(0, str(EXAMPLES))
import product_generator  # noqa: E402


@pytest.fixture
def fake_llm(monkeypatch):
    def install(*outcomes):
        llm = LLMClient(client=FakeClient(*outcomes), sleep=lambda s: None)
        monkeypatch.setattr(product_generator, "client_from_env", lambda: llm)
        return llm
    return install


def run(tmp_path, data_file):
    out = tmp_path / "results.json"
    code = product_generator.main([str(EXAMPLES / "data" / data_file), "-o", str(out)])
    return code, out


def test_happy_path(tmp_path, fake_llm, monkeypatch):
    monkeypatch.chdir(tmp_path)
    fake_llm("A great product.")
    code, out = run(tmp_path, "products.json")
    results = json.loads(out.read_text())
    assert code == 0 and len(results) == 3
    assert results[0]["prompt"] == "product_description:v1"


def test_invalid_products_are_skipped_before_any_api_call(tmp_path, fake_llm, monkeypatch):
    monkeypatch.chdir(tmp_path)
    llm = fake_llm("ok")
    code, out = run(tmp_path, "invalid_products.json")
    assert code == 0
    assert len(json.loads(out.read_text())) == 1
    assert len(llm.client.calls) == 1          # only the one valid product reached the API


def test_bad_key_stops_the_run(tmp_path, fake_llm, monkeypatch):
    monkeypatch.chdir(tmp_path)
    fake_llm(status_error(openai.AuthenticationError, 401))
    code, out = run(tmp_path, "products.json")
    failures = json.loads((tmp_path / "results_failures.json").read_text())
    assert code == 2
    assert [f["id"] for f in failures] == ["P001", "P002", "P003"]
