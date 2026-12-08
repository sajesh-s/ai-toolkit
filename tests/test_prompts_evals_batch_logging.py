import logging

import openai
import pytest

from aikit.batch import process_batch
from aikit.evals import RunLog, compare_versions, consistency, format_table, run_repeated, summarize_checks
from aikit.logging_setup import setup_logging
from aikit.prompts import PromptRegistry, PromptTemplate
from tests.conftest import status_error

# --- prompts -----------------------------------------------------------------
V1 = PromptTemplate("sentiment", "v1", "Classify: {message}")
V2 = PromptTemplate("sentiment", "v2", "Label as positive/negative/neutral. {message}", params={"temperature": 1.0})


def test_render_and_missing_values():
    assert V1.render(message="hi") == "Classify: hi"
    assert V1.id == "sentiment:v1" and V1.placeholders == {"message"}
    with pytest.raises(KeyError, match="message"):
        V1.render()


def test_registry_latest_and_specific_versions():
    reg = PromptRegistry(V1, V2)
    assert reg.get("sentiment") is V2
    assert reg.get("sentiment", "v1") is V1
    assert reg.versions("sentiment") == ["v1", "v2"]
    with pytest.raises(ValueError):
        reg.add(V1)
    with pytest.raises(KeyError):
        reg.get("nope")


# --- evals -------------------------------------------------------------------
def test_run_repeated_calls_n_times_and_waits_between():
    outputs, sleeps = iter(["a", "b", "c"]), []
    assert run_repeated(lambda: next(outputs), runs=3, delay_seconds=0.5, sleep=sleeps.append) == ["a", "b", "c"]
    assert sleeps == [0.5, 0.5]
    with pytest.raises(ValueError):
        run_repeated(lambda: "x", runs=0)


def test_consistency():
    assert consistency(["a", "a ", "b", "a"]) == {"runs": 4, "unique": 2, "consistency_pct": 75}


def check(out):
    return {"is_label": out.strip() in {"positive", "negative"}, "words": len(out.split())}


def test_summarize_checks_bool_and_numeric():
    s = summarize_checks(["positive", "It is positive!"], check)
    assert s["is_label"] == {"passed": 1, "total": 2, "pct": 50}
    assert s["words"] == {"min": 1, "max": 3, "avg": 2.0}


def test_compare_versions_table():
    rows = compare_versions({"v1": ["It is positive!", "Positive."], "v2": ["positive", "positive"]}, check)
    by_check = {r["check"]: r for r in rows}
    assert by_check["is_label"]["v1"] == "0/2 (0%)" and by_check["is_label"]["v2"] == "2/2 (100%)"
    assert by_check["exact-match consistency"]["v2"] == "100%"
    assert "is_label" in format_table(rows)


def test_runlog_replaces_same_version_and_reads_back(tmp_path):
    log = RunLog(tmp_path / "runs.csv")
    log.save("sentiment", "v1", ["a", "b"], model="m", temperature=1.0)
    log.save("sentiment", "v1", ["c"], model="m", temperature=1.0)       # re-run replaces
    log.save("sentiment", "v2", ["d"], model="m")
    assert log.outputs("sentiment", "v1") == ["c"]
    assert len(log.read()) == 2


# --- batch -------------------------------------------------------------------
def test_batch_skips_item_errors_and_continues():
    def handle(x):
        if x == 2:
            raise ValueError("bad item")
        return x * 10
    result = process_batch([1, 2, 3], handle)
    assert result.results == [10, 30]
    assert result.failures == [{"id": "2", "error": "ValueError: bad item"}]
    assert not result.stopped_early and not result.ok


def test_batch_stops_on_run_level_error():
    def handle(x):
        raise status_error(openai.AuthenticationError, 401)
    result = process_batch(["a", "b", "c"], handle)
    assert result.stopped_early
    assert [f["id"] for f in result.failures] == ["a", "b", "c"]
    assert result.failures[1]["error"] == "Not attempted (run stopped)"
    assert "stopped early" in result.summary()


def test_batch_lets_unlisted_errors_propagate():
    def handle(x):
        raise KeyboardInterrupt
    with pytest.raises(KeyboardInterrupt):
        process_batch([1], handle, skip_on=(ValueError,))


# --- logging -----------------------------------------------------------------
def test_setup_logging_writes_debug_to_file_and_is_idempotent(tmp_path):
    log_file = str(tmp_path / "run.log")
    setup_logging(("aikit",), log_file=log_file, console_level="WARNING")
    setup_logging(("aikit",), log_file=log_file, console_level="WARNING")  # no duplicate handlers
    logging.getLogger("aikit.test").debug("hidden detail")
    assert len(logging.getLogger("aikit").handlers) == 2
    for h in logging.getLogger("aikit").handlers:
        h.flush()
    assert "hidden detail" in open(log_file, encoding="utf-8").read()
