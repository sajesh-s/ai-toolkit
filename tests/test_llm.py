import openai
import pytest

from aikit.llm import LLMClient, api_error_suggestion, build_messages, client_from_env, extract_text
from tests.conftest import FakeClient, make_response, status_error, timeout_error


def make_client(*outcomes, max_retries=3):
    sleeps = []
    client = LLMClient(client=FakeClient(*outcomes), max_retries=max_retries, base_delay=1.0, sleep=sleeps.append)
    return client, sleeps


def test_success_first_try_does_not_sleep():
    client, sleeps = make_client("hello")
    assert client.text("hi") == "hello"
    assert len(client.client.calls) == 1
    assert sleeps == []


def test_retries_temporary_errors_with_exponential_backoff():
    client, sleeps = make_client(status_error(openai.RateLimitError, 429), timeout_error(),
                                 status_error(openai.InternalServerError, 500), "ok")
    assert client.text("hi") == "ok"
    assert sleeps == [1.0, 2.0, 4.0]


def test_gives_up_after_max_retries():
    client, sleeps = make_client(timeout_error(), max_retries=2)
    with pytest.raises(openai.APITimeoutError):
        client.complete("hi")
    assert len(client.client.calls) == 3
    assert sleeps == [1.0, 2.0]


@pytest.mark.parametrize("cls,status", [
    (openai.AuthenticationError, 401), (openai.PermissionDeniedError, 403),
    (openai.NotFoundError, 404), (openai.BadRequestError, 400),
])
def test_permanent_errors_are_not_retried(cls, status):
    client, sleeps = make_client(status_error(cls, status))
    with pytest.raises(cls):
        client.complete("hi")
    assert len(client.client.calls) == 1
    assert sleeps == []


def test_params_and_system_message_reach_the_api():
    client, _ = make_client("ok")
    client.complete("hi", system="Be brief.", temperature=0.2, max_tokens=50)
    call = client.client.calls[0]
    assert call["messages"] == [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "hi"}]
    assert call["temperature"] == 0.2 and call["max_tokens"] == 50


def test_negative_retries_rejected():
    with pytest.raises(ValueError):
        LLMClient(client=FakeClient("x"), max_retries=-1)


def test_build_messages_rules():
    msgs = [{"role": "user", "content": "x"}]
    assert build_messages(messages=msgs) is msgs
    with pytest.raises(ValueError):
        build_messages("p", messages=msgs)
    with pytest.raises(ValueError):
        build_messages()


@pytest.mark.parametrize("response", [make_response(""), make_response("   "), make_response(None), object()])
def test_extract_text_rejects_empty_or_odd_responses(response):
    with pytest.raises(ValueError):
        extract_text(response)


def test_client_from_env_requires_key(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)  # no .env here
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(OSError):
        client_from_env()


def test_client_from_env_reads_model(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.setenv("OPENAI_MODEL", "gpt-test")
    assert client_from_env().model == "gpt-test"


def test_error_suggestions_are_specific():
    assert "OPENAI_API_KEY" in api_error_suggestion(status_error(openai.AuthenticationError, 401))
    assert "timed out" in api_error_suggestion(timeout_error())
    assert "Unexpected" in api_error_suggestion(RuntimeError("x"))
