"""Shared test fakes: an OpenAI-like client that never touches the network, and real SDK error objects."""

import logging
from types import SimpleNamespace

import openai
import pytest

try:  # newer openai SDKs use httpx2, older ones httpx
    import httpx2 as httpx
except ImportError:  # pragma: no cover
    import httpx

REQUEST = httpx.Request("POST", "https://api.openai.com/v1/chat/completions")


def make_response(text):
    """A minimal chat-completion-shaped object."""
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=text))],
        usage=SimpleNamespace(prompt_tokens=10, completion_tokens=5),
    )


def status_error(cls, status):
    """A real openai status error (RateLimitError, AuthenticationError, ...)."""
    return cls(f"HTTP {status}", response=httpx.Response(status, request=REQUEST), body=None)


def timeout_error():
    return openai.APITimeoutError(request=REQUEST)


class FakeClient:
    """Mimics client.chat.completions.create(). Each outcome is a reply text or an exception to raise."""

    def __init__(self, *outcomes):
        self.outcomes = list(outcomes)
        self.calls = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.calls.append(kwargs)
        outcome = self.outcomes.pop(0) if len(self.outcomes) > 1 else self.outcomes[0]
        if isinstance(outcome, BaseException):
            raise outcome
        return make_response(outcome)


@pytest.fixture(autouse=True)
def _capture_logs(caplog):
    caplog.set_level(logging.DEBUG, logger="aikit")
    yield
    named = logging.getLogger("aikit")
    for handler in list(named.handlers):
        named.removeHandler(handler)
        handler.close()
    named.propagate = True
