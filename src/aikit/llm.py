"""LLM client with a timeout and retry with exponential backoff (OpenAI Chat Completions).

Only temporary errors are retried (rate limit, timeout, connection, 5xx).
Errors a retry cannot fix (bad key, no access, wrong model, bad request) are raised at once,
so the caller can report them. The SDK's own retries are switched off, so this is the only retry layer.
"""

import logging
import os
import time
from typing import Any, Callable, Optional

from dotenv import load_dotenv
from openai import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    AuthenticationError,
    BadRequestError,
    InternalServerError,
    NotFoundError,
    OpenAI,
    OpenAIError,
    PermissionDeniedError,
    RateLimitError,
)

from aikit.errors import format_error

logger = logging.getLogger("aikit.llm")

DEFAULT_MODEL = "gpt-4o-mini"

# Temporary failures: the same request may succeed a moment later.
RETRYABLE_ERRORS = (RateLimitError, APITimeoutError, APIConnectionError, InternalServerError)

# Caused by the key or model, not by one item: every other item would fail the same way.
RUN_LEVEL_ERRORS = (AuthenticationError, PermissionDeniedError, NotFoundError)


class LLMClient:
    """Chat-completion client with a timeout and retry with exponential backoff.

    Args:
        model: model name, e.g. "gpt-4o-mini".
        max_retries: retries after the first attempt (0 = no retries).
        timeout: seconds before one request times out.
        base_delay: wait before retry 1; doubles each retry (1s, 2s, 4s, ...).
        api_key: optional; the SDK reads OPENAI_API_KEY if omitted.
        base_url: optional; any OpenAI-compatible endpoint (e.g. a local Ollama server).
        client: inject a fake client in tests.
        sleep: inject a no-op in tests so retries don't wait.
    """

    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        max_retries: int = 3,
        timeout: float = 30.0,
        base_delay: float = 1.0,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        client: Any = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        if max_retries < 0:
            raise ValueError(f"max_retries must be 0 or more, got {max_retries}")
        self.model = model
        self.max_retries = max_retries
        self.base_delay = base_delay
        self._sleep = sleep
        self.client = client if client is not None else OpenAI(
            api_key=api_key, base_url=base_url, timeout=timeout, max_retries=0
        )

    def backoff_delay(self, retry_number: int) -> float:
        """Seconds to wait before retry 1, 2, 3, ...: base, 2x base, 4x base, ..."""
        return self.base_delay * 2 ** (retry_number - 1)

    def complete(
        self,
        prompt: Optional[str] = None,
        *,
        system: Optional[str] = None,
        messages: Optional[list[dict[str, str]]] = None,
        **params: Any,
    ) -> Any:
        """Send a prompt (or a full message list) and return the raw response, retrying temporary errors.

        Extra keyword arguments (temperature, max_tokens, response_format, seed, ...) go to the API.
        """
        messages = build_messages(prompt, system=system, messages=messages)
        attempt = 0
        while True:
            attempt += 1
            logger.debug(f"API request: model={self.model}, attempt={attempt}, params={params}")
            started = time.monotonic()
            try:
                response = self.client.chat.completions.create(
                    model=self.model, messages=messages, **params
                )
            except RETRYABLE_ERRORS as e:
                if attempt > self.max_retries:
                    logger.error(f"Giving up after {attempt} attempt(s): {type(e).__name__}.")
                    raise
                delay = self.backoff_delay(attempt)
                logger.warning(
                    f"Retry {attempt}/{self.max_retries} after {type(e).__name__}: waiting {delay:.1f}s..."
                )
                self._sleep(delay)
            else:
                elapsed = time.monotonic() - started
                usage = getattr(response, "usage", None)
                tokens = f", tokens in/out={usage.prompt_tokens}/{usage.completion_tokens}" if usage else ""
                logger.debug(f"API response OK in {elapsed:.2f}s (attempt {attempt}{tokens})")
                return response

    def text(self, prompt: Optional[str] = None, **kwargs: Any) -> str:
        """Like complete(), but return only the response text (raises ValueError if empty)."""
        return extract_text(self.complete(prompt, **kwargs))


def build_messages(
    prompt: Optional[str] = None,
    *,
    system: Optional[str] = None,
    messages: Optional[list[dict[str, str]]] = None,
) -> list[dict[str, str]]:
    """Turn a prompt (+ optional system message) into a message list, or pass a list through."""
    if messages is not None:
        if prompt is not None or system is not None:
            raise ValueError("Pass either messages, or prompt/system - not both.")
        return messages
    if prompt is None:
        raise ValueError("Pass a prompt or a list of messages.")
    built = [{"role": "system", "content": system}] if system else []
    built.append({"role": "user", "content": prompt})
    return built


def extract_text(response: Any) -> str:
    """Return response.choices[0].message.content, stripped. Raise ValueError if missing or empty."""
    try:
        content = response.choices[0].message.content
    except (AttributeError, IndexError, TypeError) as e:
        raise ValueError(
            "API response has no choices[0].message.content - print the raw response to inspect it."
        ) from e
    if not content or not content.strip():
        raise ValueError("API returned an empty response - the model may have refused or hit max_tokens.")
    return content.strip()


def client_from_env(**kwargs: Any) -> LLMClient:
    """Create an LLMClient from .env: OPENAI_API_KEY (required), OPENAI_MODEL and OPENAI_BASE_URL (optional)."""
    load_dotenv()
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        error = OSError("OPENAI_API_KEY is not set")
        logger.error(format_error(
            "client_from_env", error,
            location=f"Environment / .env file in {os.getcwd()}",
            suggestion="Add a line OPENAI_API_KEY=sk-... to the .env file (and keep .env out of git).",
        ))
        raise error
    kwargs.setdefault("model", os.getenv("OPENAI_MODEL", DEFAULT_MODEL))
    kwargs.setdefault("base_url", os.getenv("OPENAI_BASE_URL") or None)
    client = LLMClient(api_key=api_key, **kwargs)
    logger.debug(f"LLM client created (model: {client.model})")  # never log the key itself
    return client


def api_error_suggestion(error: BaseException) -> str:
    """Map an OpenAI error to a concrete next step. Subclasses are checked before their parents."""
    if isinstance(error, AuthenticationError):        # 401
        return "Check OPENAI_API_KEY in .env: it is missing, mistyped or revoked."
    if isinstance(error, PermissionDeniedError):      # 403
        return "The key has no access to this model or project. Check the key's project and permissions."
    if isinstance(error, NotFoundError):              # 404
        return "The model name may be wrong or unavailable to this key. Check OPENAI_MODEL in .env."
    if isinstance(error, RateLimitError):             # 429
        return "Rate limit or quota reached. Wait and retry, or check usage and billing for this key."
    if isinstance(error, BadRequestError):            # 400
        return "The request was rejected. Check the prompt and model parameters."
    if isinstance(error, APIStatusError):             # other 4xx / 5xx
        return "The API returned an error status. If it is 5xx, retry later."
    if isinstance(error, APITimeoutError):            # no reply in time
        return "The request timed out. Check your connection and retry; consider a longer timeout."
    if isinstance(error, APIConnectionError):         # could not connect
        return "Could not reach the API. Check your internet connection, VPN or proxy."
    if isinstance(error, OpenAIError):
        return "Unexpected OpenAI SDK error. Read the message above for details."
    return "Unexpected error. Read the message above for details."
