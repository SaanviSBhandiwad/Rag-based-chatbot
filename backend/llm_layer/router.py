"""Provider-agnostic LLM access.

The agentic layer never imports `google.generativeai`, `openai`, or `anthropic`.
It calls the three functions here, and LiteLLM maps them onto whichever provider
`LLM_MODEL` names. Switching providers is a one-line `.env` change:

    gemini/gemini-2.5-flash        (default)
    openai/gpt-4.1
    anthropic/claude-sonnet-5
    ollama/llama3.1               (offline, no key)
"""

from __future__ import annotations

import json
import logging
import os
import re
from typing import Any, AsyncIterator

import litellm
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from config import settings

LOGGER = logging.getLogger(__name__)

# Providers whose native JSON mode LiteLLM can pass through. For anything else we
# fall back to instruction-only JSON plus defensive parsing.
_JSON_MODE_PROVIDERS = {"gemini", "openai"}


def _configure_litellm() -> None:
    """Export credentials the way LiteLLM expects to read them."""
    if settings.GEMINI_API_KEY:
        os.environ["GEMINI_API_KEY"] = settings.GEMINI_API_KEY
    if settings.OPENAI_API_KEY:
        os.environ["OPENAI_API_KEY"] = settings.OPENAI_API_KEY
    if settings.ANTHROPIC_API_KEY:
        os.environ["ANTHROPIC_API_KEY"] = settings.ANTHROPIC_API_KEY

    # Silently drop params a given provider doesn't understand instead of raising —
    # this is what lets one call site serve four providers.
    litellm.drop_params = True
    litellm.suppress_debug_info = True


_configure_litellm()


class LLMError(RuntimeError):
    """Raised when the model call fails after retries."""


def normalize_model(model: str) -> str:
    """Accept either 'gemini/gemini-2.5-flash' or a bare 'gemini-2.5-flash'."""
    model = model.strip()
    if "/" in model:
        return model
    return f"{settings.LLM_PROVIDER}/{model}"


def _provider_of(model: str) -> str:
    return normalize_model(model).split("/", 1)[0]


def _extra_kwargs(model: str) -> dict[str, Any]:
    kwargs: dict[str, Any] = {}
    if _provider_of(model) == "ollama":
        kwargs["api_base"] = settings.OLLAMA_API_BASE
    return kwargs


def _exception_types(*names: str) -> tuple[type[BaseException], ...]:
    """Resolve LiteLLM exception classes by name, skipping any this version lacks.

    LiteLLM's exception surface shifts between releases, and a missing attribute
    here would be an import-time crash of the whole service. Looking them up
    defensively means an unknown name costs us one retry class, not the app.
    """
    found: list[type[BaseException]] = []
    for name in names:
        exc = getattr(litellm, name, None)
        if isinstance(exc, type) and issubclass(exc, BaseException):
            found.append(exc)
        else:
            LOGGER.debug("litellm.%s not available in this version", name)
    return tuple(found) or (TimeoutError,)


# Retry transient failures (rate limits, timeouts, upstream 5xx) but never retry a
# bad request or a bad key — those will fail identically every time.
_TRANSIENT = _exception_types(
    "RateLimitError",
    "Timeout",
    "ServiceUnavailableError",
    "InternalServerError",
    "APIConnectionError",
)

# Same defensiveness for the one exception we special-case by name.
_AUTH_ERRORS = _exception_types("AuthenticationError", "PermissionDeniedError")


@retry(
    retry=retry_if_exception_type(_TRANSIENT),
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=1, min=1, max=8),
    reraise=True,
)
async def _acompletion(**kwargs: Any):
    return await litellm.acompletion(**kwargs)


async def chat_completion(
    messages: list[dict[str, str]],
    *,
    model: str | None = None,
    temperature: float | None = None,
    max_tokens: int | None = None,
    json_mode: bool = False,
) -> str:
    """Single-shot completion, returns the assistant text."""
    target = normalize_model(model or settings.LLM_MODEL)

    kwargs: dict[str, Any] = {
        "model": target,
        "messages": messages,
        "temperature": settings.LLM_TEMPERATURE if temperature is None else temperature,
        "max_tokens": max_tokens or settings.LLM_MAX_TOKENS,
        "timeout": settings.LLM_TIMEOUT_SECONDS,
        **_extra_kwargs(target),
    }

    if json_mode and _provider_of(target) in _JSON_MODE_PROVIDERS:
        kwargs["response_format"] = {"type": "json_object"}

    try:
        response = await _acompletion(**kwargs)
    except _AUTH_ERRORS as exc:
        raise LLMError(
            f"Authentication failed for {target}. Check the API key in .env."
        ) from exc
    except Exception as exc:  # noqa: BLE001 - surface every provider error uniformly
        raise LLMError(f"LLM call to {target} failed: {exc}") from exc

    usage = getattr(response, "usage", None)
    if usage is not None:
        LOGGER.debug(
            "%s tokens: prompt=%s completion=%s",
            target,
            getattr(usage, "prompt_tokens", "?"),
            getattr(usage, "completion_tokens", "?"),
        )

    content = response.choices[0].message.content
    return (content or "").strip()


async def stream_completion(
    messages: list[dict[str, str]],
    *,
    model: str | None = None,
    temperature: float | None = None,
    max_tokens: int | None = None,
) -> AsyncIterator[str]:
    """Yield answer text incrementally, for the WebSocket chat endpoint."""
    target = normalize_model(model or settings.LLM_MODEL)

    kwargs: dict[str, Any] = {
        "model": target,
        "messages": messages,
        "temperature": settings.LLM_TEMPERATURE if temperature is None else temperature,
        "max_tokens": max_tokens or settings.LLM_MAX_TOKENS,
        "timeout": settings.LLM_TIMEOUT_SECONDS,
        "stream": True,
        **_extra_kwargs(target),
    }

    try:
        stream = await litellm.acompletion(**kwargs)
        async for part in stream:
            delta = part.choices[0].delta
            piece = getattr(delta, "content", None)
            if piece:
                yield piece
    except _AUTH_ERRORS as exc:
        raise LLMError(
            f"Authentication failed for {target}. Check the API key in .env."
        ) from exc
    except Exception as exc:  # noqa: BLE001
        raise LLMError(f"Streaming call to {target} failed: {exc}") from exc


_FENCE_RE = re.compile(r"^\s*```(?:json)?\s*|\s*```\s*$", re.IGNORECASE)


def parse_json_response(raw: str, default: Any = None) -> Any:
    """Best-effort JSON extraction.

    Small/fast models sometimes wrap JSON in code fences or add a sentence of
    preamble even when told not to. Rather than fail the whole request, strip the
    usual noise and fall back to `default`.
    """
    if not raw:
        return default

    text = _FENCE_RE.sub("", raw.strip())

    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    # Fall back to the outermost {...} or [...] span.
    for opener, closer in (("{", "}"), ("[", "]")):
        start, end = text.find(opener), text.rfind(closer)
        if start != -1 and end > start:
            try:
                return json.loads(text[start : end + 1])
            except json.JSONDecodeError:
                continue

    LOGGER.warning("Could not parse JSON from model response: %.200s", raw)
    return default


async def json_completion(
    messages: list[dict[str, str]],
    *,
    model: str | None = None,
    default: Any = None,
    temperature: float = 0.0,
    max_tokens: int | None = None,
) -> Any:
    """Completion that is expected to return JSON; never raises on bad JSON."""
    raw = await chat_completion(
        messages,
        model=model,
        temperature=temperature,
        max_tokens=max_tokens,
        json_mode=True,
    )
    return parse_json_response(raw, default=default)


async def health_check() -> dict[str, Any]:
    """Cheap liveness probe against the configured chat model."""
    target = normalize_model(settings.LLM_MODEL)
    if settings.LLM_PROVIDER != "ollama" and not settings.active_api_key:
        return {"reachable": False, "model": target, "error": "no API key configured"}

    try:
        await chat_completion(
            [{"role": "user", "content": "Reply with the single word: ok"}],
            max_tokens=8,
            temperature=0.0,
        )
        return {"reachable": True, "model": target, "error": None}
    except LLMError as exc:
        return {"reachable": False, "model": target, "error": str(exc)}
