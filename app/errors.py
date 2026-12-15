"""Explains provider failures in plain words.

Temporary failures (rate limits, timeouts, server errors) are already retried with backoff
by the provider libraries, up to LLM_MAX_RETRIES times. What arrives here has failed for good.
"""

import re
from collections.abc import Iterator

from langchain_core.exceptions import (
    ContextOverflowError,
    ModelAPIError,
    ModelAuthenticationError,
    ModelConnectionError,
    ModelNotFoundError,
    ModelPermissionDeniedError,
    ModelRateLimitError,
    ModelTimeoutError,
)

from app.config import Provider, Settings

_RETRY_DELAY = re.compile(r"retryDelay\W+(\d+)")
_BAD_KEY = ("API_KEY_INVALID", "API key not valid")
_NO_CREDIT = ("credit balance is too low", "insufficient_quota")


def explain(exc: Exception, settings: Settings) -> str:
    """Return one or two sentences saying what went wrong and what to do about it."""
    provider = settings.llm_provider
    errors = list(_causes(exc))
    details = " ".join(str(error) for error in errors)

    def is_a(*types: type[BaseException]) -> bool:
        return any(isinstance(error, types) for error in errors)

    # Some providers report these two as generic errors, so the text is checked first.
    if any(text in details for text in _NO_CREDIT):
        return f"Your {provider} account has no credit left. Add credit, or change LLM_PROVIDER in .env."
    if any(text in details for text in _BAD_KEY) or is_a(ModelAuthenticationError):
        return f"{provider} rejected the API key. Check it in .env, then restart."
    if is_a(ModelPermissionDeniedError):
        return f"Your {provider} API key is not allowed to use this model."
    if is_a(ModelRateLimitError):
        return _explain_rate_limit(provider, details)
    if is_a(ModelNotFoundError) or getattr(exc, "status_code", None) == 404:
        return _explain_missing_model(settings)
    if is_a(ContextOverflowError):
        return "This conversation is too long for the model. Start a new conversation."
    if is_a(ModelTimeoutError, TimeoutError):
        return f"{provider} took longer than {settings.llm_timeout_seconds:g} seconds. Try again."
    if is_a(ModelConnectionError, ConnectionError, OSError):
        return _explain_no_connection(provider, settings)
    if is_a(ModelAPIError):
        return f"{provider} is overloaded or having problems. Try again in a minute."
    return f"{provider} could not process the request: {_shorten(str(exc) or type(exc).__name__)}"


def _causes(exc: BaseException | None) -> Iterator[BaseException]:
    """Yield the error and the errors behind it."""
    while exc is not None:
        yield exc
        exc = exc.__cause__ or exc.__context__  # httpx links its timeouts through __context__


def _explain_rate_limit(provider: Provider, details: str) -> str:
    if "PerDay" in details:
        return f"You have used today's {provider} quota. Try tomorrow, or change LLM_MODEL in .env."
    delay = _RETRY_DELAY.search(details)
    wait = f"{delay[1]} seconds" if delay else "a minute"
    return f"{provider} is limiting your requests. Wait {wait}, then try again."


def _explain_missing_model(settings: Settings) -> str:
    if settings.llm_provider is Provider.OLLAMA:
        return "Ollama doesn't have this model yet. Run 'ollama pull <model>' first."
    return f"{settings.llm_provider} doesn't offer this model to your account. Check LLM_MODEL in .env."


def _explain_no_connection(provider: Provider, settings: Settings) -> str:
    if provider is Provider.OLLAMA:
        return f"Can't reach Ollama at {settings.ollama_base_url}. Is it running?"
    return f"Can't reach {provider}. Check your internet connection."


def _shorten(text: str, limit: int = 200) -> str:
    text = " ".join(text.split())
    return text if len(text) <= limit else text[:limit] + "..."
