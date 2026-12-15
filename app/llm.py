"""LLM access: the only module that knows which provider is in use."""

import logging
from collections.abc import Callable, Sequence
from typing import TypeVar

from langchain_core.language_models import BaseChatModel, LanguageModelInput
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.runnables import Runnable
from pydantic import BaseModel

from app.config import Provider, Settings, get_settings
from app.errors import explain

logger = logging.getLogger(__name__)

T = TypeVar("T")
SchemaT = TypeVar("SchemaT", bound=BaseModel)

# OpenAI has no default on purpose: choose a model your account can use.
DEFAULT_MODELS: dict[Provider, str] = {
    Provider.GEMINI: "gemini-flash-lite-latest",
    Provider.OLLAMA: "llama3.2",
    Provider.ANTHROPIC: "claude-opus-5-5",
}


class LLMConfigError(Exception):
    """A required setting is missing or invalid."""


class LLMUnavailableError(Exception):
    """The provider could not answer the request."""


class StructuredOutputError(Exception):
    """The model answered, but not in the requested format."""


def get_llm(settings: Settings | None = None) -> BaseChatModel:
    """Create the chat model selected by LLM_PROVIDER and LLM_MODEL."""
    settings = settings or get_settings()
    return _BUILDERS[settings.llm_provider](settings)


def invoke_llm(
    llm: Runnable[LanguageModelInput, AIMessage], messages: Sequence[BaseMessage]
) -> AIMessage:
    """Call the model, log token usage, and turn failures into one error type."""
    try:
        reply = llm.invoke(list(messages))
    except Exception as exc:  # each provider SDK raises its own exception types
        raise _unavailable(exc) from exc
    _log_usage(reply)
    if not reply.text.strip() and not reply.tool_calls:
        raise LLMUnavailableError("The model returned an empty answer. Try rephrasing your message.")
    return reply


def invoke_structured(
    llm: BaseChatModel, schema: type[SchemaT], messages: Sequence[BaseMessage]
) -> SchemaT:
    """Like invoke_llm, but return the answer as an instance of `schema`.

    Uses each provider's native JSON-schema mode. The alternative, forcing a tool
    call, is rejected by some current models (Claude Opus 5.5, for example).
    """
    try:
        structured = llm.with_structured_output(schema, method="json_schema", include_raw=True)
        result = structured.invoke(list(messages))
    except Exception as exc:
        raise _unavailable(exc) from exc
    _log_usage(result["raw"])
    if result["parsed"] is None:
        raise StructuredOutputError(f"Could not parse {schema.__name__}: {result['parsing_error']}")
    return result["parsed"]


def _unavailable(exc: Exception) -> LLMUnavailableError:
    logger.debug("LLM call failed", exc_info=True)  # full details with LOG_LEVEL=DEBUG
    return LLMUnavailableError(explain(exc, get_settings()))


def _log_usage(reply: AIMessage) -> None:
    usage = reply.usage_metadata
    if usage:
        logger.info(
            "tokens: input=%d output=%d total=%d",
            usage["input_tokens"], usage["output_tokens"], usage["total_tokens"],
        )


def _model_name(settings: Settings) -> str:
    model = settings.llm_model or DEFAULT_MODELS.get(settings.llm_provider)
    return _require(model, "LLM_MODEL", settings)


def _require(value: T | None, name: str, settings: Settings) -> T:
    if value is None:
        raise LLMConfigError(
            f"{name} is not set, but LLM_PROVIDER={settings.llm_provider} needs it. Add it to .env."
        )
    return value


# Each builder imports its package lazily, so only the active provider is loaded.


def _build_gemini(s: Settings) -> BaseChatModel:
    from langchain_google_genai import ChatGoogleGenerativeAI

    return ChatGoogleGenerativeAI(
        model=_model_name(s),
        api_key=_require(s.google_api_key, "GOOGLE_API_KEY", s),
        timeout=s.llm_timeout_seconds,
        max_retries=s.llm_max_retries + 1,  # this package counts the first attempt too
    )


def _build_ollama(s: Settings) -> BaseChatModel:
    from langchain_ollama import ChatOllama

    return ChatOllama(
        model=_model_name(s),
        base_url=s.ollama_base_url,
        client_kwargs={"timeout": s.llm_timeout_seconds},
    )


def _build_anthropic(s: Settings) -> BaseChatModel:
    from langchain_anthropic import ChatAnthropic

    return ChatAnthropic(
        model=_model_name(s),
        api_key=_require(s.anthropic_api_key, "ANTHROPIC_API_KEY", s),
        max_tokens=16000,
        timeout=s.llm_timeout_seconds,
        max_retries=s.llm_max_retries,
    )


def _build_openai(s: Settings) -> BaseChatModel:
    from langchain_openai import ChatOpenAI

    return ChatOpenAI(
        model=_model_name(s),
        api_key=_require(s.openai_api_key, "OPENAI_API_KEY", s),
        timeout=s.llm_timeout_seconds,
        max_retries=s.llm_max_retries,
    )


def _build_azure_openai(s: Settings) -> BaseChatModel:
    from langchain_openai import AzureChatOpenAI

    return AzureChatOpenAI(
        azure_endpoint=_require(s.azure_openai_endpoint, "AZURE_OPENAI_ENDPOINT", s),
        azure_deployment=_require(s.azure_openai_deployment, "AZURE_OPENAI_DEPLOYMENT", s),
        api_version=_require(s.azure_openai_api_version, "AZURE_OPENAI_API_VERSION", s),
        api_key=_require(s.azure_openai_api_key, "AZURE_OPENAI_API_KEY", s),
        timeout=s.llm_timeout_seconds,
        max_retries=s.llm_max_retries,
    )


_BUILDERS: dict[Provider, Callable[[Settings], BaseChatModel]] = {
    Provider.GEMINI: _build_gemini,
    Provider.OLLAMA: _build_ollama,
    Provider.ANTHROPIC: _build_anthropic,
    Provider.OPENAI: _build_openai,
    Provider.AZURE_OPENAI: _build_azure_openai,
}
