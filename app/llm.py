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
from app.history import tool_rounds_as_text
from app.race import first_answer
from app.usage import record

logger = logging.getLogger(__name__)

T = TypeVar("T")
SchemaT = TypeVar("SchemaT", bound=BaseModel)

# OpenAI has no default on purpose: choose a model your account can use.
DEFAULT_MODELS: dict[Provider, str] = {
    Provider.GEMINI: "gemini-flash-lite-latest",
    Provider.OLLAMA: "llama3.2",
    Provider.ANTHROPIC: "claude-opus-5-5",
}


DEFAULT_BACKUP_MODELS: dict[Provider, str] = {Provider.GEMINI: "gemini-3.1-flash-lite"}
MAX_WAIT_WITH_BACKUP = 30  # seconds
FROM_BACKUP = "from_backup"  # marks replies written by the backup model


class LLMConfigError(Exception):
    """A required setting is missing or invalid."""


class LLMUnavailableError(Exception):
    """The provider could not answer the request."""


class StructuredOutputError(Exception):
    """The model answered, but not in the requested format."""


def get_llm(settings: Settings | None = None) -> BaseChatModel:
    """Create the chat model selected by LLM_PROVIDER and LLM_MODEL."""
    settings = settings or get_settings()
    if _backup_settings(settings):
        # Switching to the backup is quicker than retrying, or waiting for a model that hangs.
        timeout = min(settings.llm_timeout_seconds, MAX_WAIT_WITH_BACKUP)
        settings = settings.model_copy(update={"llm_max_retries": 0, "llm_timeout_seconds": timeout})
    return _BUILDERS[settings.llm_provider](settings)


def get_backup_llm(settings: Settings | None = None) -> BaseChatModel | None:
    """Create the backup model, or return None if there isn't one."""
    settings = settings or get_settings()
    backup = _backup_settings(settings)
    return _BUILDERS[backup.llm_provider](backup) if backup else None


def _backup_settings(settings: Settings) -> Settings | None:
    """Return the settings that build the backup model, or None if there isn't one."""
    if settings.llm_backup_model == "none":
        return None
    if settings.mixes_providers:
        provider = settings.llm_backup_provider
        model = settings.llm_backup_model or DEFAULT_MODELS.get(provider)
        if model is None and provider is Provider.OPENAI:
            raise LLMConfigError("LLM_BACKUP_MODEL is not set, but a backup from openai needs it.")
    else:
        provider, model = settings.llm_provider, _same_provider_backup(settings)
        if model is None:
            return None
    return settings.model_copy(update={"llm_provider": provider, "llm_model": model})


def _same_provider_backup(settings: Settings) -> str | None:
    if settings.llm_provider is Provider.AZURE_OPENAI:  # its model is fixed by the deployment
        return None
    model = settings.llm_backup_model or DEFAULT_BACKUP_MODELS.get(settings.llm_provider)
    main = settings.llm_model or DEFAULT_MODELS.get(settings.llm_provider)
    return None if model == main else model


def invoke_llm(
    llm: Runnable[LanguageModelInput, AIMessage],
    messages: Sequence[BaseMessage],
    backup: Runnable[LanguageModelInput, AIMessage] | None = None,
) -> AIMessage:
    """Call the model, log token usage, and turn failures into one error type.

    If the call fails, `backup` is tried. The two don't race as they do for the router,
    because both answers would be streamed to the user at the same time.
    """
    mixed = get_settings().mixes_providers
    try:
        # Providers reject each other's tool calls, so those are passed on as text.
        reply = llm.invoke(tool_rounds_as_text(messages, _is_from_backup) if mixed else list(messages))
    except Exception as exc:  # each provider SDK raises its own exception types
        if backup is None:
            raise _unavailable(exc) from exc
        logger.warning("%s Using the backup model.", explain(exc, get_settings()))
        try:
            reply = backup.invoke(
                tool_rounds_as_text(messages, lambda m: not _is_from_backup(m)) if mixed else list(messages)
            )
        except Exception as backup_exc:  # noqa: BLE001 - as above
            logger.warning("The backup model failed too: %s", type(backup_exc).__name__)
            raise _unavailable(exc) from exc
        metadata = {**reply.response_metadata, FROM_BACKUP: True}
        reply = reply.model_copy(update={"response_metadata": metadata})
    _log_usage(reply)
    if not reply.text.strip() and not reply.tool_calls:
        raise LLMUnavailableError("The model returned an empty answer. Try rephrasing your message.")
    return reply


def invoke_structured(
    llm: BaseChatModel,
    schema: type[SchemaT],
    messages: Sequence[BaseMessage],
    backup: BaseChatModel | None = None,
) -> SchemaT:
    """Like invoke_llm, but return the answer as an instance of `schema`.

    `backup` also starts if the main model is slow, and the first answer is used.

    Uses each provider's native JSON-schema mode. The alternative, forcing a tool
    call, is rejected by some current models (Claude Opus 5.5, for example).
    """

    def ask(model: BaseChatModel) -> dict:
        structured = model.with_structured_output(schema, method="json_schema", include_raw=True)
        return structured.invoke(list(messages))

    def ask_backup() -> dict:
        logger.info("the main model is slow or failed; asking the backup model too")
        return ask(backup)

    try:
        if backup is None:
            result = ask(llm)
        else:
            wait = get_settings().llm_backup_after_seconds
            result = first_answer(lambda: ask(llm), ask_backup, wait)
    except Exception as exc:
        raise _unavailable(exc) from exc
    _log_usage(result["raw"])
    if result["parsed"] is None:
        raise StructuredOutputError(f"Could not parse {schema.__name__}: {result['parsing_error']}")
    return result["parsed"]


def _is_from_backup(message: AIMessage) -> bool:
    return message.response_metadata.get(FROM_BACKUP, False)


def _unavailable(exc: Exception) -> LLMUnavailableError:
    logger.debug("LLM call failed", exc_info=exc)  # full details with LOG_LEVEL=DEBUG
    return LLMUnavailableError(explain(exc, get_settings()))


def _log_usage(reply: AIMessage) -> None:
    usage = reply.usage_metadata
    record(usage)
    if usage:
        logger.info(
            "tokens: input=%d output=%d total=%d",
            usage["input_tokens"],
            usage["output_tokens"],
            usage["total_tokens"],
        )


def _model_name(settings: Settings) -> str:
    model = settings.llm_model or DEFAULT_MODELS.get(settings.llm_provider)
    return _require(model, "LLM_MODEL", settings)


def _require(value: T | None, name: str, settings: Settings) -> T:
    if value is None:
        raise LLMConfigError(f"{name} is not set, but the {settings.llm_provider} provider needs it. Add it to .env.")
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
