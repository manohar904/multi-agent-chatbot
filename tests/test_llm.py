import logging

import pytest
from langchain_core.exceptions import (
    ModelAPIError,
    ModelAuthenticationError,
    ModelInvalidRequestError,
    ModelNotFoundError,
    ModelRateLimitError,
    ModelTimeoutError,
)
from langchain_core.messages import AIMessage, HumanMessage

from app.config import Provider, Settings
from app.errors import explain
from app.llm import LLMConfigError, LLMUnavailableError, get_llm, invoke_llm
from tests.conftest import ScriptedLLM

ALL_KEYS = {
    "google_api_key": "x", "anthropic_api_key": "x", "openai_api_key": "x", "azure_openai_api_key": "x",
    "azure_openai_endpoint": "https://x.openai.azure.com", "azure_openai_deployment": "d",
    "azure_openai_api_version": "v",
}


@pytest.mark.parametrize("provider", list(Provider))
def test_every_provider_can_be_built(provider: Provider) -> None:
    assert get_llm(Settings(llm_provider=provider, llm_model="some-model", **ALL_KEYS))


@pytest.mark.parametrize("provider", [p for p in Provider if p is not Provider.OLLAMA])
def test_missing_settings_are_named(provider: Provider) -> None:
    with pytest.raises(LLMConfigError, match="is not set"):
        get_llm(Settings(llm_provider=provider))


def test_keys_are_hidden_when_settings_are_printed() -> None:
    assert "my-secret" not in repr(Settings(google_api_key="my-secret"))


@pytest.mark.parametrize(
    ("error", "expected"),
    [
        (ModelAuthenticationError("401"), "rejected the API key"),
        (ModelInvalidRequestError("400 API_KEY_INVALID"), "rejected the API key"),
        (ModelInvalidRequestError("Your credit balance is too low"), "no credit left"),
        (ModelRateLimitError("429 'retryDelay': '37s'"), "Wait 37 seconds"),
        (ModelRateLimitError("429"), "Wait a minute"),
        (ModelRateLimitError("429 GenerateRequestsPerDayPerProject"), "today's gemini quota"),
        (ModelNotFoundError("404"), "Check LLM_MODEL"),
        (ModelTimeoutError("slow"), "longer than 60 seconds"),
        (ModelAPIError("503"), "Try again in a minute"),
        (ConnectionRefusedError("no"), "internet connection"),
        (RuntimeError("odd"), "could not process the request: odd"),
    ],
)
def test_errors_are_explained(error: Exception, expected: str) -> None:
    assert expected in explain(error, Settings())


@pytest.mark.parametrize("link", ["__cause__", "__context__"])
def test_the_error_behind_the_error_is_checked(link: str) -> None:
    error = RuntimeError("wrapper")
    setattr(error, link, TimeoutError())
    assert "longer than" in explain(error, Settings())


def test_ollama_gets_its_own_advice() -> None:
    assert "Is it running?" in explain(ConnectionRefusedError(), Settings(llm_provider="ollama"))


def test_an_empty_answer_is_an_error() -> None:
    with pytest.raises(LLMUnavailableError, match="empty answer"):
        invoke_llm(ScriptedLLM(replies=[AIMessage("")]), [HumanMessage("q")])


def test_token_usage_is_logged(caplog: pytest.LogCaptureFixture) -> None:
    usage = {"input_tokens": 3, "output_tokens": 2, "total_tokens": 5}
    with caplog.at_level(logging.INFO, logger="app"):
        invoke_llm(ScriptedLLM(replies=[AIMessage("hi", usage_metadata=usage)]), [HumanMessage("q")])
    assert "input=3 output=2 total=5" in caplog.text
