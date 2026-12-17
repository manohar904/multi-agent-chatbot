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
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from app.config import Provider, Settings
from app.errors import explain
from app.graph import build_graph
from app.llm import LLMConfigError, LLMUnavailableError, get_backup_llm, get_llm, invoke_llm
from tests.conftest import ScriptedLLM, to, tool_call

ALL_KEYS = {
    "google_api_key": "x",
    "anthropic_api_key": "x",
    "openai_api_key": "x",
    "azure_openai_api_key": "x",
    "azure_openai_endpoint": "https://x.openai.azure.com",
    "azure_openai_deployment": "d",
    "azure_openai_api_version": "v",
}


@pytest.mark.parametrize("provider", list(Provider))
def test_every_provider_can_be_built(provider: Provider) -> None:
    assert get_llm(Settings(llm_provider=provider, llm_model="some-model", **ALL_KEYS))


@pytest.mark.parametrize("provider", [p for p in Provider if p is not Provider.OLLAMA])
def test_missing_settings_are_named(provider: Provider) -> None:
    with pytest.raises(LLMConfigError, match="is not set"):
        get_llm(Settings(llm_provider=provider))


def test_gemini_has_a_backup_model_by_default() -> None:
    settings = Settings(google_api_key="x")
    assert "3.1-flash-lite" in get_backup_llm(settings).model
    assert get_llm(settings).timeout == 30  # gives up sooner, because a backup is ready
    without_backup = Settings(google_api_key="x", llm_backup_model="none")
    assert get_llm(without_backup).timeout == 60


@pytest.mark.parametrize(
    "options",
    [
        {"llm_backup_model": "none"},
        {"llm_model": "same", "llm_backup_model": "same"},
        {"llm_provider": "ollama"},
        {"llm_provider": "azure_openai", "llm_backup_model": "other"},
    ],
)
def test_the_backup_can_be_off(options: dict) -> None:
    assert get_backup_llm(Settings(**ALL_KEYS, **options)) is None


def test_the_main_error_is_reported_when_both_models_fail() -> None:
    main = ScriptedLLM(replies=[ModelRateLimitError("429")])
    backup = ScriptedLLM(replies=[ModelAPIError("503")])
    with pytest.raises(LLMUnavailableError, match="limiting your requests"):
        invoke_llm(main, [HumanMessage("q")], backup)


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


@pytest.mark.parametrize("provider", [p for p in Provider if p is not Provider.GEMINI])
def test_the_backup_can_come_from_another_provider(provider: Provider) -> None:
    settings = Settings(llm_backup_provider=provider, llm_backup_model="other", **ALL_KEYS)
    expected = get_llm(Settings(llm_provider=provider, llm_model="m", **ALL_KEYS))
    assert type(get_backup_llm(settings)) is type(expected)
    assert get_llm(settings).timeout == 30


def test_another_providers_backup_uses_its_default_model() -> None:
    assert get_backup_llm(Settings(llm_backup_provider="anthropic", **ALL_KEYS)).model == "claude-opus-5-5"
    off = Settings(llm_backup_provider="anthropic", llm_backup_model="none", **ALL_KEYS)
    assert get_backup_llm(off) is None


@pytest.mark.parametrize(("provider", "missing"), [("openai", "LLM_BACKUP_MODEL"), ("anthropic", "ANTHROPIC_API_KEY")])
def test_missing_backup_settings_are_named(provider: str, missing: str) -> None:
    with pytest.raises(LLMConfigError, match=missing):
        get_backup_llm(Settings(google_api_key="x", llm_backup_provider=provider))


def test_providers_get_each_others_tool_calls_as_text(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLM_BACKUP_PROVIDER", "anthropic")
    down = ModelAPIError("503")
    main = ScriptedLLM(routes=[to("math")], replies=[tool_call("calculate", expression="6*7"), down, down])
    backup = ScriptedLLM(replies=[tool_call("calculate", expression="42*2"), AIMessage("84")])
    result = build_graph(main, backup=backup).invoke({"messages": [HumanMessage("q")]})
    assert result["messages"][-1].text == "84"

    def kinds(messages: list) -> list[str]:
        return [type(m).__name__ for m in messages[1:]]

    # The main model made the first call, and the backup made the second.
    assert kinds(main._agent_inputs[2]) == ["HumanMessage", "AIMessage", "ToolMessage", "HumanMessage"]
    assert kinds(backup._agent_inputs[1]) == ["HumanMessage", "HumanMessage", "AIMessage", "ToolMessage"]
    assert backup._agent_inputs[1][2].text == "[Result of the tool calculate with {'expression': '6*7'}]\n42"
    assert sum(isinstance(m, ToolMessage) for m in result["messages"]) == 2  # stored unchanged
