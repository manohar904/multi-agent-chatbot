"""Shared fixtures. The tests need no API key, no .env file and no network."""

from collections.abc import Iterator

import pytest
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, AIMessageChunk, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult
from langchain_core.runnables import RunnableLambda
from pydantic import PrivateAttr

from app.agents.router import RouteDecision
from app.config import Settings, get_settings


@pytest.fixture(autouse=True)
def isolated_settings(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Ignore the developer's own .env file and environment variables."""
    monkeypatch.setitem(Settings.model_config, "env_file", None)
    for name in Settings.model_fields:
        monkeypatch.delenv(name.upper(), raising=False)
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


class ScriptedLLM(BaseChatModel):
    """A fake model that plays back prepared routes and replies, and records its input.

    An Exception in either list is raised instead of returned.
    """

    routes: list = []
    replies: list = []
    _router_inputs: list = PrivateAttr(default_factory=list)
    _agent_inputs: list = PrivateAttr(default_factory=list)

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def bind_tools(self, tools, **kwargs):
        return self

    def with_structured_output(self, schema, **kwargs):
        def answer(messages: list[BaseMessage]) -> dict:
            self._router_inputs.append(messages)
            parsed = _next(self.routes)
            return {"raw": AIMessage(""), "parsed": parsed, "parsing_error": None if parsed else "bad JSON"}

        return RunnableLambda(answer)

    def _generate(self, messages, stop=None, run_manager=None, **kwargs) -> ChatResult:
        self._agent_inputs.append(messages)
        return ChatResult(generations=[ChatGeneration(message=_next(self.replies))])

    def _stream(self, messages, stop=None, run_manager=None, **kwargs):
        self._agent_inputs.append(messages)
        reply = _next(self.replies)
        if reply.tool_calls:
            yield ChatGenerationChunk(message=AIMessageChunk("", tool_calls=reply.tool_calls))
            return
        for word in reply.text.split(" "):
            chunk = ChatGenerationChunk(message=AIMessageChunk(word + " "))
            if run_manager:
                run_manager.on_llm_new_token(chunk.text, chunk=chunk)
            yield chunk


def _next(script: list):
    item = script.pop(0)
    if isinstance(item, Exception):
        raise item
    return item


def to(agent: str, reply: str = "") -> RouteDecision:
    """Build a router decision."""
    return RouteDecision(reason="test", agent=agent, reply=reply)


def tool_call(name: str, **args) -> AIMessage:
    """Build a model reply that asks for a tool."""
    return AIMessage("", tool_calls=[{"name": name, "args": args, "id": f"{name}-{args}"}])
