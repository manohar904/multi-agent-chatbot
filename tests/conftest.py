"""Shared fixtures. The tests need no API key, no .env file and no network."""

import zlib
from collections.abc import Iterator

import numpy as np
import pytest
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, AIMessageChunk, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult
from langchain_core.runnables import RunnableLambda
from pydantic import Field, PrivateAttr

from app.agents.router import RouteDecision
from app.config import Settings, get_settings
from app.documents import store
from app.user_facts import get_fact_store


@pytest.fixture(autouse=True)
def isolated_settings(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Ignore the developer's own .env file and environment variables."""
    monkeypatch.setitem(Settings.model_config, "env_file", None)
    for name in Settings.model_fields:
        monkeypatch.delenv(name.upper(), raising=False)
    monkeypatch.setattr(store, "LocalEmbedder", lambda cache_dir, model_name: WordEmbedder())
    get_settings.cache_clear()
    store.get_document_store.cache_clear()
    get_fact_store.cache_clear()
    yield
    get_settings.cache_clear()
    store.get_document_store.cache_clear()
    get_fact_store.cache_clear()


class WordEmbedder:
    """A fake embedding model: texts that share words get similar vectors."""

    model_name = "test-words"

    def embed_passages(self, texts) -> np.ndarray:
        return np.array([self.embed_query(text) for text in texts], dtype=np.float32)

    def embed_query(self, text: str) -> np.ndarray:
        vector = np.zeros(64, dtype=np.float32)
        for word in text.lower().split():
            vector[zlib.crc32(word.encode()) % 64] += 1
        return vector / max(float(np.linalg.norm(vector)), 1.0)


class ScriptedLLM(BaseChatModel):
    """A fake model that plays back prepared routes and replies, and records its input.

    An exception in either list, including KeyboardInterrupt, is raised instead of returned.
    """

    routes: list = Field(default_factory=list)
    replies: list = Field(default_factory=list)
    usage: dict | None = None  # token counts reported for every call, as providers do
    _router_inputs: list = PrivateAttr(default_factory=list)
    _agent_inputs: list = PrivateAttr(default_factory=list)
    _had_tools: list = PrivateAttr(default_factory=list)  # per agent call: were tools bound?
    _tools_bound: bool = PrivateAttr(default=False)

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def bind_tools(self, tools, **kwargs):
        self._tools_bound = True  # recorded by the next agent call
        return self

    def _record(self, messages) -> None:
        self._agent_inputs.append(messages)
        self._had_tools.append(self._tools_bound)
        self._tools_bound = False

    def with_structured_output(self, schema, **kwargs):
        def answer(messages: list[BaseMessage]) -> dict:
            self._router_inputs.append(messages)
            parsed = _next(self.routes)
            return {
                "raw": AIMessage("", usage_metadata=self.usage),
                "parsed": parsed,
                "parsing_error": None if parsed else "bad JSON",
            }

        return RunnableLambda(answer)

    def _generate(self, messages, stop=None, run_manager=None, **kwargs) -> ChatResult:
        self._record(messages)
        reply = _next(self.replies)
        if self.usage:
            reply = reply.model_copy(update={"usage_metadata": self.usage})
        return ChatResult(generations=[ChatGeneration(message=reply)])

    def _stream(self, messages, stop=None, run_manager=None, **kwargs):
        self._record(messages)
        reply = _next(self.replies)
        if reply.tool_calls:
            message = AIMessageChunk("", tool_calls=reply.tool_calls, usage_metadata=self.usage)
            yield ChatGenerationChunk(message=message)
            return
        if self.usage:  # providers send the counts in one chunk, which the stream adds up
            yield ChatGenerationChunk(message=AIMessageChunk("", usage_metadata=self.usage))
        for word in reply.text.split(" "):
            chunk = ChatGenerationChunk(message=AIMessageChunk(word + " "))
            if run_manager:
                run_manager.on_llm_new_token(chunk.text, chunk=chunk)
            yield chunk


def _next(script: list):
    item = script.pop(0)
    if isinstance(item, BaseException):
        raise item
    return item


def to(agent: str, reply: str = "") -> RouteDecision:
    """Build a router decision."""
    return RouteDecision(reason="test", agent=agent, reply=reply)


def tool_call(name: str, **args) -> AIMessage:
    """Build a model reply that asks for a tool."""
    return AIMessage("", tool_calls=[{"name": name, "args": args, "id": f"{name}-{args}"}])
