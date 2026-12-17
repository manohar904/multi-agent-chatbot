import pytest
from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import MemorySaver

from app.chat import (
    AnswerReplaced,
    Conversation,
    Routed,
    Token,
    ToolFinished,
    ToolStarted,
    ToolUse,
    delete_conversation,
    list_conversations,
    load_turns,
    stream_reply,
)
from app.config import Settings
from app.documents.store import get_document_store
from app.graph import build_graph
from app.llm import LLMUnavailableError
from app.memory import get_checkpointer
from app.tools import web_search
from tests.conftest import ScriptedLLM, to, tool_call

USE = ToolUse("calculate", {"expression": "6*7"}, "42", is_error=False)


def test_streams_events_in_order_and_reloads_the_turn() -> None:
    llm = ScriptedLLM(routes=[to("math")], replies=[tool_call("calculate", expression="6*7"), AIMessage("It is 42")])
    graph = build_graph(llm, MemorySaver())
    events = list(stream_reply(graph, "6 times 7", "t"))
    assert events == [
        Routed("math", "test"),
        ToolStarted("calculate"),
        ToolFinished(USE),
        Token("It "),
        Token("is "),
        Token("42 "),
    ]
    [turn] = load_turns(graph, "t")
    assert (turn.question, turn.agent, turn.tools, turn.answer) == ("6 times 7", "math", [USE], "It is 42 ")


def test_small_talk_is_sent_once() -> None:
    graph = build_graph(ScriptedLLM(routes=[to("direct", "Hi!")]))
    assert list(stream_reply(graph, "how are you?", "t")) == [Routed("direct", "test"), Token("Hi!")]


def test_text_added_after_streaming_is_shown(monkeypatch) -> None:
    found = [{"title": "T", "href": "https://x", "body": ""}]
    monkeypatch.setattr(web_search, "_search_engines", lambda query: found)
    replies = [tool_call("web_search", query="q"), AIMessage("Yes")]
    llm = ScriptedLLM(routes=[to("research")], replies=replies)
    graph = build_graph(llm, MemorySaver())
    events = list(stream_reply(graph, "q", "t"))
    shown = "".join(event.text for event in events if isinstance(event, Token))
    assert "https://x" in shown
    assert shown == load_turns(graph, "t")[0].answer


def test_a_backup_answer_replaces_a_half_streamed_one() -> None:
    class BreaksMidway(ScriptedLLM):
        def _stream(self, messages, stop=None, run_manager=None, **kwargs):
            yield from super()._stream(messages, stop, run_manager, **kwargs)
            raise RuntimeError("connection lost")

    main = BreaksMidway(routes=[to("coding")], replies=[AIMessage("Half an")])
    graph = build_graph(main, MemorySaver(), ScriptedLLM(replies=[AIMessage("Full answer")]))
    events = list(stream_reply(graph, "q", "t"))
    assert events[-1] == AnswerReplaced("Full answer ")


def test_a_failed_turn_has_no_answer() -> None:
    graph = build_graph(ScriptedLLM(routes=[RuntimeError("down")]), MemorySaver())
    try:
        list(stream_reply(graph, "q", "t"))
    except LLMUnavailableError:
        pass
    assert load_turns(graph, "t")[0].answer is None


@pytest.mark.parametrize("backend", ["memory", "sqlite"])
def test_lists_conversations_by_latest_use(backend: str, tmp_path, monkeypatch) -> None:
    checkpointer = get_checkpointer(Settings(memory_backend=backend, sqlite_path=tmp_path / "c.db"))
    graph = build_graph(ScriptedLLM(routes=[to("direct", "Ok")] * 4), checkpointer)
    assert list_conversations(graph) == []
    load_turns(graph, "opened but never used")
    for thread_id, text in [("a", "first\nquestion"), ("b", "long " * 20), ("c", "third"), ("a", "more")]:
        list(stream_reply(graph, text, thread_id))
    shortened = "long long long long long long long lo..."
    assert list_conversations(graph) == [
        Conversation("a", "first question"),
        Conversation("c", "third"),
        Conversation("b", shortened),
    ]
    monkeypatch.setattr("app.chat.MAX_CONVERSATIONS", 2)
    assert [c.thread_id for c in list_conversations(graph)] == ["a", "c"]


@pytest.mark.parametrize("backend", ["memory", "sqlite"])
def test_deleting_removes_one_conversation_and_its_documents(backend: str, tmp_path) -> None:
    checkpointer = get_checkpointer(Settings(memory_backend=backend, sqlite_path=tmp_path / "c.db"))
    graph = build_graph(ScriptedLLM(routes=[to("direct", "Ok")] * 2), checkpointer)
    store = get_document_store()
    for thread_id in ("gone", "kept"):
        list(stream_reply(graph, thread_id, thread_id))
        store.add(thread_id, "a.txt", b"rent")
        store.add(thread_id, "b.txt", b"rent")
    delete_conversation(graph, "gone")
    assert list_conversations(graph) == [Conversation("kept", "kept")]
    assert load_turns(graph, "gone") == []
    assert store.search("gone", "rent") == []
    assert len(load_turns(graph, "kept")) == 1
    assert len(store.search("kept", "rent")) == 2
