"""A UI-friendly view of the graph: live events for a reply, and past turns.

User interfaces use this module, so they don't depend on LangGraph's stream format.
"""

from collections.abc import Iterator, Sequence
from dataclasses import dataclass

from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, ToolMessage
from langgraph.graph.state import CompiledStateGraph

from app.agents.registry import AGENTS
from app.documents.store import get_document_store
from app.history import is_answered, split_turns
from app.memory import recent_thread_ids

MAX_CONVERSATIONS = 20  # how many past conversations to list
MAX_TITLE_CHARS = 40


@dataclass(frozen=True)
class ToolUse:
    """One finished tool call."""

    name: str
    args: dict
    result: str
    is_error: bool


@dataclass(frozen=True)
class Routed:
    """The router chose an agent."""

    agent: str
    reason: str


@dataclass(frozen=True)
class ToolStarted:
    """An agent asked for a tool."""

    name: str


@dataclass(frozen=True)
class ToolFinished:
    """A tool returned a result or an error."""

    use: ToolUse


@dataclass(frozen=True)
class Token:
    """The next piece of the answer."""

    text: str


@dataclass(frozen=True)
class AnswerReplaced:
    """Discard the text shown so far and show this: the backup model took over mid-answer."""

    text: str


Event = Routed | ToolStarted | ToolFinished | Token | AnswerReplaced


@dataclass(frozen=True)
class Turn:
    """One stored question with its answer. `answer` is None if an error cut it short."""

    question: str
    agent: str | None
    reason: str | None
    tools: list[ToolUse]
    answer: str | None


@dataclass(frozen=True)
class Conversation:
    """A stored conversation. The title is its first question, shortened."""

    thread_id: str
    title: str


def thread_config(thread_id: str) -> dict:
    """Return the LangGraph config that selects one conversation."""
    return {"configurable": {"thread_id": thread_id}}


def stream_reply(graph: CompiledStateGraph, text: str, thread_id: str) -> Iterator[Event]:
    """Send a message and yield events while the graph works on the reply."""
    turn: list[AnyMessage] = []
    shown = ""  # text streamed for the current step
    stream = graph.stream(
        {"messages": [HumanMessage(text)]},
        thread_config(thread_id),
        stream_mode=["messages", "updates"],  # pieces of text, and finished steps
    )
    for mode, payload in stream:
        if mode == "messages":
            chunk, metadata = payload
            # Skips the router's JSON and the raw tool results.
            if metadata["langgraph_node"] in AGENTS and chunk.text:
                shown += chunk.text
                yield Token(chunk.text)
            continue
        for update in payload.values():
            if "agent" in update:
                yield Routed(update["agent"], update["route_reason"])
            for message in update.get("messages", []):
                turn.append(message)
                yield from _message_events(message, turn, shown)
            shown = ""


def _message_events(message: AnyMessage, turn: list[AnyMessage], shown: str) -> Iterator[Event]:
    if isinstance(message, ToolMessage):
        yield ToolFinished(_tool_use(message, turn))
    elif isinstance(message, AIMessage):
        for call in message.tool_calls:
            yield ToolStarted(call["name"])
        if message.tool_calls or message.text == shown:
            return
        # The stored answer has more than was streamed: small talk, or links added by our code.
        if message.text.startswith(shown):
            yield Token(message.text[len(shown) :])
        else:
            yield AnswerReplaced(message.text)


def load_turns(graph: CompiledStateGraph, thread_id: str) -> list[Turn]:
    """Return a stored conversation, oldest first."""
    state = graph.get_state(thread_config(thread_id)).values
    return [_to_turn(messages) for messages in split_turns(state.get("messages", []))]


def list_conversations(graph: CompiledStateGraph) -> list[Conversation]:
    """Return the stored conversations, most recently used first."""
    found = []
    for thread_id in recent_thread_ids(graph.checkpointer, MAX_CONVERSATIONS):
        if turns := load_turns(graph, thread_id):
            found.append(Conversation(thread_id, _shorten(turns[0].question)))
    return found


def delete_conversation(graph: CompiledStateGraph, thread_id: str) -> None:
    """Delete a conversation and its documents for good."""
    # Documents first: if that fails, the conversation is still listed and can be deleted again.
    get_document_store().remove_all(thread_id)
    graph.checkpointer.delete_thread(thread_id)


def _shorten(text: str) -> str:
    text = " ".join(text.split())
    return text if len(text) <= MAX_TITLE_CHARS else text[: MAX_TITLE_CHARS - 3].rstrip() + "..."


def _to_turn(messages: list[AnyMessage]) -> Turn:
    last = messages[-1]
    answered = is_answered(messages)
    return Turn(
        question=messages[0].text,
        agent=last.response_metadata.get("agent") if answered else None,
        reason=last.response_metadata.get("route_reason") if answered else None,
        tools=[_tool_use(m, messages) for m in messages if isinstance(m, ToolMessage)],
        answer=last.text if answered else None,
    )


def _tool_use(result: ToolMessage, turn: Sequence[AnyMessage]) -> ToolUse:
    """Pair a tool result with the call that requested it."""
    calls = (c for m in turn if isinstance(m, AIMessage) for c in m.tool_calls)
    args = next((c["args"] for c in calls if c["id"] == result.tool_call_id), {})
    return ToolUse(result.name or "tool", args, result.text, result.status == "error")
