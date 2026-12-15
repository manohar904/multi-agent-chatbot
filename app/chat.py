"""A UI-friendly view of the graph: live events for a reply, and past turns.

User interfaces use this module, so they don't depend on LangGraph's stream format.
"""

from collections.abc import Iterator, Sequence
from dataclasses import dataclass

from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, ToolMessage
from langgraph.graph.state import CompiledStateGraph

from app.agents.registry import AGENTS
from app.agents.router import DIRECT
from app.history import is_answered, split_turns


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


Event = Routed | ToolStarted | ToolFinished | Token


@dataclass(frozen=True)
class Turn:
    """One stored question with its answer. `answer` is None if an error cut it short."""

    question: str
    agent: str | None
    reason: str | None
    tools: list[ToolUse]
    answer: str | None


def thread_config(thread_id: str) -> dict:
    """Return the LangGraph config that selects one conversation."""
    return {"configurable": {"thread_id": thread_id}}


def stream_reply(graph: CompiledStateGraph, text: str, thread_id: str) -> Iterator[Event]:
    """Send a message and yield events while the graph works on the reply."""
    turn: list[AnyMessage] = []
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
                yield Token(chunk.text)
            continue
        for update in payload.values():
            if "agent" in update:
                yield Routed(update["agent"], update["route_reason"])
            for message in update.get("messages", []):
                turn.append(message)
                yield from _message_events(message, turn, update)


def _message_events(message: AnyMessage, turn: list[AnyMessage], update: dict) -> Iterator[Event]:
    if isinstance(message, ToolMessage):
        yield ToolFinished(_tool_use(message, turn))
    elif isinstance(message, AIMessage):
        for call in message.tool_calls:
            yield ToolStarted(call["name"])
        if update.get("agent") == DIRECT:  # small talk isn't streamed token by token
            yield Token(message.text)


def load_turns(graph: CompiledStateGraph, thread_id: str) -> list[Turn]:
    """Return a stored conversation, oldest first."""
    state = graph.get_state(thread_config(thread_id)).values
    return [_to_turn(messages) for messages in split_turns(state.get("messages", []))]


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
