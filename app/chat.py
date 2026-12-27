"""A UI-friendly view of the graph: live events for a reply, and past turns.

User interfaces use this module, so they don't depend on LangGraph's stream format.
"""

import re
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from datetime import date

from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, ToolMessage
from langgraph.graph.state import CompiledStateGraph

from app.agents.registry import AGENTS
from app.agents.router import DIRECT
from app.documents.store import get_document_store
from app.history import is_answered, split_turns
from app.memory import recent_thread_ids
from app.usage import METADATA_KEY, counting

MAX_CONVERSATIONS = 20  # how many past conversations to list
MAX_TITLE_CHARS = 40  # in lists
MAX_SAVED_TITLE_CHARS = 100  # for titles the user chooses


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


@dataclass(frozen=True)
class Counted:
    """The reply is finished, and these tokens were used for it."""

    tokens: dict[str, int]


@dataclass(frozen=True)
class MemoryUpdated:
    """Facts about the user were saved or forgotten, such as "Saved to memory: Lives in Pune"."""

    note: str


Event = Routed | ToolStarted | ToolFinished | Token | AnswerReplaced | Counted | MemoryUpdated


@dataclass(frozen=True)
class Turn:
    """One stored question with its answer. `answer` is None if an error cut it short."""

    question: str
    agent: str | None
    reason: str | None
    tools: list[ToolUse]
    answer: str | None
    tokens: dict[str, int] | None = None  # input, output and calls; None if not counted
    memory_note: str = ""  # facts saved or forgotten in this turn


def describe_tokens(tokens: dict[str, int] | None) -> str:
    """Describe a reply's token use, such as "1,234 tokens in 3 model calls". Empty if not counted."""
    if not tokens:
        return ""
    total = tokens["input"] + tokens["output"]
    calls = tokens["calls"]
    return f"{total:,} tokens in {calls} model call{'s' if calls != 1 else ''}"


@dataclass(frozen=True)
class Conversation:
    """A stored conversation. The title is the one the user chose, or else the first question."""

    thread_id: str
    title: str  # shortened for lists
    full_title: str


def thread_config(thread_id: str) -> dict:
    """Return the LangGraph config that selects one conversation."""
    return {"configurable": {"thread_id": thread_id}}


def stream_reply(graph: CompiledStateGraph, text: str, thread_id: str) -> Iterator[Event]:
    """Send a message and yield events while the graph works on the reply."""
    with counting():  # the graph stores the count on the answer
        yield from _stream_events(graph, text, thread_id)


def _stream_events(graph: CompiledStateGraph, text: str, thread_id: str) -> Iterator[Event]:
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
            if update.get("memory_note"):
                yield MemoryUpdated(update["memory_note"])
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
        if message.tool_calls:
            return
        if message.text != shown:
            # The stored answer has more than was streamed: small talk, or links added by our code.
            if message.text.startswith(shown):
                yield Token(message.text[len(shown) :])
            else:
                yield AnswerReplaced(message.text)
        if tokens := message.response_metadata.get(METADATA_KEY):
            yield Counted(tokens)


def load_turns(graph: CompiledStateGraph, thread_id: str) -> list[Turn]:
    """Return a stored conversation, oldest first."""
    state = graph.get_state(thread_config(thread_id)).values
    return [_to_turn(messages) for messages in split_turns(state.get("messages", []))]


def list_conversations(graph: CompiledStateGraph, prefix: str = "") -> list[Conversation]:
    """Return the stored conversations whose IDs start with `prefix`, most recently used first."""
    found = []
    for thread_id in recent_thread_ids(graph.checkpointer, MAX_CONVERSATIONS, prefix):
        if title := conversation_title(graph, thread_id):
            found.append(Conversation(thread_id, _shorten(title, MAX_TITLE_CHARS), title))
    return found


def conversation_title(graph: CompiledStateGraph, thread_id: str) -> str:
    """Return the title the user chose, or else the first question. Empty if there is no conversation."""
    state = graph.get_state(thread_config(thread_id)).values
    turns = split_turns(state.get("messages", []))
    if not turns:
        return ""
    return state.get("title") or _shorten(turns[0][0].text, MAX_SAVED_TITLE_CHARS)


def rename_conversation(graph: CompiledStateGraph, thread_id: str, title: str) -> None:
    """Give a conversation a title. An empty one brings back the first question as the title.

    Raises ValueError if there is no such conversation.
    """
    if not conversation_title(graph, thread_id):
        raise ValueError(f"There is no conversation {thread_id}.")
    # Saved in the conversation's own state, so deleting the conversation deletes the title too.
    graph.update_state(thread_config(thread_id), {"title": _shorten(title, MAX_SAVED_TITLE_CHARS)})


def export_markdown(graph: CompiledStateGraph, thread_id: str) -> str:
    """Return a conversation as a Markdown document: each question and its answer."""
    lines = [
        f"# {conversation_title(graph, thread_id) or 'Empty conversation'}",
        "",
        f"Conversation {thread_id}, exported on {date.today().isoformat()}.",
    ]
    for turn in load_turns(graph, thread_id):
        lines += ["", "---", "", "**You:**", "", turn.question.strip(), "", f"**{_speaker(turn)}:**", ""]
        if turn.tools:
            used = ", ".join(dict.fromkeys(use.name for use in turn.tools))  # each tool once, in order
            lines += [f"_Tools used: {used}_", ""]
        lines.append("_Not answered: an error cut the reply short._" if turn.answer is None else turn.answer.strip())
    return "\n".join(lines) + "\n"


def export_file_name(title: str, thread_id: str) -> str:
    """Return a safe file name for an exported conversation, such as trip-to-hampi-1a2b3c4d.md."""
    words = re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-")[:MAX_TITLE_CHARS].rstrip("-")
    return f"{words}-{thread_id}.md" if words else f"conversation-{thread_id}.md"


def delete_conversation(graph: CompiledStateGraph, thread_id: str) -> None:
    """Delete a conversation and its documents for good."""
    # Documents first: if that fails, the conversation is still listed and can be deleted again.
    get_document_store().remove_all(thread_id)
    graph.checkpointer.delete_thread(thread_id)


def _shorten(text: str, limit: int) -> str:
    text = " ".join(text.split())
    return text if len(text) <= limit else text[: limit - 3].rstrip() + "..."


def _speaker(turn: Turn) -> str:
    if turn.agent in (None, DIRECT):
        return "Assistant"
    return f"Assistant ({turn.agent} agent)"


def _to_turn(messages: list[AnyMessage]) -> Turn:
    last = messages[-1]
    answered = is_answered(messages)
    return Turn(
        question=messages[0].text,
        agent=last.response_metadata.get("agent") if answered else None,
        reason=last.response_metadata.get("route_reason") if answered else None,
        tools=[_tool_use(m, messages) for m in messages if isinstance(m, ToolMessage)],
        answer=last.text if answered else None,
        tokens=last.response_metadata.get(METADATA_KEY) if answered else None,
        memory_note=last.response_metadata.get("memory_note", "") if answered else "",
    )


def _tool_use(result: ToolMessage, turn: Sequence[AnyMessage]) -> ToolUse:
    """Pair a tool result with the call that requested it."""
    calls = (c for m in turn if isinstance(m, AIMessage) for c in m.tool_calls)
    args = next((c["args"] for c in calls if c["id"] == result.tool_call_id), {})
    return ToolUse(result.name or "tool", args, result.text, result.status == "error")
