"""Turns the stored conversation into what the models should see.

The checkpointer stores everything. Models get a smaller view: past turns as plain
question-and-answer text, and the current turn in full, including its tool calls.
One agent therefore never receives another agent's tool calls, which some providers reject.
"""

from collections.abc import Callable, Sequence

from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, ToolMessage

MAX_PAST_TURNS = 10  # older turns stay stored, but are no longer sent


def split_turns(messages: Sequence[AnyMessage]) -> list[list[AnyMessage]]:
    """Group messages into turns. Each turn starts with a user message."""
    turns: list[list[AnyMessage]] = []
    for message in messages:
        if isinstance(message, HumanMessage) or not turns:
            turns.append([])
        turns[-1].append(message)
    return turns


def current_turn(messages: Sequence[AnyMessage]) -> list[AnyMessage]:
    """Return the latest user message and everything after it."""
    turns = split_turns(messages)
    return turns[-1] if turns else []


def model_view(messages: Sequence[AnyMessage]) -> list[AnyMessage]:
    """Return the messages to send to a model."""
    *past, current = split_turns(messages) or [[]]
    answered = [turn for turn in past if is_answered(turn)]
    view: list[AnyMessage] = []
    for turn in answered[-MAX_PAST_TURNS:]:
        view += [turn[0], AIMessage(turn[-1].text)]
    return view + current


def is_answered(turn: list[AnyMessage]) -> bool:
    """False for turns cut short by an error, which would confuse the model."""
    last = turn[-1]
    return isinstance(last, AIMessage) and not last.tool_calls and bool(last.text.strip())


def tool_rounds_as_text(
    messages: Sequence[AnyMessage], convert: Callable[[AIMessage], bool]
) -> list[AnyMessage]:
    """Replace the tool calls of the chosen messages, and their results, with plain text."""
    calls = {
        call["id"]: call
        for m in messages
        if isinstance(m, AIMessage) and m.tool_calls and convert(m)
        for call in m.tool_calls
    }
    view: list[AnyMessage] = []
    for message in messages:
        if isinstance(message, ToolMessage) and message.tool_call_id in calls:
            call = calls[message.tool_call_id]
            view.append(
                HumanMessage(f"[Result of the tool {call['name']} with {call['args']}]\n{message.text}")
            )
        elif not (isinstance(message, AIMessage) and any(c["id"] in calls for c in message.tool_calls)):
            view.append(message)
    return view
