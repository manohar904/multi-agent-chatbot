from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from app.history import MAX_PAST_TURNS, current_turn, model_view
from tests.conftest import tool_call


def texts(messages: list) -> list[str]:
    return [message.text for message in messages]


def test_past_turns_lose_tool_calls_but_the_current_turn_keeps_them() -> None:
    call = tool_call("calculate", expression="1+1")
    result = ToolMessage("2", tool_call_id="x")
    view = model_view([HumanMessage("q1"), call, result, AIMessage("two"), HumanMessage("q2"), call, result])
    assert texts(view[:2]) == ["q1", "two"]
    assert view[2:] == [HumanMessage("q2"), call, result]


def test_unanswered_turns_are_not_sent() -> None:
    cut_short = [HumanMessage("failed"), tool_call("calculate", expression="1")]
    view = model_view([*cut_short, HumanMessage("also failed"), HumanMessage("now")])
    assert texts(view) == ["now"]


def test_only_recent_turns_are_sent() -> None:
    old = [m for i in range(50) for m in (HumanMessage(f"q{i}"), AIMessage("a"))]
    view = model_view([*old, HumanMessage("now")])
    assert len(view) == 2 * MAX_PAST_TURNS + 1
    assert view[-3].text == "q49"


def test_empty_conversation() -> None:
    assert model_view([]) == []
    assert current_turn([]) == []
