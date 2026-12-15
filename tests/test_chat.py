from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import MemorySaver

from app.chat import Routed, Token, ToolFinished, ToolStarted, ToolUse, load_turns, stream_reply
from app.graph import build_graph
from app.llm import LLMUnavailableError
from tests.conftest import ScriptedLLM, to, tool_call

USE = ToolUse("calculate", {"expression": "6*7"}, "42", is_error=False)


def test_streams_events_in_order_and_reloads_the_turn() -> None:
    llm = ScriptedLLM(
        routes=[to("math")], replies=[tool_call("calculate", expression="6*7"), AIMessage("It is 42")]
    )
    graph = build_graph(llm, MemorySaver())
    events = list(stream_reply(graph, "6 times 7", "t"))
    assert events == [
        Routed("math", "test"), ToolStarted("calculate"), ToolFinished(USE),
        Token("It "), Token("is "), Token("42 "),
    ]
    [turn] = load_turns(graph, "t")
    assert (turn.question, turn.agent, turn.tools, turn.answer) == ("6 times 7", "math", [USE], "It is 42 ")


def test_small_talk_is_sent_once() -> None:
    graph = build_graph(ScriptedLLM(routes=[to("direct", "Hi!")]))
    assert list(stream_reply(graph, "hello", "t")) == [Routed("direct", "test"), Token("Hi!")]


def test_a_failed_turn_has_no_answer() -> None:
    graph = build_graph(ScriptedLLM(routes=[RuntimeError("down")]), MemorySaver())
    try:
        list(stream_reply(graph, "q", "t"))
    except LLMUnavailableError:
        pass
    assert load_turns(graph, "t")[0].answer is None
