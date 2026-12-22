import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.checkpoint.memory import MemorySaver

from app.agents.base import MAX_TOOL_ROUNDS, OUT_OF_TOOLS
from app.chat import thread_config
from app.config import MemoryBackend, Settings
from app.graph import build_graph
from app.llm import LLMUnavailableError
from app.memory import get_checkpointer
from tests.conftest import ScriptedLLM, to, tool_call


def ask(graph, text: str, thread: str = "t1") -> dict:
    return graph.invoke({"messages": [HumanMessage(text)]}, thread_config(thread))


def test_the_chosen_agent_answers() -> None:
    result = ask(build_graph(ScriptedLLM(routes=[to("coding")], replies=[AIMessage("code")])), "q")
    assert result["agent"] == "coding"
    assert result["messages"][-1].text == "code"


def test_small_talk_skips_the_specialists() -> None:
    llm = ScriptedLLM(routes=[to("direct", "Fine!")])
    assert ask(build_graph(llm), "how are you?")["messages"][-1].text == "Fine!"
    assert llm._agent_inputs == []


def test_greetings_need_no_model_at_all() -> None:
    llm = ScriptedLLM()
    result = ask(build_graph(llm), "Thanks a lot!")
    assert (result["agent"], result["messages"][-1].text) == ("direct", "You're welcome!")
    assert llm._router_inputs == []


def test_the_backup_model_takes_over_everywhere() -> None:
    main = ScriptedLLM(routes=[RuntimeError("down")], replies=[RuntimeError("down")] * 2)
    backup = ScriptedLLM(routes=[to("math")], replies=[tool_call("calculate", expression="6*7"), AIMessage("It is 42")])
    assert ask(build_graph(main, backup=backup), "6 times 7")["messages"][-1].text == "It is 42"


def test_tool_results_go_back_to_the_agent() -> None:
    llm = ScriptedLLM(routes=[to("math")], replies=[tool_call("calculate", expression="6*7"), AIMessage("It is 42")])
    assert ask(build_graph(llm), "6 times 7")["messages"][-1].text == "It is 42"
    assert llm._agent_inputs[1][-1].text == "42"


def test_the_agent_can_recover_from_a_tool_error() -> None:
    llm = ScriptedLLM(routes=[to("math")], replies=[tool_call("calculate", expression="1/0"), AIMessage("Undefined")])
    error = next(m for m in ask(build_graph(llm), "q")["messages"] if isinstance(m, ToolMessage))
    assert error.status == "error"
    assert "division by zero" in error.text


def test_the_agent_is_told_when_tools_run_out() -> None:
    calls = [tool_call("calculate", expression=f"{i}+1") for i in range(MAX_TOOL_ROUNDS)]
    llm = ScriptedLLM(routes=[to("math")], replies=[*calls, AIMessage("done")])
    ask(build_graph(llm), "q")
    prompts = [messages[0].text for messages in llm._agent_inputs]
    assert [OUT_OF_TOOLS in prompt for prompt in prompts] == [False] * MAX_TOOL_ROUNDS + [True]


def test_the_agent_cannot_call_tools_after_the_limit() -> None:
    """A model that ignores the instruction can't call a tool anyway, so the reply ends."""
    calls = [tool_call("calculate", expression=f"{i}+1") for i in range(MAX_TOOL_ROUNDS)]
    llm = ScriptedLLM(routes=[to("math")], replies=[*calls, AIMessage("4, from what I found")])
    result = ask(build_graph(llm), "q")
    assert llm._had_tools == [True] * MAX_TOOL_ROUNDS + [False]
    last_input = llm._agent_inputs[-1]
    assert not any(isinstance(m, ToolMessage) or getattr(m, "tool_calls", None) for m in last_input)
    assert "[Result of the tool calculate with {'expression': '2+1'}]" in last_input[-1].text
    assert result["messages"][-1].text == "4, from what I found"


def test_threads_are_remembered_separately() -> None:
    llm = ScriptedLLM(
        routes=[to("coding"), to("math"), to("coding")], replies=[AIMessage(x) for x in ("a1", "a2", "b1")]
    )
    graph = build_graph(llm, MemorySaver())
    ask(graph, "q1", "a")
    ask(graph, "q2", "a")
    ask(graph, "q3", "b")
    assert [m.text for m in llm._router_inputs[1][1:]] == ["q1", "a1", "q2"]
    assert [m.text for m in llm._router_inputs[2][1:]] == ["q3"]


def test_a_failed_message_does_not_break_the_conversation() -> None:
    llm = ScriptedLLM(routes=[RuntimeError("down"), to("coding")], replies=[AIMessage("ok")])
    graph = build_graph(llm, MemorySaver())
    with pytest.raises(LLMUnavailableError):
        ask(graph, "lost")
    ask(graph, "again")
    assert [m.text for m in llm._router_inputs[1][1:]] == ["again"]


def test_sqlite_survives_a_restart(tmp_path) -> None:
    settings = Settings(memory_backend=MemoryBackend.SQLITE, sqlite_path=tmp_path / "db" / "chat.db")
    for expected in (2, 4):  # each loop opens the file again, like a new process
        saver = get_checkpointer(settings)
        graph = build_graph(ScriptedLLM(routes=[to("coding")], replies=[AIMessage("a")]), saver)
        assert len(ask(graph, "q")["messages"]) == expected
        saver.conn.close()
