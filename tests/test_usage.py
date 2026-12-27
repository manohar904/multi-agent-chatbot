from threading import Thread

from langchain_core.messages import AIMessage, HumanMessage

from app import usage
from app.chat import Counted, describe_tokens, load_turns, stream_reply, thread_config
from app.config import get_settings
from app.documents.store import get_document_store
from app.graph import build_graph
from app.memory import get_checkpointer
from app.tools.documents import _split
from tests.conftest import ScriptedLLM, to, tool_call

CALL = {"input_tokens": 100, "output_tokens": 20, "total_tokens": 120}


def graph(llm: ScriptedLLM):
    return build_graph(llm, get_checkpointer(get_settings()))


def test_every_model_call_of_a_reply_is_counted_and_stored() -> None:
    # The router, one round of tool calls, and the answer: three calls.
    replies = [tool_call("calculate", expression="2+2"), AIMessage("4")]
    chat = graph(ScriptedLLM(routes=[to("math")], replies=replies, usage=CALL))
    events = list(stream_reply(chat, "what is 2+2?", "t"))
    assert events[-1] == Counted({"input": 300, "output": 60, "calls": 3})
    assert load_turns(chat, "t")[0].tokens == {"input": 300, "output": 60, "calls": 3}


def test_summary_notes_taken_in_other_threads_are_counted() -> None:
    store = get_document_store()
    store.add("t", "long.txt", ("Payment is due in 30 days. " * 40 + "\n\n").encode() * 40)
    parts = len(_split(store.passages("t", "long.txt")))
    assert parts >= 2
    replies = [
        tool_call("summarize_document", file_name="long.txt"),
        *(AIMessage("- a note [long.txt]") for _ in range(parts)),
        AIMessage("Payment is due in 30 days [long.txt]."),
    ]
    chat = graph(ScriptedLLM(routes=[to("documents")], replies=replies, usage=CALL))
    with usage.counting() as counted:
        result = chat.invoke({"messages": [HumanMessage("summarise long.txt")]}, thread_config("t"))
    assert counted.calls == parts + 3  # the router, the tool call, each part's notes, the answer
    assert result["messages"][-1].response_metadata["tokens"]["calls"] == parts + 3


def test_a_small_talk_reply_counts_nothing() -> None:
    chat = graph(ScriptedLLM(usage=CALL))
    assert not any(isinstance(e, Counted) for e in stream_reply(chat, "hi", "t"))
    assert load_turns(chat, "t")[0].tokens is None


def test_nothing_is_counted_outside_counting() -> None:
    usage.record(CALL)
    assert usage.current() is None


def test_new_threads_count_only_when_given_the_context() -> None:
    with usage.counting() as counted:
        plain = Thread(target=usage.record, args=(CALL,))
        given = Thread(target=usage.in_this_context(usage.record), args=(CALL,))
        for thread in (plain, given):
            thread.start()
            thread.join()
    assert counted.calls == 1


def test_token_use_is_described() -> None:
    assert describe_tokens({"input": 1200, "output": 34, "calls": 1}) == "1,234 tokens in 1 model call"
    assert describe_tokens({"input": 10, "output": 5, "calls": 3}) == "15 tokens in 3 model calls"
    assert describe_tokens(None) == ""
