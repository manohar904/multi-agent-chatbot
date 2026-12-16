from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from app.sources import MAX_LINKS, with_sources
from tests.conftest import tool_call


def search(*urls: str) -> ToolMessage:
    return ToolMessage("results", name="web_search", tool_call_id="x", artifact=list(urls))


def test_links_are_added_when_the_model_forgets_them() -> None:
    urls = [f"https://site/{i}" for i in range(5)]
    reply = with_sources(AIMessage("Answer"), [HumanMessage("q"), search(*urls), search(urls[0])])
    assert reply.text.startswith("Answer\n\nPages found by the search:")
    assert reply.text.count("https://") == MAX_LINKS


def test_cited_answers_are_left_alone() -> None:
    reply = AIMessage("Answer, from https://site/1")
    assert with_sources(reply, [search("https://site/1", "https://site/2")]) is reply


def test_nothing_is_added_without_a_successful_search() -> None:
    failed = ToolMessage("Tool error", name="web_search", tool_call_id="x", status="error")
    reply = AIMessage("From memory")
    assert with_sources(reply, [HumanMessage("q"), failed]) is reply


def test_tool_requests_are_left_alone() -> None:
    reply = tool_call("web_search", query="more")
    assert with_sources(reply, [search("https://site/1")]) is reply
