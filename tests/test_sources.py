import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from app.sources import MATCH_HEADING, MAX_LINKS, NO_MATCH_HEADING, with_sources
from tests.conftest import tool_call

BLOG = ("https://blog", "Best Python version", "Python 3.14 is the latest stable version of Python.")
OFFICIAL = ("https://python.org/latest/", "Python Release", "Python 3.15.3 is a maintenance release.")


def search(*pages: tuple[str, str, str]) -> ToolMessage:
    found = [{"href": url, "title": title, "body": body} for url, title, body in pages]
    return ToolMessage("results", name="web_search", tool_call_id="x", artifact=found)


def links(answer: str, question: str, *searches: ToolMessage) -> list[str]:
    text = with_sources(AIMessage(answer), [HumanMessage(question), *searches]).text
    return [line.removeprefix("- ") for line in text.splitlines() if line.startswith("- ")]


def test_the_page_with_the_answer_is_linked_even_from_a_later_search() -> None:
    answer = "The latest stable version is **Python 3.15.3**."
    question = "What is the latest stable version of python?"
    assert links(answer, question, search(BLOG), search(OFFICIAL)) == ["https://python.org/latest/"]


def test_pages_are_matched_by_name_and_ranked() -> None:
    pages = search(
        ("https://a", "Microsoft", "Microsoft makes Windows."),
        ("https://b", "Leaders", "Satya Nadella runs Microsoft."),
        ("https://c", "Leaders", "Satya Nadella has led Microsoft since 2014."),
    )
    answer = "Satya Nadella has been the CEO since 2014."
    assert links(answer, "Who is the CEO of Microsoft?", pages) == ["https://c"]


def test_amounts_match_with_or_without_commas() -> None:
    pages = search(("https://a", "Fees", "It costs 900."), ("https://b", "Fees", "It costs 12500."))
    assert links("It costs 12,500.", "What does it cost?", pages) == ["https://b"]


def test_the_same_page_with_and_without_www_is_linked_once() -> None:
    urls = ("https://www.a.com/x", "https://b.com", "https://a.com/x/")
    pages = search(*[(url, "Title", "Costs 42") for url in urls])
    assert links("It is 42", "q", pages) == ["https://www.a.com/x", "https://b.com"]


def test_single_digits_are_not_evidence() -> None:
    pages = search(("https://a", "Other", "Chapter 4 of 7."), OFFICIAL)
    assert links("It is 3.15.3 [1, 4].", "q", pages) == ["https://python.org/latest/"]


def test_at_most_three_links_are_added_once_each() -> None:
    pages = [(f"https://site/{i}", "Title", "Costs 42") for i in range(5)]
    found = links("It is 42", "q", search(*pages), search(pages[0]))
    assert found == [f"https://site/{i}" for i in range(MAX_LINKS)]


@pytest.mark.parametrize(
    ("answer", "heading"),
    [("It is 3.15.3.", MATCH_HEADING), ("It is 9.9.", NO_MATCH_HEADING), ("No.", NO_MATCH_HEADING)],
)
def test_the_heading_says_whether_the_pages_match(answer: str, heading: str) -> None:
    reply = with_sources(AIMessage(answer), [HumanMessage("q"), search(OFFICIAL)])
    assert reply.text == f"{answer}\n\n{heading}\n- https://python.org/latest/"


@pytest.mark.parametrize("cited", ["https://python.org/latest/", "https://python.org/latest"])
def test_cited_answers_are_left_alone(cited: str) -> None:
    reply = AIMessage(f"Answer, from {cited}")
    assert with_sources(reply, [search(BLOG, OFFICIAL)]) is reply


def test_nothing_is_added_without_a_successful_search() -> None:
    failed = ToolMessage("Tool error", name="web_search", tool_call_id="x", status="error")
    reply = AIMessage("From memory")
    assert with_sources(reply, [HumanMessage("q"), failed]) is reply


def test_tool_requests_are_left_alone() -> None:
    reply = tool_call("web_search", query="more")
    assert with_sources(reply, [search(BLOG)]) is reply
