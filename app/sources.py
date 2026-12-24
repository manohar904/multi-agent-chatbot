"""Makes sure that answers based on a web search, or on pages read, show where they came from."""

import re
from collections.abc import Sequence

from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, ToolMessage

MAX_LINKS = 3
WEB_TOOLS = frozenset({"web_search", "read_page"})
MATCH_HEADING = "Pages found by the search that match this answer:"
NO_MATCH_HEADING = "The search found these pages, but they may not support this answer:"

# Versions, dates and amounts ("3.15.3", "12,500"), and capitalised words, which are mostly names.
_NUMBER = re.compile(r"\d+(?:[.,]\d+)*")
_NAME = re.compile(r"\b[A-Z]\w{2,}")
_NUMBER_WEIGHT = 3  # an exact number says more than a name, which many pages share
_NOT_NAMES = frozenset(
    """also although and are based because but can currently for from have here however its latest
    most not note please since some source sources such that the their there these they this those
    though using was were what when where which while who with yes you your""".split()
)


def searched_pages(turn: Sequence[AnyMessage]) -> dict[str, str]:
    """Return the URL and text of each page found by this turn's searches or read, in order."""
    pages: dict[str, str] = {}
    for message in turn:
        if isinstance(message, ToolMessage) and message.name in WEB_TOOLS:
            for result in message.artifact or []:
                text = f"{result['title']}\n{result['body']}"
                pages[result["href"]] = f"{pages.get(result['href'], '')}\n{text}"
    return pages


def cites_any(answer: str, urls: Sequence[str]) -> bool:
    """Whether the answer contains one of these links. Models often drop the final slash."""
    return any(url.rstrip("/") in answer for url in urls)


def with_sources(reply: AIMessage, turn: Sequence[AnyMessage]) -> AIMessage:
    """Add links to the best matching pages if the model's final answer doesn't cite any."""
    pages = searched_pages(turn)
    if reply.tool_calls or not pages or cites_any(reply.text, list(pages)):
        return reply
    question = " ".join(m.text for m in turn if isinstance(m, HumanMessage))
    matches = _matching_pages(reply.text, question, pages)
    heading = MATCH_HEADING if matches else NO_MATCH_HEADING
    links = "\n".join(f"- {url}" for url in _without_repeats(matches or list(pages))[:MAX_LINKS])
    return reply.model_copy(update={"content": f"{reply.text}\n\n{heading}\n{links}"})


def _without_repeats(urls: Sequence[str]) -> list[str]:
    """Searches often return a page twice, with and without "www.". Keep the first."""
    different: dict[str, str] = {}
    for url in urls:
        different.setdefault(re.sub(r"^https?://(www\.)?|/$", "", url), url)
    return list(different.values())


def _matching_pages(answer: str, question: str, pages: dict[str, str]) -> list[str]:
    """Return the pages that share the most facts with the answer, best first.

    Facts that are already in the question are ignored, because every result repeats them.
    """
    facts = _facts(answer).keys() - _facts(question.title()).keys()
    scores = {}
    for url, text in pages.items():
        found = _facts(text)
        scores[url] = sum(found[fact] for fact in facts if fact in found)
    best = max(scores.values())
    # Pages far behind the best one usually share only a passing detail.
    good = [url for url, score in scores.items() if score and score >= best / 2]
    return sorted(good, key=scores.__getitem__, reverse=True)


def _facts(text: str) -> dict[str, int]:
    """Return the numbers and names in a text, with their weights."""
    names = {name.lower(): 1 for name in _NAME.findall(text)}
    numbers = {
        number.replace(",", ""): _NUMBER_WEIGHT
        for number in _NUMBER.findall(text)
        if len(number) > 1  # single digits are on almost every page
    }
    return {fact: weight for fact, weight in (names | numbers).items() if fact not in _NOT_NAMES}
