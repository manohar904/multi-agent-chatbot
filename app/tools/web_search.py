"""Free web search that needs no API key.

The ddgs library reads public search pages, and those engines often block automated
requests. When they do, Wikipedia's official API is used instead.
"""

import logging

import httpx
from ddgs import DDGS
from ddgs.exceptions import DDGSException
from langchain_core.tools import tool

from app.config import get_settings

logger = logging.getLogger(__name__)

MAX_RESULTS = 5
TIMEOUT_SECONDS = 10
WIKIPEDIA_API = "https://en.wikipedia.org/w/api.php"
USER_AGENT = "multi-agent-chatbot/0.1 (learning project)"


@tool(response_format="content_and_artifact")
def web_search(query: str) -> tuple[str, list[str]]:
    """Search the web and return titles, URLs and short text snippets.

    Use a short, specific query, and include the year when the question is about recent events.
    """
    results = _search_engines(query)
    if results:
        return _format("Web results", results), _urls(results)

    logger.warning("search engines returned nothing usable; trying Wikipedia")
    results = _search_wikipedia(query)
    if results:
        heading = "Web search was unavailable. Wikipedia results, possibly not current"
        return _format(heading, results), _urls(results)
    raise ValueError("no results from web search or Wikipedia; try a shorter query")


def _search_engines(query: str) -> list[dict[str, str]]:
    try:
        results = DDGS(timeout=TIMEOUT_SECONDS).text(
            query, max_results=MAX_RESULTS, backend=get_settings().search_backend
        )
    except DDGSException as exc:  # also raised when an engine blocks the request
        logger.debug("ddgs: %s", exc)
        return []
    return [r for r in results if r["href"].startswith("http")]  # drop redirect links


def _search_wikipedia(query: str) -> list[dict[str, str]]:
    params = {
        "action": "query", "format": "json", "formatversion": 2,
        "generator": "search", "gsrsearch": query, "gsrlimit": 3,
        "prop": "extracts|info", "inprop": "url",
        "exintro": 1, "explaintext": 1, "exchars": 1000,
    }
    try:
        response = httpx.get(
            WIKIPEDIA_API, params=params, headers={"User-Agent": USER_AGENT}, timeout=TIMEOUT_SECONDS
        )
        response.raise_for_status()
        pages = response.json().get("query", {}).get("pages", [])
    except (httpx.HTTPError, ValueError) as exc:
        logger.warning("Wikipedia search failed: %s", exc)
        return []
    return [
        {"title": p["title"], "href": p["fullurl"], "body": p.get("extract", "")}
        for p in sorted(pages, key=lambda page: page["index"])
    ]


def _urls(results: list[dict[str, str]]) -> list[str]:
    """The artifact: kept with the tool result for our code, but not sent to the model."""
    return [r["href"] for r in results]


def _format(heading: str, results: list[dict[str, str]]) -> str:
    items = (
        f"[{i}] {r['title']}\nURL: {r['href']}\n{r['body']}" for i, r in enumerate(results, start=1)
    )
    return f"{heading}:\n\n" + "\n\n".join(items)
