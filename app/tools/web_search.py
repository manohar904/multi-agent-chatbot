"""Web search. Each source is tried only if the one before it returned nothing.

1. Free search engines, through the ddgs library. They often block automated requests, but
   when they work, they tend to find better sources than Tavily.
2. Tavily, a search API, if TAVILY_API_KEY is set.
3. Wikipedia's official API.
"""

import logging
import re

import httpx
from ddgs import DDGS
from ddgs.exceptions import DDGSException
from langchain_core.tools import tool
from pydantic import BaseModel, Field, model_validator

from app.config import get_settings

logger = logging.getLogger(__name__)

MAX_RESULTS = 5
TIMEOUT_SECONDS = 10
TAVILY_API = "https://api.tavily.com/search"
MAX_SNIPPET_CHARS = 1000
WIKIPEDIA_API = "https://en.wikipedia.org/w/api.php"
USER_AGENT = "multi-agent-chatbot/0.1 (learning project)"

_TAVILY_ERRORS = {
    401: "it rejected the API key. Check TAVILY_API_KEY in .env",
    429: "too many requests",
    432: "the key's or plan's limit is used up",
    433: "the pay-as-you-go limit is used up",
}


class SearchInput(BaseModel):
    query: str = Field(description="What to search for")

    @model_validator(mode="before")
    @classmethod
    def _accept_queries(cls, args: object) -> object:
        """Models often send "queries", sometimes as a list, instead of "query". Accept it."""
        if isinstance(args, dict) and "query" not in args and "queries" in args:
            queries = args["queries"]
            if isinstance(queries, list):  # the search engines take one query
                queries = next((q for q in queries if isinstance(q, str) and q.strip()), "")
            args = {**args, "query": queries}
        return args


@tool(response_format="content_and_artifact", args_schema=SearchInput)
def web_search(query: str) -> tuple[str, list[dict[str, str]]]:
    """Search the web and return titles, URLs and short text snippets.

    Use a short, specific query, and include the year when the question is about recent events.
    """
    # The second value is kept with the tool result for app/sources.py, but not sent to the model.
    results = _search_engines(query) or _search_tavily(query)
    if results:
        return _format("Web results", results), results

    logger.warning("web search returned nothing usable; trying Wikipedia")
    results = _search_wikipedia(query)
    if results:
        heading = "Web search was unavailable. Wikipedia results, possibly not current"
        return _format(heading, results), results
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


def _search_tavily(query: str) -> list[dict[str, str]]:
    key = get_settings().tavily_api_key
    if key is None:
        return []
    request = {"query": query, "max_results": MAX_RESULTS}
    if not re.sub(r"site:\S+", "", query).strip():  # Tavily rejects a query that only names sites
        sites = re.findall(r"site:(?:https?://)?([^\s/]+)", query)
        request |= {"query": " ".join(sites), "include_domains": sites}
    try:
        response = httpx.post(
            TAVILY_API,
            json=request,
            headers={"Authorization": f"Bearer {key.get_secret_value()}"},
            timeout=TIMEOUT_SECONDS,
        )
        response.raise_for_status()
        results = response.json()["results"]
    except httpx.HTTPStatusError as exc:
        status = exc.response.status_code
        reason = _TAVILY_ERRORS.get(status, f"it returned error {status}")
        logger.warning("Tavily search failed: %s.", reason)
        return []
    except (httpx.HTTPError, ValueError, KeyError) as exc:
        logger.warning("Tavily search failed: %s.", type(exc).__name__)
        return []
    return [{"title": r["title"], "href": r["url"], "body": r["content"][:MAX_SNIPPET_CHARS]} for r in results]


def _search_wikipedia(query: str) -> list[dict[str, str]]:
    params = {
        "action": "query",
        "format": "json",
        "formatversion": 2,
        "generator": "search",
        "gsrsearch": query,
        "gsrlimit": 3,
        "prop": "extracts|info",
        "inprop": "url",
        "exintro": 1,
        "explaintext": 1,
        "exchars": 1000,
    }
    try:
        response = httpx.get(WIKIPEDIA_API, params=params, headers={"User-Agent": USER_AGENT}, timeout=TIMEOUT_SECONDS)
        response.raise_for_status()
        pages = response.json().get("query", {}).get("pages", [])
    except (httpx.HTTPError, ValueError) as exc:
        logger.warning("Wikipedia search failed: %s", exc)
        return []
    return [
        {"title": p["title"], "href": p["fullurl"], "body": p.get("extract", "")}
        for p in sorted(pages, key=lambda page: page["index"])
    ]


def _format(heading: str, results: list[dict[str, str]]) -> str:
    # Not numbered: models then cite "[1]", which means nothing to the user, instead of the URL.
    items = (f"Title: {r['title']}\nURL: {r['href']}\n{r['body']}" for r in results)
    return f"{heading}:\n\n" + "\n\n".join(items)
