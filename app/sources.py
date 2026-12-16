"""Makes sure that answers based on a web search show where they came from."""

from collections.abc import Sequence

from langchain_core.messages import AIMessage, AnyMessage, ToolMessage

MAX_LINKS = 3


def searched_urls(turn: Sequence[AnyMessage]) -> list[str]:
    """Return the pages found by this turn's searches, without duplicates."""
    found = (m.artifact for m in turn if isinstance(m, ToolMessage) and m.name == "web_search")
    return list(dict.fromkeys(url for urls in found for url in urls or []))


def with_sources(reply: AIMessage, turn: Sequence[AnyMessage]) -> AIMessage:
    """Add the search results' links if the model's final answer doesn't cite any of them."""
    urls = searched_urls(turn)
    if reply.tool_calls or not urls or any(url in reply.text for url in urls):
        return reply
    links = "\n".join(f"- {url}" for url in urls[:MAX_LINKS])
    # The model didn't say which pages it used, so the heading doesn't claim to know.
    text = f"{reply.text}\n\nPages found by the search:\n{links}"
    return reply.model_copy(update={"content": text})
