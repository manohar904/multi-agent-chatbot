import httpx
import pytest
from ddgs.exceptions import DDGSException

from app.tools import web_search as module


def fake_engines(monkeypatch: pytest.MonkeyPatch, outcome: list | Exception) -> None:
    class FakeDDGS:
        def __init__(self, **kwargs) -> None: ...

        def text(self, query: str, **kwargs) -> list:
            if isinstance(outcome, Exception):
                raise outcome
            return outcome

    monkeypatch.setattr(module, "DDGS", FakeDDGS)


def fake_wikipedia(monkeypatch: pytest.MonkeyPatch, pages: list | None) -> None:
    def get(url: str, **kwargs) -> httpx.Response:
        if pages is None:
            raise httpx.ConnectError("offline")
        return httpx.Response(200, json={"query": {"pages": pages}}, request=httpx.Request("GET", url))

    monkeypatch.setattr(module.httpx, "get", get)


def search() -> str:
    return module.web_search.invoke({"query": "python"})


def test_formats_results_and_drops_redirect_links(monkeypatch) -> None:
    fake_engines(
        monkeypatch,
        [
            {"title": "Ad", "href": "/go/v1/abc", "body": "ad"},
            {"title": "Python", "href": "https://python.org", "body": "A language"},
        ],
    )
    result = search()
    assert "Title: Python\nURL: https://python.org\nA language" in result
    assert "/go/v1" not in result


def test_uses_wikipedia_when_engines_are_blocked(monkeypatch) -> None:
    fake_engines(monkeypatch, DDGSException("No results found."))
    fake_wikipedia(
        monkeypatch,
        [
            {"title": "Second", "fullurl": "https://w/2", "extract": "b", "index": 2},
            {"title": "First", "fullurl": "https://w/1", "extract": "a", "index": 1},
        ],
    )
    result = search()
    assert "Wikipedia" in result
    assert result.index("First") < result.index("Second")


def test_reports_failure_when_nothing_works(monkeypatch) -> None:
    fake_engines(monkeypatch, DDGSException("blocked"))
    fake_wikipedia(monkeypatch, None)
    with pytest.raises(ValueError, match="no results"):
        search()


def fake_tavily(monkeypatch: pytest.MonkeyPatch, outcome: httpx.Response | Exception) -> list[dict]:
    """Set a key, answer Tavily requests with `outcome`, and return the list of requests made."""
    requests = []

    def post(url: str, **kwargs) -> httpx.Response:
        requests.append({"url": url, **kwargs})
        if isinstance(outcome, Exception):
            raise outcome
        outcome.request = httpx.Request("POST", url)
        return outcome

    monkeypatch.setenv("TAVILY_API_KEY", "tvly-secret")
    monkeypatch.setattr(module.httpx, "post", post)
    return requests


def test_tavily_is_used_when_engines_are_blocked(monkeypatch) -> None:
    fake_engines(monkeypatch, DDGSException("blocked"))
    found = {"title": "Python", "url": "https://python.org", "content": "x" * 5000, "score": 0.9}
    requests = fake_tavily(monkeypatch, httpx.Response(200, json={"results": [found]}))
    result = module.web_search.invoke(
        {"type": "tool_call", "id": "1", "name": "web_search", "args": {"query": "python"}}
    )
    assert "Title: Python\nURL: https://python.org\nxxx" in result.text
    assert len(result.text) < 1200  # long snippets are cut
    assert [page["href"] for page in result.artifact] == ["https://python.org"]
    [request] = requests
    assert request["json"]["query"] == "python"
    assert request["headers"] == {"Authorization": "Bearer tvly-secret"}


@pytest.mark.parametrize(
    ("outcome", "reason"),
    [
        (httpx.Response(401), "Check TAVILY_API_KEY"),
        (httpx.Response(432), "limit is used up"),
        (httpx.Response(500), "error 500"),
        (httpx.Response(200, text="not json"), "JSONDecodeError"),
        (httpx.Response(200, json={}), "KeyError"),
        (httpx.ConnectTimeout("slow"), "ConnectTimeout"),
    ],
)
def test_wikipedia_takes_over_when_tavily_fails_too(monkeypatch, caplog, outcome, reason: str) -> None:
    fake_engines(monkeypatch, DDGSException("blocked"))
    fake_tavily(monkeypatch, outcome)
    fake_wikipedia(monkeypatch, [{"title": "W", "fullurl": "https://w", "extract": "a", "index": 1}])
    assert "https://w" in search()
    assert reason in caplog.text
    assert "tvly-secret" not in caplog.text


def test_tavily_is_not_called_when_the_engines_work(monkeypatch) -> None:
    requests = fake_tavily(monkeypatch, AssertionError("should not be called"))
    fake_engines(monkeypatch, [{"title": "Free", "href": "https://free", "body": "b"}])
    assert "https://free" in search()
    assert requests == []


def test_tavily_is_not_called_without_a_key(monkeypatch) -> None:
    requests = fake_tavily(monkeypatch, AssertionError("should not be called"))
    monkeypatch.delenv("TAVILY_API_KEY")
    fake_engines(monkeypatch, DDGSException("blocked"))
    fake_wikipedia(monkeypatch, [{"title": "W", "fullurl": "https://w", "extract": "a", "index": 1}])
    assert "https://w" in search()
    assert requests == []


@pytest.mark.parametrize(
    ("query", "sent", "sites"),
    [
        ("site:python.org/downloads/", "python.org", ["python.org"]),
        ("site:python.org latest release", "site:python.org latest release", None),
    ],
)
def test_a_query_that_only_names_a_site_searches_that_site(
    monkeypatch, query: str, sent: str, sites: list[str] | None
) -> None:
    fake_engines(monkeypatch, DDGSException("blocked"))
    found = {"title": "T", "url": "https://x", "content": "c"}
    requests = fake_tavily(monkeypatch, httpx.Response(200, json={"results": [found]}))
    module.web_search.invoke({"query": query})
    [request] = requests
    assert request["json"]["query"] == sent
    assert request["json"].get("include_domains") == sites


@pytest.mark.parametrize("args", [{"queries": "python"}, {"queries": ["", "python", "rust"]}])
def test_queries_is_accepted_as_another_name_for_query(monkeypatch, args: dict) -> None:
    searched: list[str] = []

    class FakeDDGS:
        def __init__(self, **kwargs) -> None: ...

        def text(self, query: str, **kwargs) -> list:
            searched.append(query)
            return [{"title": "Python", "href": "https://python.org", "body": "A language"}]

    monkeypatch.setattr(module, "DDGS", FakeDDGS)
    assert "https://python.org" in module.web_search.invoke(args)
    assert searched == ["python"]


def test_the_model_is_shown_only_query() -> None:
    assert list(module.web_search.tool_call_schema.model_json_schema()["properties"]) == ["query"]
