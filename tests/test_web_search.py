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
    fake_engines(monkeypatch, [
        {"title": "Ad", "href": "/go/v1/abc", "body": "ad"},
        {"title": "Python", "href": "https://python.org", "body": "A language"},
    ])
    result = search()
    assert "[1] Python\nURL: https://python.org\nA language" in result
    assert "/go/v1" not in result


def test_uses_wikipedia_when_engines_are_blocked(monkeypatch) -> None:
    fake_engines(monkeypatch, DDGSException("No results found."))
    fake_wikipedia(monkeypatch, [
        {"title": "Second", "fullurl": "https://w/2", "extract": "b", "index": 2},
        {"title": "First", "fullurl": "https://w/1", "extract": "a", "index": 1},
    ])
    result = search()
    assert "Wikipedia" in result
    assert result.index("First") < result.index("Second")


def test_reports_failure_when_nothing_works(monkeypatch) -> None:
    fake_engines(monkeypatch, DDGSException("blocked"))
    fake_wikipedia(monkeypatch, None)
    with pytest.raises(ValueError, match="no results"):
        search()
