import socket

import httpx
import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from app.agents.research_agent import research_agent
from app.agents.travel_agent import travel_agent
from app.sources import with_sources
from app.tools import read_page as module

PAGE = (
    """<html><head><title>Python  Releases</title><style>.x{}</style><script>var a = 1;</script></head>
<body><nav>Home | About | Jobs</nav>
<main><h1>Download</h1><p>The latest release is
Python 3.15.3.</p><table><tr><th>Version</th><th>Date</th></tr><tr><td>3.15.3</td><td>8 Dec</td></tr></table>
<p>"""
    + "More text. " * 30
    + """</p></main>
<footer>Copyright</footer></body></html>"""
)

ADDRESSES = {"example.org": "93.184.215.14", "localhost": "127.0.0.1", "router": "192.168.1.1"}


@pytest.fixture
def web(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Fake DNS and web servers. Returns the addresses that were requested."""
    requested: list[str] = []

    def getaddrinfo(host: str, port: int, **kwargs) -> list:
        if host not in ADDRESSES:
            raise socket.gaierror("not found")
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", (ADDRESSES[host], port))]

    def handler(request: httpx.Request) -> httpx.Response:
        requested.append(str(request.url))
        path = request.url.path
        if path == "/moved":
            return httpx.Response(301, headers={"location": "/page"})
        if path == "/to-local":
            return httpx.Response(302, headers={"location": "http://localhost:8501/"})
        if path == "/file.pdf":
            return httpx.Response(200, headers={"content-type": "application/pdf"}, content=b"%PDF")
        if path == "/long":
            return httpx.Response(200, headers={"content-type": "text/html"}, text="<p>" + "word " * 5000)
        if path == "/missing":
            return httpx.Response(404)
        return httpx.Response(200, headers={"content-type": "text/html; charset=utf-8"}, text=PAGE)

    real_client = httpx.Client
    monkeypatch.setattr(module.socket, "getaddrinfo", getaddrinfo)
    monkeypatch.setattr(module.httpx, "Client", lambda **kw: real_client(transport=httpx.MockTransport(handler), **kw))
    return requested


def read(url: str) -> ToolMessage:
    call = {"name": "read_page", "args": {"url": url}, "id": "1", "type": "tool_call"}
    return module.read_page.invoke(call)


def test_reads_the_main_text_without_menus_or_scripts(web) -> None:
    result = read("https://example.org/page")
    assert result.text.startswith("Title: Python Releases\nURL: https://example.org/page\n\nDownload\n")
    assert "The latest release is Python 3.15.3." in result.text
    assert "| Version | Date" in result.text and "| 3.15.3 | 8 Dec" in result.text
    for hidden in ("Home | About", "Copyright", "var a", ".x{}"):
        assert hidden not in result.text
    assert result.artifact[0]["href"] == "https://example.org/page"


def test_follows_redirects_and_reports_the_final_address(web) -> None:
    assert "URL: https://example.org/page" in read("https://example.org/moved").text


@pytest.mark.parametrize(
    ("url", "message"),
    [
        ("http://localhost:8501/", "not a public address"),
        ("http://router/admin", "not a public address"),
        ("https://example.org/to-local", "not a public address"),  # a redirect is checked too
        ("file:///etc/passwd", "not a web address"),
        ("example.org/page", "not a web address"),
        ("https://nowhere.invalid/", "was not found"),
        ("https://example.org/file.pdf", "is application/pdf, not a web page"),
        ("https://example.org/missing", "returned error 404"),
    ],
)
def test_refuses_what_it_should_not_or_cannot_read(web, url: str, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        module.read_page.func(url)
    assert not any("localhost" in r or "router" in r for r in web)  # never contacted


def test_a_long_page_is_cut_off(web) -> None:
    text = read("https://example.org/long").text
    assert text.endswith("(Cut off here: the page is longer.)")
    assert len(text) < module.MAX_PAGE_CHARS + 200


def test_a_page_read_counts_as_a_source(web) -> None:
    turn = [HumanMessage("latest python?"), read("https://example.org/page")]
    reply = with_sources(AIMessage("The latest release is Python 3.15.3."), turn)
    assert reply.text.endswith("- https://example.org/page")


def test_the_web_agents_can_read_pages() -> None:
    for agent in (research_agent, travel_agent):
        assert module.read_page in agent.tools


def test_words_split_by_tags_stay_whole() -> None:
    assert module._page_text("<p><b>Py</b>thon 3.15</p><p>Next</p>")[1] == "Python 3.15\nNext"
