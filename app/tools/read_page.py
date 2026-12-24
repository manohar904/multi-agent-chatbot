"""Reads one web page, for facts that search snippets cut short, such as an official release list.

The model chooses the address, often from search results, which are untrusted. So only public
addresses are read: never this computer or its network, where a page could reach the web app or
other local services. Each redirect is checked the same way.
"""

import ipaddress
import re
import socket
from html.parser import HTMLParser
from urllib.parse import urljoin, urlsplit

import httpx
from langchain_core.tools import tool

from app.tools.web_search import TIMEOUT_SECONDS, USER_AGENT

MAX_PAGE_CHARS = 12_000  # about 3,000 tokens: enough for the top of a release or rules page
MAX_DOWNLOAD_BYTES = 3_000_000
MAX_REDIRECTS = 5
READABLE_TYPES = ("text/html", "application/xhtml+xml", "text/plain")
MIN_MAIN_CHARS = 200  # a <main> with less than this is probably not the page's content

# Text in these is never shown on the page, or is menus and footers that repeat on every page.
_HIDDEN = frozenset({"script", "style", "noscript", "template", "svg", "iframe", "nav", "footer"})
_BLOCKS = frozenset(
    [
        "address",
        "article",
        "aside",
        "blockquote",
        "br",
        "dd",
        "div",
        "dl",
        "dt",
        "figcaption",
        "form",
        "h1",
        "h2",
        "h3",
        "h4",
        "h5",
        "h6",
        "header",
        "hr",
        "li",
        "main",
        "ol",
        "p",
        "pre",
        "section",
        "table",
        "tr",
        "ul",
    ]
)


@tool(response_format="content_and_artifact")
def read_page(url: str) -> tuple[str, list[dict[str, str]]]:
    """Read the text of one web page, such as an official downloads, release or rules page.

    Use it when search snippets are too short or out of date, or when the user gives a link.
    Long pages are cut off after about 12,000 characters.
    """
    final_url, html = _download(url)
    title, text = _page_text(html)
    if not text:
        raise ValueError(f"{final_url} has no readable text; it may need JavaScript")
    if len(text) > MAX_PAGE_CHARS:
        text = text[:MAX_PAGE_CHARS] + "\n\n(Cut off here: the page is longer.)"
    content = f"Title: {title}\nURL: {final_url}\n\n{text}"
    # The same shape as web_search results, so app/sources.py treats the page as a source.
    return content, [{"title": title, "href": final_url, "body": text}]


def _download(url: str) -> tuple[str, str]:
    """Return the final address and text of a page, following redirects to public addresses."""
    headers = {"User-Agent": USER_AGENT, "Accept": "text/html,text/plain;q=0.9"}
    with httpx.Client(timeout=TIMEOUT_SECONDS, follow_redirects=False, headers=headers) as client:
        for _ in range(MAX_REDIRECTS + 1):
            _check_address(url)
            try:
                with client.stream("GET", url) as response:
                    if response.is_redirect and "location" in response.headers:
                        url = urljoin(url, response.headers["location"])
                        continue
                    if response.status_code >= 400:
                        raise ValueError(f"{url} returned error {response.status_code}")
                    kind = response.headers.get("content-type", "").split(";")[0].strip().lower()
                    if kind and kind not in READABLE_TYPES:
                        raise ValueError(f"{url} is {kind}, not a web page")
                    data = b""
                    for chunk in response.iter_bytes():
                        data += chunk
                        if len(data) > MAX_DOWNLOAD_BYTES:
                            break  # the start of a huge page is still useful
                    return url, data.decode(response.encoding or "utf-8", errors="replace")
            except httpx.HTTPError as exc:
                raise ValueError(f"{url} could not be read: {type(exc).__name__}") from exc
    raise ValueError(f"{url} redirects too many times")


def _check_address(url: str) -> None:
    """Refuse anything but http(s) to a public internet address."""
    parts = urlsplit(url)
    if parts.scheme not in ("http", "https") or not parts.hostname:
        raise ValueError(f"{url} is not a web address; give a full http or https URL")
    try:
        found = socket.getaddrinfo(parts.hostname, parts.port or 443, proto=socket.IPPROTO_TCP)
    except (socket.gaierror, UnicodeError) as exc:
        raise ValueError(f"{parts.hostname} was not found") from exc
    for *_, address in found:
        ip = ipaddress.ip_address(address[0].split("%")[0])
        # Checked again just before connecting would be safer still (DNS can change), but this
        # stops a page from naming localhost, a private network or a cloud metadata address.
        if not ip.is_global:
            raise ValueError(f"{parts.hostname} is not a public address, so it can't be read")


def _page_text(html: str) -> tuple[str, str]:
    """Return the title and visible text of a page, one line per paragraph, heading or row."""
    parser = _TextParser()
    parser.feed(html)
    parser.close()
    main = _tidy(parser.main_parts)
    # Most sites mark their content with <main>. Without it, menus and lists of languages come first.
    text = main if len(main) >= MIN_MAIN_CHARS else _tidy(parser.parts)
    return " ".join(parser.title.split()), text


def _tidy(parts: list[str]) -> str:
    lines = (" ".join(line.split()) for line in "".join(parts).splitlines())
    return "\n".join(line for line in lines if line)


class _TextParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        self.main_parts: list[str] = []  # the text inside <main>
        self.title = ""
        self._main = 0
        self._hidden = 0
        self._in_title = False

    def handle_starttag(self, tag: str, attrs: list) -> None:
        if tag == "title":
            self._in_title = True
        elif tag == "main":
            self._main += 1
        elif tag in _HIDDEN:
            self._hidden += 1
        elif tag in _BLOCKS:
            self._add("\n")
        elif tag in ("td", "th"):
            self._add(" | ")

    def handle_endtag(self, tag: str) -> None:
        if tag == "title":
            self._in_title = False
        elif tag == "main":
            self._main = max(0, self._main - 1)
        elif tag in _HIDDEN:
            self._hidden = max(0, self._hidden - 1)
        elif tag in _BLOCKS:
            self._add("\n")

    def handle_data(self, data: str) -> None:
        if self._in_title:
            self.title += data
        elif not self._hidden:
            self._add(re.sub(r"\s+", " ", data))  # line breaks in the HTML source are spaces on screen

    def _add(self, text: str) -> None:
        self.parts.append(text)
        if self._main:
            self.main_parts.append(text)
