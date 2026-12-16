"""Looks up current versions on the official sites, so the evaluation never goes out of date."""

import re
from collections.abc import Callable
from dataclasses import dataclass

import httpx

PYTHON_API = "https://www.python.org/api/v2/downloads/release/?is_published=true&pre_release=false&version=3"
NODE_API = "https://nodejs.org/dist/index.json"


@dataclass(frozen=True)
class Product:
    """Where to find a product's current release series, and how answers mention a series."""

    url: str
    find_series: Callable[[list[dict]], str]
    mention: str  # a regular expression whose group is the series, such as "3.15"


PRODUCTS = {
    "python": Product(
        PYTHON_API,
        lambda releases: re.search(r"3\.\d+", next(r["name"] for r in releases if r["is_latest"]))[0],
        r"\b(3\.\d+)",
    ),
    "node": Product(
        NODE_API,  # newest first
        lambda releases: re.search(r"\d+", next(r["version"] for r in releases if r["lts"]))[0],
        r"(?:\bv|node(?:\.js)?[\s*]+(?:v|version )?)(\d+)",
    ),
}


def current_series(product: str) -> str:
    """Return the current stable series, such as "3.15". Patch releases change too often to check."""
    response = httpx.get(PRODUCTS[product].url, timeout=30, follow_redirects=True)
    response.raise_for_status()
    return PRODUCTS[product].find_series(response.json())


def first_series(product: str, answer: str) -> str | None:
    """Return the first series an answer mentions, which is the one it presents as the latest."""
    found = re.search(PRODUCTS[product].mention, answer, re.IGNORECASE)
    return found[1] if found else None
