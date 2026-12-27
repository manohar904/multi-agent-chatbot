"""Counts the tokens of every model call made for one reply.

A reply can take several calls: the router, each round of tool calls, the final answer, and the
notes of a long summary. Wrap the graph call in `counting()`, and each successful call adds to the
count. The graph stores the total on the answer, so old turns can show it too.
"""

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar, copy_context
from dataclasses import dataclass, field
from threading import Lock
from typing import TypeVar

T = TypeVar("T")

METADATA_KEY = "tokens"  # where the graph stores a reply's count, in the answer's response_metadata


@dataclass
class Usage:
    input_tokens: int = 0
    output_tokens: int = 0
    calls: int = 0
    _lock: Lock = field(default_factory=Lock, repr=False, compare=False)

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens

    def add(self, input_tokens: int, output_tokens: int) -> None:
        with self._lock:  # summary notes are taken in parallel
            self.input_tokens += input_tokens
            self.output_tokens += output_tokens
            self.calls += 1

    def as_dict(self) -> dict[str, int]:
        return {"input": self.input_tokens, "output": self.output_tokens, "calls": self.calls}


# LangGraph runs each step in a copy of the caller's context, so every step sees the same Usage.
_current: ContextVar[Usage | None] = ContextVar("usage", default=None)


@contextmanager
def counting() -> Iterator[Usage]:
    """Count the tokens of the model calls made inside this block."""
    usage = Usage()
    reset = _current.set(usage)
    try:
        yield usage
    finally:
        _current.reset(reset)


def record(usage_metadata: dict | None) -> None:
    """Add one model call. Does nothing outside `counting()` or if the provider sent no counts."""
    usage = _current.get()
    if usage is not None and usage_metadata:
        usage.add(usage_metadata.get("input_tokens", 0), usage_metadata.get("output_tokens", 0))


def current() -> dict[str, int] | None:
    """Return the count so far, or None outside `counting()` or before any counted call."""
    usage = _current.get()
    return usage.as_dict() if usage is not None and usage.calls else None


def in_this_context(call: Callable[..., T]) -> Callable[..., T]:
    """Wrap a call to run in another thread with the caller's count. New threads start without it."""
    context = copy_context()
    # A context can be entered by one thread at a time, so each call gets its own copy.
    return lambda *args: context.copy().run(call, *args)
