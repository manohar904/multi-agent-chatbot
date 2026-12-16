"""Helpers shared by the evaluations."""

import time
from collections.abc import Callable
from pathlib import Path
from typing import TypeVar

from pydantic import BaseModel

from app.llm import LLMUnavailableError

MAX_ATTEMPTS = 4
RETRY_WAIT_SECONDS = 35  # long enough for a per-minute rate limit to pass

T = TypeVar("T")
CaseT = TypeVar("CaseT", bound=BaseModel)


def read_cases(path: Path, case_type: type[CaseT]) -> list[CaseT]:
    """Read labelled cases, one JSON object per line."""
    lines = path.read_text(encoding="utf-8").splitlines()
    return [case_type.model_validate_json(line) for line in lines if line.strip()]


def with_retries(call: Callable[[], T], sleep: Callable[[float], None] = time.sleep) -> T:
    """Call the model, waiting and retrying while the provider is unavailable."""
    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            return call()
        except LLMUnavailableError:
            if attempt == MAX_ATTEMPTS:
                raise
            sleep(RETRY_WAIT_SECONDS)
    raise AssertionError("unreachable")
