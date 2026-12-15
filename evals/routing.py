"""Measures how often the router chooses the right agent, using the real model.

Run with: uv run python -m evals.routing
"""

import argparse
import logging
import sys
import time
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Literal

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, AnyMessage, HumanMessage
from pydantic import BaseModel, ValidationError

from app.agents.router import Route, route
from app.config import get_settings
from app.llm import LLMConfigError, LLMUnavailableError, get_llm

HERE = Path(__file__).parent
CASES_FILE = HERE / "routing_cases.jsonl"
REPORT_FILE = HERE / "routing_results.md"

MAX_ATTEMPTS = 4
RETRY_WAIT_SECONDS = 35  # long enough for a per-minute rate limit to pass


class PastMessage(BaseModel):
    """An earlier message in the conversation."""

    role: Literal["user", "assistant"]
    content: str


class Case(BaseModel):
    """A message with the agent that should answer it."""

    text: str
    expected: Route
    kind: Literal["clear", "tricky", "follow-up"]
    history: list[PastMessage] = []

    def messages(self) -> list[AnyMessage]:
        """Return the conversation as the router would receive it."""
        past = [(HumanMessage if m.role == "user" else AIMessage)(m.content) for m in self.history]
        return [*past, HumanMessage(self.text)]


@dataclass(frozen=True)
class Result:
    """What the router did. `actual` is None if the provider never answered."""

    case: Case
    actual: str | None
    reason: str

    @property
    def correct(self) -> bool:
        """True if the router chose the expected agent."""
        return self.actual == self.case.expected


def load_cases(path: Path = CASES_FILE) -> list[Case]:
    """Read the labelled messages, one JSON object per line."""
    lines = path.read_text(encoding="utf-8").splitlines()
    return [Case.model_validate_json(line) for line in lines if line.strip()]


def run_case(llm: BaseChatModel, case: Case, sleep: Callable[[float], None] = time.sleep) -> Result:
    """Route one message, waiting and retrying if the provider is unavailable."""
    error = ""
    for attempt in range(MAX_ATTEMPTS):
        if attempt:
            sleep(RETRY_WAIT_SECONDS)
        try:
            decision = route(llm, case.messages())
        except LLMUnavailableError as exc:
            error = str(exc)
            continue
        return Result(case, decision.agent.value, decision.reason)
    return Result(case, None, error)


def accuracy(results: Sequence[Result]) -> float:
    """Return the share of answered cases that were routed correctly."""
    answered = [r for r in results if r.actual is not None]
    return sum(r.correct for r in answered) / len(answered) if answered else 0.0


def build_report(results: Sequence[Result], model: str) -> str:
    """Return the results as Markdown."""
    answered = [r for r in results if r.actual is not None]
    correct = sum(r.correct for r in answered)
    lines = [
        "# Routing evaluation",
        "",
        f"**{accuracy(results):.1%}** correct ({correct} of {len(answered)} messages)",
        "",
        f"Model: `{model}`. Date: {date.today().isoformat()}. Not answered: {len(results) - len(answered)}.",
        "",
        *_table("Kind of message", answered, lambda r: r.case.kind),
        *_table("Expected agent", answered, lambda r: r.case.expected.value),
        "## Mistakes",
        "",
    ]
    mistakes = [r for r in answered if not r.correct]
    for r in mistakes:
        lines.append(f'- "{r.case.text}": expected {r.case.expected}, got {r.actual}. {r.reason}')
    return "\n".join(lines if mistakes else [*lines, "None."]) + "\n"


def _table(heading: str, results: Sequence[Result], key: Callable[[Result], str]) -> list[str]:
    total = Counter(key(r) for r in results)
    correct = Counter(key(r) for r in results if r.correct)
    rows = [f"| {name} | {correct[name]} of {count} |" for name, count in total.items()]
    return [f"| {heading} | Correct |", "|---|---|", *rows, ""]


def main() -> int:
    """Run every case, write the report, and return a process exit code."""
    parser = argparse.ArgumentParser(description="Evaluate the router with the real model.")
    parser.add_argument("--delay", type=float, default=4, help="seconds between messages (default: 4)")
    parser.add_argument("--min-accuracy", type=float, default=0.9, help="fail below this (default: 0.9)")
    args = parser.parse_args()

    sys.stdout.reconfigure(encoding="utf-8")
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    try:
        llm = get_llm(get_settings())
    except (ValidationError, LLMConfigError) as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return 1

    cases = load_cases()
    results: list[Result] = []
    for number, case in enumerate(cases, start=1):
        result = run_case(llm, case)
        results.append(result)
        status = "ERROR" if result.actual is None else "PASS" if result.correct else "FAIL"
        print(f"[{number}/{len(cases)}] {status} {case.expected} <- {case.text[:70]}", flush=True)
        if not result.correct:
            print(f"    got {result.actual}: {result.reason}", flush=True)
        time.sleep(args.delay)

    settings = get_settings()
    model = getattr(llm, "model", None) or getattr(llm, "model_name", None) or "unknown"
    report = build_report(results, f"{settings.llm_provider}: {model}")
    REPORT_FILE.write_text(report, encoding="utf-8", newline="\n")
    print(f"\n{report}\nSaved to {REPORT_FILE.relative_to(HERE.parent)}")

    unanswered = any(r.actual is None for r in results)
    return 1 if unanswered or accuracy(results) < args.min_accuracy else 0


if __name__ == "__main__":
    raise SystemExit(main())
