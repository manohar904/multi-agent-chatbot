"""Checks whole answers from the real chatbot: the facts, the agent, the tool and the sources.

Run with: uv run python -m evals.answers
"""

import argparse
import logging
import re
import statistics
import sys
import time
import uuid
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import httpx
from langchain_core.messages import AnyMessage, HumanMessage, ToolMessage
from langgraph.checkpoint.memory import MemorySaver
from langgraph.errors import GraphRecursionError
from langgraph.graph.state import CompiledStateGraph
from pydantic import BaseModel, ValidationError

from app.agents.router import Route
from app.chat import thread_config
from app.config import MemoryBackend, get_settings
from app.documents.store import get_document_store
from app.graph import build_graph
from app.history import current_turn
from app.llm import LLMConfigError, LLMUnavailableError, get_backup_llm, get_llm
from app.sources import cites_any, searched_pages
from evals.common import read_cases, with_retries
from evals.current import current_series, first_series

HERE = Path(__file__).parent
CASES_FILE = HERE / "answer_cases.jsonl"
REPORT_FILE = HERE / "answer_results.md"


class Case(BaseModel):
    """A question with the checks its answer must pass."""

    question: str
    agent: Route
    must_match: list[str] = []  # regular expressions, all required
    latest: str | None = None  # a product in evals/current.py whose current version is the answer
    tool: str | None = None
    before: list[str] = []  # earlier messages to send first
    files: list[str] = []  # documents from evals/files to upload first


@dataclass(frozen=True)
class Result:
    """The outcome of one case. `problems` is empty if every check passed."""

    case: Case
    problems: list[str]
    answer: str
    seconds: float | None  # None if the provider never answered


def check(case: Case, agent: str, turn: Sequence[AnyMessage], current: Mapping[str, str] | None = None) -> list[str]:
    """Return what is wrong with an answer. `current` holds the official current versions."""
    answer = turn[-1].text
    plain = re.sub(r"(?<=\d),(?=\d)", "", answer)  # 12,597 -> 12597
    problems = [f"missing: {p}" for p in case.must_match if not re.search(p, plain, re.IGNORECASE)]
    if case.latest:
        expected, given = (current or {})[case.latest], first_series(case.latest, answer)
        if given != expected:
            problems.append(f"out of date: says {given}, current is {expected}")
    if agent != case.agent:
        problems.append(f"wrong agent: {agent}")
    used = {m.name for m in turn if isinstance(m, ToolMessage) and m.status != "error"}
    if case.tool and case.tool not in used:
        problems.append(f"{case.tool} was not used successfully")
    pages = searched_pages(turn)
    if pages and not cites_any(answer, list(pages)):
        problems.append("no source link")
    return problems


def run_case(
    graph: CompiledStateGraph,
    case: Case,
    sleep: Callable[[float], None] = time.sleep,
    current: Mapping[str, str] | None = None,
) -> Result:
    """Ask the question in a new conversation and check the answer."""
    thread_id = uuid.uuid4().hex
    config = thread_config(thread_id)
    for name in case.files:
        get_document_store().add(thread_id, name, (HERE / "files" / name).read_bytes())
    started = 0.0

    def ask(text: str) -> dict:
        nonlocal started
        started = time.perf_counter()  # time only the attempt that succeeds
        return graph.invoke({"messages": [HumanMessage(text)]}, config)

    try:
        for text in case.before:
            with_retries(lambda text=text: ask(text), sleep)
        state = with_retries(lambda: ask(case.question), sleep)
    except LLMUnavailableError as exc:
        return Result(case, [f"no answer: {exc}"], "", None)
    except GraphRecursionError:
        return Result(case, ["no answer: too many steps without an answer"], "", None)
    seconds = time.perf_counter() - started
    turn = current_turn(state["messages"])
    return Result(case, check(case, state["agent"], turn, current), turn[-1].text, seconds)


def build_report(results: Sequence[Result], model: str) -> str:
    """Return the results as Markdown."""
    passed = sum(not r.problems for r in results)
    times = [r.seconds for r in results if r.seconds is not None]
    typical = f"{statistics.median(times):.1f} s" if times else "unknown"
    lines = [
        "# Answer evaluation",
        "",
        f"**{passed} of {len(results)}** answers passed every check.",
        "",
        f"Model: `{model}`. Date: {date.today().isoformat()}. Median reply time: {typical}.",
        "",
        "| Question | Agent | Seconds | Result |",
        "|---|---|---|---|",
    ]
    for r in results:
        seconds = f"{r.seconds:.1f}" if r.seconds is not None else "-"
        outcome = "; ".join(r.problems).replace("|", "\\|") or "Passed"
        lines.append(f"| {r.case.question} | {r.case.agent} | {seconds} | {outcome} |")
    return "\n".join(lines) + "\n"


def main() -> int:
    """Run every case, write the report, and return a process exit code."""
    parser = argparse.ArgumentParser(description="Evaluate the chatbot's answers with the real model.")
    parser.add_argument("--delay", type=float, default=8, help="seconds between questions (default: 8)")
    parser.add_argument("--agent", type=Route, help="only run this agent's questions; no report is saved")
    args = parser.parse_args()

    sys.stdout.reconfigure(encoding="utf-8")
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    try:
        settings = get_settings()
        settings.memory_backend = MemoryBackend.MEMORY  # keep the sample files out of the user's data
        llm = get_llm(settings)
        graph = build_graph(llm, MemorySaver(), get_backup_llm(settings))
    except (ValidationError, LLMConfigError) as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return 1

    results: list[Result] = []
    cases = read_cases(CASES_FILE, Case)
    if args.agent:
        cases = [case for case in cases if case.agent == args.agent]
    try:
        current = {case.latest: current_series(case.latest) for case in cases if case.latest}
    except httpx.HTTPError as exc:
        print(f"Can't look up the current versions: {exc}", file=sys.stderr)
        return 1
    for number, case in enumerate(cases, start=1):
        result = run_case(graph, case, current=current)
        results.append(result)
        print(f"[{number}/{len(cases)}] {'FAIL' if result.problems else 'PASS'} {case.question}", flush=True)
        if result.problems:
            print(f"    {result.problems}\n    answer: {result.answer[:400]!r}", flush=True)
        time.sleep(args.delay)

    model = getattr(llm, "model", None) or getattr(llm, "model_name", None) or "unknown"
    report = build_report(results, f"{settings.llm_provider}: {model}")
    print(f"\n{report}")
    if not args.agent:
        REPORT_FILE.write_text(report, encoding="utf-8", newline="\n")
        print(f"Saved to {REPORT_FILE.relative_to(HERE.parent)}")
    return 1 if any(r.problems for r in results) else 0


if __name__ == "__main__":
    raise SystemExit(main())
