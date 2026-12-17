"""Measures whether document search finds the right page. Runs locally, without an API key.

Run with: uv run python -m evals.retrieval
"""

import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import date
from pathlib import Path

from pydantic import BaseModel

from app.config import PROJECT_ROOT
from app.documents.embedder import LocalEmbedder
from app.documents.store import DocumentStore, Passage
from evals.common import read_cases

HERE = Path(__file__).parent
CASES_FILE = HERE / "retrieval_cases.jsonl"
FILES = HERE / "files"
REPORT_FILE = HERE / "retrieval_results.md"
LIMIT = 5  # the number of passages the agent receives

THREAD = "evaluation"


class Case(BaseModel):
    """A question and the place that answers it."""

    question: str
    document: str
    page: int | None = None
    contains: str  # text that the right passage must include


@dataclass(frozen=True)
class Score:
    """How one search method did."""

    method: str
    ranks: list[int | None]  # position of the right passage, or None if it wasn't returned

    def found_within(self, limit: int) -> int:
        """Count the questions whose answer was in the first `limit` passages."""
        return sum(rank is not None and rank <= limit for rank in self.ranks)

    @property
    def mean_reciprocal_rank(self) -> float:
        """1.0 means that the right passage always came first."""
        return sum(1 / rank for rank in self.ranks if rank) / len(self.ranks)


def rank_of_answer(case: Case, passages: Sequence[Passage]) -> int | None:
    """Return the position of the first passage that answers the question."""
    for rank, passage in enumerate(passages, start=1):
        right_place = (passage.document, passage.page) == (case.document, case.page)
        if right_place and case.contains in " ".join(passage.text.split()):
            return rank
    return None


def evaluate(store: DocumentStore, cases: Sequence[Case]) -> list[Score]:
    """Run every question through each search method."""
    methods: dict[str, Callable[[str], list[Passage]]] = {
        "Meaning (vectors)": lambda q: store.load(store.rank_by_meaning(THREAD, q)[:LIMIT]),
        "Keywords (BM25)": lambda q: store.load(store.rank_by_words(THREAD, q)[:LIMIT]),
        "Hybrid (used by the app)": lambda q: store.search(THREAD, q, LIMIT),
    }
    return [
        Score(name, [rank_of_answer(case, search(case.question)) for case in cases]) for name, search in methods.items()
    ]


def build_report(scores: Sequence[Score], cases: Sequence[Case], chunk_count: int) -> str:
    """Return the results as Markdown."""
    total = len(cases)
    lines = [
        "# Retrieval evaluation",
        "",
        (
            f"{total} questions about {len(list(FILES.iterdir()))} documents ({chunk_count} chunks). "
            f"Date: {date.today().isoformat()}."
        ),
        "",
        f"| Search method | Right passage first | In the top 3 | In the top {LIMIT} | Mean reciprocal rank |",
        "|---|---|---|---|---|",
    ]
    for s in scores:
        counts = " | ".join(f"{s.found_within(n)} of {total}" for n in (1, 3, LIMIT))
        lines.append(f"| {s.method} | {counts} | {s.mean_reciprocal_rank:.2f} |")
    lines += ["", f"## Not found by hybrid search in the top {LIMIT}", ""]
    missed = [c.question for c, rank in zip(cases, scores[-1].ranks, strict=True) if rank is None]
    return "\n".join([*lines, *([f"- {q}" for q in missed] or ["None."])]) + "\n"


def main() -> int:
    """Index the sample files, score each method, and write the report."""
    sys.stdout.reconfigure(encoding="utf-8")
    store = DocumentStore(LocalEmbedder(PROJECT_ROOT / "data" / "models"))
    files = sorted(FILES.iterdir())
    for file in files:
        store.add(THREAD, file.name, file.read_bytes())
    chunk_count = sum(len(store.passages(THREAD, file.name)) for file in files)

    cases = read_cases(CASES_FILE, Case)
    report = build_report(evaluate(store, cases), cases, chunk_count)
    REPORT_FILE.write_text(report, encoding="utf-8", newline="\n")
    print(f"{report}\nSaved to {REPORT_FILE.relative_to(HERE.parent)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
