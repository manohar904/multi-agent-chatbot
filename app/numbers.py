"""Flags numbers in a document answer that appear in none of the uploaded files.

Models sometimes invent figures, especially in summaries written from notes. A number in the
answer that the files don't contain is either invented or worked out, so the user should check it.
"""

import re
from collections.abc import Sequence

from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, ToolMessage

from app.documents.store import get_document_store

DOCUMENT_TOOLS = frozenset({"search_documents", "read_document", "summarize_document"})
NOTE = "Not in the uploaded files: {numbers}. These may be worked out from the files, or wrong, so check them."
MAX_LISTED = 5

_NUMBER = re.compile(r"\d+(?:[.,]\d+)*")
_CITATION = re.compile(r"\[[^\]]*\]")  # "[contract.pdf, p. 3]": page numbers aren't in the text
_LIST_MARKER = re.compile(r"^\s*\d+[.)]\s", re.MULTILINE)  # "1. " at the start of a numbered list


def with_number_check(
    reply: AIMessage, turn: Sequence[AnyMessage], thread_id: str | None, files: Sequence[str]
) -> AIMessage:
    """Add a note naming the numbers in the final answer that no uploaded file contains."""
    used_documents = any(isinstance(m, ToolMessage) and m.name in DOCUMENT_TOOLS for m in turn)
    if reply.tool_calls or not thread_id or not files or not used_documents:
        return reply
    store = get_document_store()
    known = " ".join(p.text for name in files for p in store.passages(thread_id, name))
    known += " " + " ".join(m.text for m in turn if isinstance(m, HumanMessage))
    missing = unfound_numbers(reply.text, known, files)
    if not missing:
        return reply
    listed = ", ".join(missing[:MAX_LISTED]) + (", …" if len(missing) > MAX_LISTED else "")
    return reply.model_copy(update={"content": f"{reply.text}\n\n{NOTE.format(numbers=listed)}"})


def unfound_numbers(answer: str, known: str, files: Sequence[str] = ()) -> list[str]:
    """Return the numbers in the answer that the known text doesn't contain, in order."""
    for name in files:  # "report2024.pdf" shouldn't count as the number 2024
        answer = answer.replace(name, " ")
    answer = _LIST_MARKER.sub(" ", _CITATION.sub(" ", answer))
    present = {_normal(n) for n in _NUMBER.findall(known)}
    missing: dict[str, None] = {}
    for number in _NUMBER.findall(answer):
        if _normal(number) not in present:
            missing.setdefault(number.rstrip(".,"))
    return list(missing)


def _normal(number: str) -> str:
    """Write a number one way: "12,500.00" and "12500" match, and so do "03" and "3"."""
    number = number.rstrip(".,").replace(",", "")
    if "." in number:
        number = number.rstrip("0").rstrip(".")
    return number.lstrip("0") or "0"
