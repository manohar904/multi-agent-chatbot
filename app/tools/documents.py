"""Tools for reading the files uploaded to the current conversation."""

from langchain_core.runnables import RunnableConfig
from langchain_core.tools import tool

from app.documents.store import Passage, get_document_store

MAX_READ_CHARS = 15_000  # about 4,000 tokens


@tool
def search_documents(query: str, config: RunnableConfig) -> str:
    """Find the passages of the uploaded documents that best match a question.

    Use words that are likely to appear in the document. Search again for each separate topic.
    """
    passages = get_document_store().search(_thread_id(config), query)
    if not passages:
        raise ValueError("no documents have been uploaded to this conversation")
    return _format(passages)


@tool
def read_document(
    file_name: str, config: RunnableConfig, first_page: int = 1, first_passage: int = 1
) -> str:
    """Read a document from start to end, for a summary or a question about the whole document.

    Use first_page to start at a page. Long documents are cut off. The result then says which
    first_passage to continue from.
    """
    store, thread_id = get_document_store(), _thread_id(config)
    names = [document.name for document in store.documents(thread_id)]
    if file_name not in names:
        raise ValueError(f"no such file. Uploaded files: {', '.join(names) or 'none'}")

    shown: list[Passage] = []
    size = 0
    # Passages are numbered because text files have no pages, and one page can exceed the limit.
    for number, passage in enumerate(store.passages(thread_id, file_name), start=1):
        if number < first_passage or (passage.page and passage.page < first_page):
            continue
        size += len(passage.text)
        if size > MAX_READ_CHARS:
            more = f"Continue with first_passage={number}."
            return f"{_format(shown)}\n\n(Cut off here: the document is longer. {more})"
        shown.append(passage)
    if not shown:
        raise ValueError(f"{file_name} has no text from page {first_page}, passage {first_passage}")
    return _format(shown)


def _thread_id(config: RunnableConfig) -> str:
    return config["configurable"]["thread_id"]


def _format(passages: list[Passage]) -> str:
    return "\n\n".join(f"[{passage.label}]\n{passage.text}" for passage in passages)
