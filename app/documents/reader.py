"""Extracts text from uploaded files and cuts it into chunks for searching."""

from dataclasses import dataclass
from io import BytesIO
from pathlib import PurePath

from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader

SUPPORTED_TYPES = ("pdf", "txt", "md")
MAX_FILE_MB = 10
MAX_PAGES = 300

# About 250 tokens each, well inside the embedding model's 512-token limit.
_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)


class DocumentError(Exception):
    """The file can't be used. The message is safe to show to the user."""


@dataclass(frozen=True)
class Chunk:
    """A piece of a document. `page` is None for files without pages."""

    text: str
    page: int | None


def read_chunks(name: str, data: bytes) -> list[Chunk]:
    """Read a file and split it. Chunks never cross a page, so each has an exact page number."""
    if len(data) > MAX_FILE_MB * 1024 * 1024:
        raise DocumentError(f"{name} is larger than {MAX_FILE_MB} MB.")
    file_type = PurePath(name).suffix.lower().lstrip(".")
    if file_type not in SUPPORTED_TYPES:
        raise DocumentError(f"{name} can't be read. Use one of: {', '.join(SUPPORTED_TYPES)}.")

    pages = _read_pdf(name, data) if file_type == "pdf" else [(None, _decode(name, data))]
    chunks = [Chunk(text, page) for page, content in pages for text in _splitter.split_text(content)]
    if not chunks:
        raise DocumentError(f"{name} has no readable text. Scanned documents aren't supported.")
    return chunks


def _read_pdf(name: str, data: bytes) -> list[tuple[int, str]]:
    try:
        reader = PdfReader(BytesIO(data))
        if reader.is_encrypted and not reader.decrypt(""):
            raise DocumentError(f"{name} is password-protected.")
        if len(reader.pages) > MAX_PAGES:
            raise DocumentError(f"{name} has more than {MAX_PAGES} pages.")
        return [(number, page.extract_text()) for number, page in enumerate(reader.pages, start=1)]
    except DocumentError:
        raise
    except Exception as exc:  # pypdf raises many types of error for damaged files
        raise DocumentError(f"{name} is damaged or is not a real PDF.") from exc


def _decode(name: str, data: bytes) -> str:
    try:
        return data.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise DocumentError(f"{name} is not saved as UTF-8 text.") from exc
