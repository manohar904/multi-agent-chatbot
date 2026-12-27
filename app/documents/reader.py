"""Extracts text from uploaded files and cuts it into chunks for searching."""

from dataclasses import dataclass
from io import BytesIO
from pathlib import PurePath
from zipfile import ZipFile

from docx import Document as WordFile
from docx.table import Table as WordTable
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader

from app.config import DateOrder, get_settings
from app.documents.ocr import OcrError, read_scanned_pages
from app.documents.tables import Table, TableError, read_tables, table_passages

SUPPORTED_TYPES = ("pdf", "docx", "txt", "md", "xlsx", "csv")
SPREADSHEET_TYPES = ("xlsx", "csv")
MAX_FILE_MB = 10
MAX_PAGES = 300
MAX_UNPACKED_MB = 100  # Word files are zip archives, and a tiny one can unpack to gigabytes
MIN_PAGE_CHARS = 20  # a PDF page with less text than this is treated as scanned
MAX_SCANNED_PAGES = 50  # text recognition takes about 3 seconds a page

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
    return read_document(name, data)[0]


def read_document(name: str, data: bytes) -> tuple[list[Chunk], list[Table]]:
    """Return a file's chunks, and its tables if it is a spreadsheet."""
    if len(data) > MAX_FILE_MB * 1024 * 1024:
        raise DocumentError(f"{name} is larger than {MAX_FILE_MB} MB.")
    file_type = PurePath(name).suffix.lower().lstrip(".")
    if file_type not in SUPPORTED_TYPES:
        raise DocumentError(f"{name} can't be read. Use one of: {', '.join(SUPPORTED_TYPES)}.")

    if file_type in SPREADSHEET_TYPES:
        try:
            day_first = get_settings().date_order is DateOrder.DAY_FIRST
            tables = read_tables(name, data, file_type, day_first)
        except TableError as exc:
            raise DocumentError(str(exc)) from exc
        chunks = [Chunk(text, None) for text in table_passages(tables)]  # whole rows, never split
        if not chunks:
            raise DocumentError(f"{name} has no rows with data.")
        return chunks, tables
    if file_type == "pdf":
        pages = _read_pdf(name, data)
    else:
        read = _read_word if file_type == "docx" else _decode
        pages = [(None, read(name, data))]
    chunks = [Chunk(text, page) for page, content in pages for text in _splitter.split_text(content)]
    if not chunks:
        raise DocumentError(f"{name} has no readable text.")
    return chunks, []


def _read_pdf(name: str, data: bytes) -> list[tuple[int, str]]:
    try:
        reader = PdfReader(BytesIO(data))
        if reader.is_encrypted and not reader.decrypt(""):
            raise DocumentError(f"{name} is password-protected.")
        if len(reader.pages) > MAX_PAGES:
            raise DocumentError(f"{name} has more than {MAX_PAGES} pages.")
        pages = [(number, page.extract_text()) for number, page in enumerate(reader.pages, start=1)]
    except DocumentError:
        raise
    except Exception as exc:  # pypdf raises many types of error for damaged files
        raise DocumentError(f"{name} is damaged or is not a real PDF.") from exc
    return _with_scanned_text(name, data, pages)


def _with_scanned_text(name: str, data: bytes, pages: list[tuple[int, str]]) -> list[tuple[int, str]]:
    """Fill in the text of scanned pages, which have little or no text of their own."""
    scanned = [number for number, text in pages if len(text.strip()) < MIN_PAGE_CHARS]
    if not scanned:
        return pages
    if len(scanned) > MAX_SCANNED_PAGES:
        raise DocumentError(
            f"{name} has {len(scanned)} scanned pages. At most {MAX_SCANNED_PAGES} can be read, "
            "so split the file or use a copy with text."
        )
    try:
        found = read_scanned_pages(data, scanned)
    except OcrError as exc:
        raise DocumentError(f"The scanned pages of {name} could not be read: {exc}") from exc
    # Keep the page's own text if recognition found nothing better.
    return [(number, found[number] if len(found.get(number, "")) > len(text) else text) for number, text in pages]


def _read_word(name: str, data: bytes) -> str:
    """Return the paragraphs and tables in order. Word files don't store page numbers."""
    try:
        with ZipFile(BytesIO(data)) as archive:
            unpacked = sum(part.file_size for part in archive.infolist())
        if unpacked > MAX_UNPACKED_MB * 1024 * 1024:
            raise DocumentError(f"{name} is too large when unpacked.")
        blocks = []
        for block in WordFile(BytesIO(data)).iter_inner_content():
            if isinstance(block, WordTable):
                blocks += [" | ".join(cell.text.strip() for cell in row.cells) for row in block.rows]
            else:
                blocks.append(block.text)
        return "\n".join(blocks)
    except DocumentError:
        raise
    except Exception as exc:  # damaged files raise many types of error
        raise DocumentError(f"{name} is damaged, password-protected or not a real Word file.") from exc


def _decode(name: str, data: bytes) -> str:
    try:
        return data.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise DocumentError(f"{name} is not saved as UTF-8 text.") from exc
