"""Stores documents in SQLite and searches them by meaning and by exact words.

Every method takes a thread_id, so one conversation never sees another's documents.
"""

import re
import sqlite3
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from threading import RLock

import numpy as np

from app.config import PROJECT_ROOT, MemoryBackend, get_settings
from app.documents.embedder import Embedder, LocalEmbedder
from app.documents.reader import read_chunks

CANDIDATES = 20  # results taken from each kind of search before they are combined
RRF_K = 60  # the usual constant for reciprocal rank fusion

_SCHEMA = """
CREATE TABLE IF NOT EXISTS documents (
    id INTEGER PRIMARY KEY, thread_id TEXT NOT NULL, name TEXT NOT NULL, pages INTEGER,
    UNIQUE (thread_id, name)
);
CREATE TABLE IF NOT EXISTS chunks (
    id INTEGER PRIMARY KEY, document_id INTEGER NOT NULL REFERENCES documents(id),
    page INTEGER, text TEXT NOT NULL, embedding BLOB NOT NULL
);
CREATE INDEX IF NOT EXISTS chunks_by_document ON chunks (document_id);
CREATE VIRTUAL TABLE IF NOT EXISTS words USING fts5 (text, tokenize = 'porter unicode61');
"""


@dataclass(frozen=True)
class Document:
    """An uploaded file. `pages` is None for files without pages."""

    name: str
    pages: int | None


@dataclass(frozen=True)
class Passage:
    """A piece of a document that can be cited."""

    document: str
    page: int | None
    text: str

    @property
    def label(self) -> str:
        """Return the citation, such as "contract.pdf, p. 3"."""
        return f"{self.document}, p. {self.page}" if self.page else self.document


class DocumentStore:
    """The documents of every conversation."""

    def __init__(self, embedder: Embedder, path: Path | None = None) -> None:
        """Open the store at `path`, or keep it in memory if there is no path."""
        if path:
            path.parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(path or ":memory:", check_same_thread=False)
        self._db.executescript(_SCHEMA)
        self._lock = RLock()  # the UI and the graph use this from different threads
        self._embedder = embedder

    def add(self, thread_id: str, name: str, data: bytes) -> Document:
        """Index a file, replacing an earlier one with the same name."""
        chunks = read_chunks(name, data)
        vectors = self._embedder.embed_passages([chunk.text for chunk in chunks])
        pages = max((chunk.page for chunk in chunks if chunk.page), default=None)
        with self._lock, self._db:  # one transaction: all of the file is stored, or none of it
            self._delete(thread_id, name)
            document_id = self._db.execute(
                "INSERT INTO documents (thread_id, name, pages) VALUES (?, ?, ?)", (thread_id, name, pages)
            ).lastrowid
            for chunk, vector in zip(chunks, vectors, strict=True):
                chunk_id = self._db.execute(
                    "INSERT INTO chunks (document_id, page, text, embedding) VALUES (?, ?, ?, ?)",
                    (document_id, chunk.page, chunk.text, vector.tobytes()),
                ).lastrowid
                self._db.execute("INSERT INTO words (rowid, text) VALUES (?, ?)", (chunk_id, chunk.text))
        return Document(name, pages)

    def remove(self, thread_id: str, name: str) -> None:
        """Delete a document and everything indexed from it."""
        with self._lock, self._db:
            self._delete(thread_id, name)

    def remove_all(self, thread_id: str) -> None:
        """Delete every document of a conversation, or none of them if that fails."""
        with self._lock, self._db:
            for document in self.documents(thread_id):
                self._delete(thread_id, document.name)

    def documents(self, thread_id: str) -> list[Document]:
        """List a conversation's documents, oldest first."""
        sql = "SELECT name, pages FROM documents WHERE thread_id = ? ORDER BY id"
        with self._lock:
            return [Document(*row) for row in self._db.execute(sql, (thread_id,))]

    def passages(self, thread_id: str, name: str) -> list[Passage]:
        """Return a whole document in reading order."""
        sql = """SELECT d.name, c.page, c.text FROM chunks c JOIN documents d ON d.id = c.document_id
                 WHERE d.thread_id = ? AND d.name = ? ORDER BY c.id"""
        with self._lock:
            return [Passage(*row) for row in self._db.execute(sql, (thread_id, name))]

    def search(self, thread_id: str, query: str, limit: int = 5) -> list[Passage]:
        """Hybrid search: combine both rankings, so a chunk ranked well by either can win."""
        rankings = [self.rank_by_meaning(thread_id, query), self.rank_by_words(thread_id, query)]
        return self.load(_fuse(rankings)[:limit])

    def rank_by_meaning(self, thread_id: str, query: str) -> list[int]:
        """Return chunk IDs, closest vectors first. Comparing all of them is fast at this size."""
        sql = """SELECT c.id, c.embedding FROM chunks c JOIN documents d ON d.id = c.document_id
                 WHERE d.thread_id = ?"""
        with self._lock:
            rows = self._db.execute(sql, (thread_id,)).fetchall()
        if not rows:
            return []
        vectors = np.frombuffer(b"".join(blob for _, blob in rows), dtype=np.float32).reshape(len(rows), -1)
        order = np.argsort(-(vectors @ self._embedder.embed_query(query)))
        return [rows[i][0] for i in order[:CANDIDATES]]

    def rank_by_words(self, thread_id: str, query: str) -> list[int]:
        """Return chunk IDs, best keyword (BM25) matches first."""
        terms = re.findall(r"\w+", query)
        if not terms:
            return []
        match = " OR ".join(f'"{term}"' for term in terms)  # quoted, so never read as operators
        sql = """SELECT w.rowid FROM words w JOIN chunks c ON c.id = w.rowid
                 JOIN documents d ON d.id = c.document_id
                 WHERE words MATCH ? AND d.thread_id = ? ORDER BY bm25(words) LIMIT ?"""
        with self._lock:
            return [row[0] for row in self._db.execute(sql, (match, thread_id, CANDIDATES))]

    def load(self, chunk_ids: Sequence[int]) -> list[Passage]:
        """Return the passages with these IDs, in the same order."""
        sql = """SELECT d.name, c.page, c.text FROM chunks c JOIN documents d ON d.id = c.document_id
                 WHERE c.id = ?"""
        with self._lock:
            return [Passage(*self._db.execute(sql, (chunk_id,)).fetchone()) for chunk_id in chunk_ids]

    def close(self) -> None:
        """Close the database file."""
        self._db.close()

    def _delete(self, thread_id: str, name: str) -> None:
        row = self._db.execute(
            "SELECT id FROM documents WHERE thread_id = ? AND name = ?", (thread_id, name)
        ).fetchone()
        if row:
            chunk_ids = self._db.execute("SELECT id FROM chunks WHERE document_id = ?", row).fetchall()
            self._db.executemany("DELETE FROM words WHERE rowid = ?", chunk_ids)
            self._db.execute("DELETE FROM chunks WHERE document_id = ?", row)
            self._db.execute("DELETE FROM documents WHERE id = ?", row)


def _fuse(rankings: Sequence[Sequence[int]]) -> list[int]:
    """Reciprocal rank fusion: add up 1 / (k + rank), which needs no score calibration."""
    scores: dict[int, float] = defaultdict(float)
    for ranking in rankings:
        for rank, chunk_id in enumerate(ranking, start=1):
            scores[chunk_id] += 1 / (RRF_K + rank)
    return sorted(scores, key=scores.__getitem__, reverse=True)


@lru_cache
def get_document_store() -> DocumentStore:
    """Return the shared store. Documents are kept for as long as conversations are."""
    settings = get_settings()
    path = settings.documents_path if settings.memory_backend is MemoryBackend.SQLITE else None
    return DocumentStore(LocalEmbedder(PROJECT_ROOT / "data" / "models"), path)
