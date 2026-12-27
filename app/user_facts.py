"""Facts about the user that are kept across conversations, such as their name or home city.

The router picks them out of the user's own messages, so saving one costs no extra model call.
Each user of the web chat has their own facts. Without logins there is one user, "".
"""

import sqlite3
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from threading import RLock

from pydantic import SecretStr

from app.config import MemoryBackend, get_settings
from app.storage import connect

MAX_FACTS = 50  # per user; each one is sent with every message
MAX_FACT_CHARS = 200
OWNER_SEPARATOR = ":"  # the same as app/users.py, which this can't import without a cycle

_SCHEMA = """
CREATE TABLE IF NOT EXISTS facts (
    id INTEGER PRIMARY KEY, owner TEXT NOT NULL, text TEXT NOT NULL,
    saved TEXT NOT NULL DEFAULT (date('now'))
);
CREATE INDEX IF NOT EXISTS facts_by_owner ON facts (owner);
"""


@dataclass(frozen=True)
class Fact:
    id: int
    text: str
    saved: str  # the date, such as 2026-12-27


class FactStore:
    """Every user's facts, in SQLite."""

    def __init__(self, path: Path | None = None, key: SecretStr | None = None) -> None:
        self._db = connect(path, key) if path else sqlite3.connect(":memory:", check_same_thread=False)
        self._db.executescript(_SCHEMA)
        self._lock = RLock()

    def facts(self, owner: str) -> list[Fact]:
        """Return a user's facts, oldest first."""
        with self._lock:
            rows = self._db.execute("SELECT id, text, saved FROM facts WHERE owner = ? ORDER BY id", (owner,))
            return [Fact(*row) for row in rows]

    def add(self, owner: str, text: str) -> Fact | None:
        """Save a fact. Returns None if it is empty or already saved. The oldest goes past MAX_FACTS."""
        text = " ".join(text.split())[:MAX_FACT_CHARS]
        with self._lock, self._db:
            known = self.facts(owner)
            if not text or text.casefold() in (fact.text.casefold() for fact in known):
                return None
            for old in known[: max(0, len(known) - MAX_FACTS + 1)]:
                self._db.execute("DELETE FROM facts WHERE id = ?", (old.id,))
            row_id = self._db.execute("INSERT INTO facts (owner, text) VALUES (?, ?)", (owner, text)).lastrowid
        return next(fact for fact in self.facts(owner) if fact.id == row_id)

    def remove(self, owner: str, fact_id: int) -> Fact | None:
        """Delete one of a user's facts. Returns it, or None if the user has no fact with this ID."""
        with self._lock, self._db:
            fact = next((f for f in self.facts(owner) if f.id == fact_id), None)
            if fact:
                self._db.execute("DELETE FROM facts WHERE id = ?", (fact_id,))
        return fact

    def remove_all(self, owner: str) -> None:
        with self._lock, self._db:
            self._db.execute("DELETE FROM facts WHERE owner = ?", (owner,))

    def close(self) -> None:
        self._db.close()


def owner_of(thread_id: str | None) -> str:
    """Return whose conversation this is: the name before ":" with logins, otherwise ""."""
    if not thread_id or OWNER_SEPARATOR not in thread_id:
        return ""
    return thread_id.split(OWNER_SEPARATOR, 1)[0]


def as_prompt(facts: list[Fact]) -> str:
    """Describe the facts for a system prompt, with the IDs the router uses to forget one."""
    if not facts:
        return ""
    listed = "\n".join(f"[{fact.id}] {fact.text}" for fact in facts)
    return (
        "What the user asked you to remember in earlier conversations. Use it only when it is "
        f"relevant, and never repeat it back unprompted:\n{listed}"
    )


@lru_cache
def get_fact_store() -> FactStore | None:
    """Return the shared store, or None if REMEMBER_FACTS is off."""
    settings = get_settings()
    if not settings.remember_facts:
        return None
    path = settings.facts_path if settings.memory_backend is MemoryBackend.SQLITE else None
    return FactStore(path, settings.data_encryption_key)
