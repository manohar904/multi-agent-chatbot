"""Where conversations are stored between messages."""

import sqlite3

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import MemorySaver

from app.config import MemoryBackend, Settings


def get_checkpointer(settings: Settings) -> BaseCheckpointSaver:
    """Create the store selected by MEMORY_BACKEND."""
    if settings.memory_backend is MemoryBackend.MEMORY:
        return MemorySaver()

    from langgraph.checkpoint.sqlite import SqliteSaver

    settings.sqlite_path.parent.mkdir(parents=True, exist_ok=True)
    # LangGraph may use worker threads; SqliteSaver guards the connection with a lock.
    return SqliteSaver(sqlite3.connect(settings.sqlite_path, check_same_thread=False))
