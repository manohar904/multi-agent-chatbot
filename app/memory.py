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


def recent_thread_ids(checkpointer: BaseCheckpointSaver, limit: int) -> list[str]:
    """Return conversation IDs, most recently used first.

    Checkpoint IDs sort by time. The checkpointer's own list() would load every saved step.
    """
    if isinstance(checkpointer, MemorySaver):
        # Looking up an unknown conversation leaves an empty entry, so skip those.
        latest = {t: max(spaces[""]) for t, spaces in list(checkpointer.storage.items()) if spaces.get("")}
        return sorted(latest, key=latest.__getitem__, reverse=True)[:limit]

    sql = """SELECT thread_id FROM checkpoints WHERE checkpoint_ns = ''
             GROUP BY thread_id ORDER BY MAX(checkpoint_id) DESC LIMIT ?"""
    with checkpointer.cursor(transaction=False) as cursor:
        return [row[0] for row in cursor.execute(sql, (limit,))]
