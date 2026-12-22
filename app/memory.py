"""Where conversations are stored between messages."""

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import MemorySaver

from app.config import MemoryBackend, Settings
from app.storage import EncryptedSqliteSaver, connect


def get_checkpointer(settings: Settings) -> BaseCheckpointSaver:
    """Create the store selected by MEMORY_BACKEND."""
    if settings.memory_backend is MemoryBackend.MEMORY:
        return MemorySaver()

    from langgraph.checkpoint.sqlite import SqliteSaver

    # LangGraph may use worker threads; SqliteSaver guards the connection with a lock.
    connection = connect(settings.sqlite_path, settings.data_encryption_key)
    return EncryptedSqliteSaver(connection) if settings.data_encryption_key else SqliteSaver(connection)


def recent_thread_ids(checkpointer: BaseCheckpointSaver, limit: int, prefix: str = "") -> list[str]:
    """Return conversation IDs that start with `prefix`, most recently used first.

    Checkpoint IDs sort by time. The checkpointer's own list() would load every saved step.
    """
    if isinstance(checkpointer, MemorySaver):
        # Looking up an unknown conversation leaves an empty entry, so skip those.
        latest = {
            t: max(spaces[""])
            for t, spaces in list(checkpointer.storage.items())
            if spaces.get("") and t.startswith(prefix)
        }
        return sorted(latest, key=latest.__getitem__, reverse=True)[:limit]

    # substr() rather than LIKE, which would treat _ and % in the prefix as wildcards.
    sql = """SELECT thread_id FROM checkpoints WHERE checkpoint_ns = '' AND substr(thread_id, 1, ?) = ?
             GROUP BY thread_id ORDER BY MAX(checkpoint_id) DESC LIMIT ?"""
    with checkpointer.cursor(transaction=False) as cursor:
        return [row[0] for row in cursor.execute(sql, (len(prefix), prefix, limit))]
