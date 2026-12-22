"""Opens the SQLite files in data/, encrypted with SQLCipher when DATA_ENCRYPTION_KEY is set.

SQLCipher encrypts the whole file, including the keyword index of the documents, so nothing
in it can be read without the key. Files saved before a key was set are encrypted in place.
"""

import logging
import os
import sqlite3
from pathlib import Path

from langgraph.checkpoint.sqlite import SqliteSaver
from pydantic import SecretStr

logger = logging.getLogger(__name__)

PLAIN_HEADER = b"SQLite format 3\x00"  # the first bytes of every unencrypted SQLite file
MIN_KEY_CHARS = 16


class StorageError(ValueError):
    """The saved data can't be opened. The message says how to fix it."""


def connect(path: Path, key: SecretStr | None) -> sqlite3.Connection:
    """Open a database file, encrypted if there is a key."""
    path.parent.mkdir(parents=True, exist_ok=True)
    encrypted = path.exists() and path.stat().st_size > 0 and not _is_plain(path)
    if key is None:
        if encrypted:
            raise StorageError(f"{path.name} is encrypted. Set DATA_ENCRYPTION_KEY in .env to the key used for it.")
        return sqlite3.connect(path, check_same_thread=False)

    secret = key.get_secret_value()
    if len(secret) < MIN_KEY_CHARS:
        raise StorageError(f"DATA_ENCRYPTION_KEY must have at least {MIN_KEY_CHARS} characters.")
    if path.exists() and not encrypted:
        _encrypt_in_place(path, secret)

    from sqlcipher3 import dbapi2 as sqlcipher

    connection = sqlcipher.connect(str(path), check_same_thread=False)
    connection.execute(f"PRAGMA key = {_quote(secret)}")
    try:
        connection.execute("SELECT count(*) FROM sqlite_master").fetchone()
    except sqlcipher.DatabaseError as exc:
        connection.close()
        raise StorageError(
            f"DATA_ENCRYPTION_KEY doesn't match the key {path.name} was saved with. Without that key, "
            "the saved data can't be read."
        ) from exc
    return connection


class EncryptedSqliteSaver(SqliteSaver):
    """LangGraph's SQLite store on a SQLCipher connection.

    Its setup only expects errors from Python's own sqlite3 module, so it would stop at the
    harmless "duplicate column" error that SQLCipher reports with its own error type.
    """

    def setup(self) -> None:
        if self.is_setup:
            return
        from sqlcipher3 import dbapi2 as sqlcipher

        try:
            super().setup()
        except sqlcipher.OperationalError as exc:
            if "duplicate column name" not in str(exc):
                raise
            self.is_setup = True


def _is_plain(path: Path) -> bool:
    with path.open("rb") as file:
        return file.read(len(PLAIN_HEADER)) == PLAIN_HEADER


def _encrypt_in_place(path: Path, secret: str) -> None:
    """Replace an unencrypted file with an encrypted copy. No unencrypted copy is kept."""
    from sqlcipher3 import dbapi2 as sqlcipher

    logger.info("Encrypting %s", path.name)
    with sqlite3.connect(path) as plain:  # move any write-ahead log into the file first
        plain.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    plain.close()
    encrypted = path.with_name(path.name + ".encrypting")
    encrypted.unlink(missing_ok=True)
    source = sqlcipher.connect(str(path))
    try:
        source.execute(f"ATTACH DATABASE {_quote(str(encrypted))} AS encrypted KEY {_quote(secret)}")
        source.execute("SELECT sqlcipher_export('encrypted')")
        source.execute("DETACH DATABASE encrypted")
    finally:
        source.close()
    os.replace(encrypted, path)
    for leftover in ("-wal", "-shm"):
        path.with_name(path.name + leftover).unlink(missing_ok=True)


def _quote(text: str) -> str:
    """Quote a value for a PRAGMA or ATTACH statement, which can't take parameters."""
    return "'" + text.replace("'", "''") + "'"
