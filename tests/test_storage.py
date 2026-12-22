import sqlite3
from pathlib import Path

import pytest
from langchain_core.messages import HumanMessage
from pydantic import SecretStr

from app.chat import delete_conversation, list_conversations, thread_config
from app.config import Settings
from app.documents.store import DocumentStore
from app.graph import build_graph
from app.memory import get_checkpointer
from app.storage import StorageError, connect
from tests.conftest import ScriptedLLM, WordEmbedder, to

KEY = SecretStr("correct horse battery staple")
SECRET_WORD = b"Quokkapass"


def plain_text_in(path: Path) -> bool:
    data = b"".join(p.read_bytes() for p in path.parent.glob(path.name + "*"))
    return SECRET_WORD in data


def test_a_key_encrypts_the_file(tmp_path: Path) -> None:
    path = tmp_path / "a.db"
    db = connect(path, KEY)
    db.execute("CREATE TABLE t (x TEXT)")
    db.execute("INSERT INTO t VALUES (?)", (SECRET_WORD.decode(),))
    db.commit()
    db.close()
    assert not plain_text_in(path)
    with pytest.raises(sqlite3.DatabaseError):
        sqlite3.connect(path).execute("SELECT * FROM t").fetchall()
    assert connect(path, KEY).execute("SELECT x FROM t").fetchone() == (SECRET_WORD.decode(),)


@pytest.mark.parametrize(
    ("key", "message"),
    [
        (SecretStr("the wrong key, also long"), "doesn't match"),
        (None, "is encrypted. Set DATA_ENCRYPTION_KEY"),
    ],
)
def test_a_wrong_or_missing_key_is_explained(tmp_path: Path, key: SecretStr | None, message: str) -> None:
    path = tmp_path / "a.db"
    connect(path, KEY).execute("CREATE TABLE t (x)")
    with pytest.raises(StorageError, match=message):
        connect(path, key)


def test_a_short_key_is_refused(tmp_path: Path) -> None:
    with pytest.raises(StorageError, match="at least 16 characters"):
        connect(tmp_path / "a.db", SecretStr("short"))


def test_unencrypted_data_is_encrypted_in_place(tmp_path: Path) -> None:
    path = tmp_path / "a.db"
    plain = sqlite3.connect(path)
    plain.execute("PRAGMA journal_mode=WAL")
    plain.execute("CREATE TABLE t (x TEXT)")
    plain.execute("INSERT INTO t VALUES (?)", (SECRET_WORD.decode(),))
    plain.commit()  # the row may still be only in the write-ahead log
    plain.close()

    db = connect(path, KEY)
    assert db.execute("SELECT x FROM t").fetchone() == (SECRET_WORD.decode(),)
    db.close()
    assert not plain_text_in(path)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["a.db"]


def test_encrypted_conversations_work_like_plain_ones(tmp_path: Path) -> None:
    settings = Settings(memory_backend="sqlite", sqlite_path=tmp_path / "c.db", data_encryption_key=KEY)
    graph = build_graph(ScriptedLLM(routes=[to("direct", "Hi")] * 2), get_checkpointer(settings))
    for thread_id in ("a", "b"):
        graph.invoke({"messages": [HumanMessage(f"{SECRET_WORD.decode()} {thread_id}")]}, thread_config(thread_id))
    delete_conversation(graph, "a")
    assert [c.thread_id for c in list_conversations(graph)] == ["b"]

    reopened = build_graph(ScriptedLLM(), get_checkpointer(settings))  # as after a restart
    assert [c.title for c in list_conversations(reopened)] == [f"{SECRET_WORD.decode()} b"]
    reopened.checkpointer.conn.close()
    assert not plain_text_in(tmp_path / "c.db")


def test_encrypted_documents_can_be_searched(tmp_path: Path) -> None:
    path = tmp_path / "d.db"
    store = DocumentStore(WordEmbedder(), path, KEY)
    store.add("t", "lease.txt", SECRET_WORD + b" rent is 100 a month.")
    assert store.search("t", "Quokkapass")[0].document == "lease.txt"  # the keyword index works too
    store.close()
    assert not plain_text_in(path)
