import json
from pathlib import Path

import pytest
from langchain_core.messages import HumanMessage
from langgraph.checkpoint.memory import MemorySaver

from app import users
from app.chat import list_conversations, thread_config
from app.config import Settings
from app.graph import build_graph
from app.memory import get_checkpointer
from app.users import UserError, UserStore, owns
from tests.conftest import ScriptedLLM, to

PASSWORD = "a long password"


@pytest.fixture
def store(tmp_path: Path) -> UserStore:
    return UserStore(tmp_path / "users.json")


def test_passwords_are_checked_but_never_stored(store: UserStore, tmp_path: Path) -> None:
    store.add("alice", PASSWORD)
    assert store.names() == ["alice"]
    assert store.check("alice", PASSWORD)
    assert not store.check("alice", "a wrong password")
    assert not store.check("bob", PASSWORD)
    assert PASSWORD not in (tmp_path / "users.json").read_text()
    store.add("alice", "a new long password")  # changes the password
    assert not store.check("alice", PASSWORD)
    store.remove("alice")
    assert store.names() == []


@pytest.mark.parametrize(
    ("name", "password", "message"),
    [
        ("Alice", PASSWORD, "lower-case"),
        ("a b", PASSWORD, "lower-case"),
        ("a" * 33, PASSWORD, "1 to 32"),
        ("bob", "short", "at least 10"),
    ],
)
def test_bad_names_and_passwords_are_refused(store: UserStore, name: str, password: str, message: str) -> None:
    with pytest.raises(UserError, match=message):
        store.add(name, password)


def test_a_name_is_locked_after_too_many_wrong_passwords(store: UserStore, monkeypatch) -> None:
    now = [1000.0]
    monkeypatch.setattr(users.time, "monotonic", lambda: now[0])
    store.add("alice", PASSWORD)
    for _ in range(users.MAX_FAILURES):
        assert not store.check("alice", "a wrong password")
    with pytest.raises(UserError, match="Try again in 5 minutes"):
        store.check("alice", PASSWORD)  # even the right one, while locked
    now[0] += users.LOCK_SECONDS
    assert store.check("alice", PASSWORD)


def test_users_are_managed_from_the_command_line(monkeypatch, capsys, tmp_path: Path) -> None:
    monkeypatch.setenv("USERS_PATH", str(tmp_path / "users.json"))
    typed = iter([PASSWORD, PASSWORD, PASSWORD, "different password"])
    monkeypatch.setattr(users.getpass, "getpass", lambda prompt: next(typed))
    assert users.main(["add", "alice"]) == 0
    assert users.main(["add", "bob"]) == 1
    assert users.main(["list"]) == 0
    assert users.main(["remove", "alice"]) == 0
    assert users.main(["remove", "alice"]) == 1
    assert users.main(["delete-everything"]) == 2
    output = capsys.readouterr()
    assert "Saved alice." in output.out
    assert "The passwords are different." in output.err
    assert "There is no user alice." in output.err
    assert json.loads((tmp_path / "users.json").read_text()) == {}


def test_conversations_belong_to_the_name_before_the_separator() -> None:
    assert owns("alice", "alice:1a2b3c4d")
    assert not owns("alice", "alice2:1a2b3c4d")
    assert not owns("alice", "1a2b3c4d")


@pytest.mark.parametrize("backend", ["memory", "sqlite"])
def test_each_user_lists_only_their_conversations(backend: str, tmp_path: Path) -> None:
    checkpointer = get_checkpointer(Settings(memory_backend=backend, sqlite_path=tmp_path / "c.db"))
    if backend == "memory":
        assert isinstance(checkpointer, MemorySaver)
    graph = build_graph(ScriptedLLM(routes=[to("direct", "Ok")] * 3), checkpointer)
    for thread_id in ("a_b:1", "axb:2", "a_b:3"):  # _ must not act as a wildcard
        graph.invoke({"messages": [HumanMessage(thread_id)]}, thread_config(thread_id))
    assert [c.thread_id for c in list_conversations(graph, "a_b:")] == ["a_b:3", "a_b:1"]
    assert len(list_conversations(graph)) == 3
