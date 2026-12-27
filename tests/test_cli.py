from pathlib import Path

import pytest
from langchain_core.messages import AIMessage

import cli
from tests.conftest import ScriptedLLM, to, tool_call


def chat(monkeypatch: pytest.MonkeyPatch, llm: ScriptedLLM, *lines: str) -> None:
    """Run the command line with these typed lines."""
    typed = iter([*lines, "exit"])
    monkeypatch.setattr("builtins.input", lambda prompt: next(typed))
    monkeypatch.setattr("sys.argv", ["cli.py"])
    monkeypatch.setattr("sys.stdout.reconfigure", lambda **kwargs: None, raising=False)
    monkeypatch.setattr(cli, "get_llm", lambda settings: llm)
    monkeypatch.setattr(cli, "get_backup_llm", lambda settings: None)
    assert cli.main() == 0


def test_upload_ask_list_and_remove(monkeypatch, capsys, tmp_path: Path) -> None:
    file = tmp_path / "my lease.txt"
    file.write_text("The rent is 100.", encoding="utf-8")
    llm = ScriptedLLM(
        routes=[to("documents")],
        replies=[tool_call("search_documents", query="rent"), AIMessage("It is 100.")],
    )
    chat(
        monkeypatch, llm,
        f'/upload "{file}"', "/files", "what is the rent?", "/remove my lease.txt", "/files",
    )  # fmt: skip
    output = capsys.readouterr().out
    steps = [
        "Added my lease.txt",
        "  my lease.txt",
        "[tool] search_documents",
        "Bot [documents]: It is 100.",
        "Removed my lease.txt",
        "No documents.",
    ]
    positions = [output.index(step) for step in steps]
    assert positions == sorted(positions)


@pytest.mark.parametrize(
    ("command", "message"),
    [
        ("/upload", "Usage: /upload <file>"),
        ("/remove", "Usage: /remove <file>"),
        ("/upload missing.txt", "Error:"),
        ("/remove missing.txt", "no document called missing.txt"),
    ],
)
def test_wrong_file_commands_are_explained(monkeypatch, capsys, command: str, message: str) -> None:
    chat(monkeypatch, ScriptedLLM(), command)  # no scripted replies, so a model call would fail
    assert message in capsys.readouterr().out


def test_file_commands_leave_other_messages_alone() -> None:
    assert not cli.run_file_command("/uploading is slow, why?", "t")
    assert not cli.run_file_command("remove the second line", "t")


def test_list_open_and_delete_conversations(monkeypatch, capsys) -> None:
    ids = iter(["first", "second", "third"])
    monkeypatch.setattr(cli, "new_thread_id", lambda: next(ids))
    llm = ScriptedLLM(routes=[to("direct", "One"), to("direct", "Two")])
    chat(
        monkeypatch, llm,
        "/list", "question one", "/new", "question two", "/list",
        "/delete second", "n", "/open first", "/delete second", "y", "/delete first", "y", "/list",
    )  # fmt: skip
    output = capsys.readouterr().out
    steps = [
        "No conversations yet.",
        "* second  question two\n  first  question one",
        "Not deleted.",
        "Conversation first. Earlier messages: 1",
        "Deleted second.\nConversation first",
        "Deleted first.\nConversation third",  # the open one was deleted
    ]
    positions = [output.index(step) for step in steps]
    assert positions == sorted(positions)
    assert output.rindex("No conversations yet.") > positions[-1]


@pytest.mark.parametrize(
    ("command", "message"),
    [
        ("/open", "Usage: /open <conversation ID>"),
        ("/delete", "Usage: /delete <conversation ID>"),
        ("/open nope", "there is no conversation nope"),
        ("/delete nope", "there is no conversation nope"),
    ],
)
def test_wrong_conversation_commands_are_explained(monkeypatch, capsys, command: str, message: str) -> None:
    chat(monkeypatch, ScriptedLLM(), command)
    assert message in capsys.readouterr().out


def test_rename_and_export(monkeypatch, capsys, tmp_path: Path) -> None:
    monkeypatch.setattr(cli, "new_thread_id", lambda: "first")
    monkeypatch.chdir(tmp_path)
    llm = ScriptedLLM(routes=[to("direct", "Hello!")])
    chat(
        monkeypatch,
        llm,
        "/rename Early",
        "/export",
        "hi",
        "/rename  Greetings ",
        "/list",
        "/export",
        "/export notes.md",
    )
    output = capsys.readouterr().out
    assert "Error: ask something first." in output
    assert "Error: there is nothing to export yet." in output
    assert "Renamed to: Greetings" in output
    assert "* first  Greetings" in output
    for file in (tmp_path / "greetings-first.md", tmp_path / "notes.md"):
        assert f"Saved to {file}" in output
        assert file.read_text(encoding="utf-8").startswith("# Greetings\n")


def test_export_reports_a_bad_path(monkeypatch, capsys, tmp_path: Path) -> None:
    chat(monkeypatch, ScriptedLLM(routes=[to("direct", "Hello!")]), "hi", f"/export {tmp_path / 'missing' / 'a.md'}")
    assert "Error: could not save" in capsys.readouterr().out


def test_rename_needs_a_title(monkeypatch, capsys) -> None:
    chat(monkeypatch, ScriptedLLM(), "/rename")
    assert "Usage: /rename <new title>" in capsys.readouterr().out


def test_ctrl_c_stops_the_reply_but_not_the_chat(monkeypatch, capsys) -> None:
    llm = ScriptedLLM(routes=[KeyboardInterrupt(), to("direct", "Answered.")])
    monkeypatch.setattr(cli, "new_thread_id", lambda: "first")
    chat(monkeypatch, llm, "slow question", "next question", "/list")
    output = capsys.readouterr().out
    assert "Stopped. Your message was not answered." in output
    assert "Bot [direct]: Answered." in output
    assert "* first  slow question" in output  # the stopped question stays in the conversation


def test_shows_the_tokens_a_reply_used(monkeypatch, capsys) -> None:
    usage = {"input_tokens": 1000, "output_tokens": 200, "total_tokens": 1200}
    chat(
        monkeypatch,
        ScriptedLLM(routes=[to("writing")], replies=[AIMessage("Bonjour.")], usage=usage),
        "hello in French",
    )
    assert "Bot [writing]: Bonjour.\n(2,400 tokens in 2 model calls)\n" in capsys.readouterr().out


def test_lists_and_forgets_remembered_facts(monkeypatch, capsys) -> None:
    from app.user_facts import get_fact_store

    fact = get_fact_store().add("", "Lives in Pune")
    chat(monkeypatch, ScriptedLLM(), "/memory", f"/forget {fact.id}", "/forget 999", "/forget x", "/memory")
    output = capsys.readouterr().out
    steps = [
        f"  {fact.id}. Lives in Pune  (saved ",
        "Forgot: Lives in Pune",
        "there is no fact 999",
        "Usage: /forget",
        "Nothing saved yet.",
    ]
    positions = [output.index(step) for step in steps]
    assert positions == sorted(positions)
