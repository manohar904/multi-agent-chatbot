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
