import re

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from app.graph import build_graph
from evals import answers
from evals.answers import CASES_FILE, Case, build_report, check, run_case
from evals.common import read_cases
from tests.conftest import ScriptedLLM, to, tool_call

CASE = Case(question="q", agent="math", must_match=["12597"], tool="calculate")


def turn(answer: str, *results: ToolMessage) -> list:
    return [HumanMessage("q"), *results, AIMessage(answer)]


def used(name: str, **extra) -> ToolMessage:
    return ToolMessage("x", name=name, tool_call_id="x", **extra)


def test_the_dataset_is_valid() -> None:
    for case in read_cases(CASES_FILE, Case):
        assert case.must_match
        assert all(re.compile(pattern) for pattern in case.must_match)


def test_a_good_answer_passes() -> None:
    assert check(CASE, "math", turn("It is 12,597.12", used("calculate"))) == []


def test_every_kind_of_problem_is_reported() -> None:
    failed_tool = used("calculate", status="error")
    search = used("web_search", artifact=[{"title": "", "href": "https://x", "body": ""}])
    problems = check(CASE, "research", turn("No idea", failed_tool, search))
    assert problems == [
        "missing: 12597", "wrong agent: research", "calculate was not used successfully", "no source link",
    ]


def test_a_case_runs_through_the_whole_graph() -> None:
    case = Case(question="6*7?", agent="math", must_match=["42"], tool="calculate")
    replies = [tool_call("calculate", expression="6*7"), AIMessage("42")]
    llm = ScriptedLLM(routes=[to("math")], replies=replies)
    result = run_case(build_graph(llm), case)
    assert result.problems == []
    assert "**1 of 1** answers passed" in build_report([result], "m")


def test_an_outage_counts_as_a_failure() -> None:
    llm = ScriptedLLM(routes=[RuntimeError("down")] * 4)
    result = run_case(build_graph(llm), CASE, lambda seconds: None)
    assert result.seconds is None
    assert "no answer" in result.problems[0]


def test_sample_files_stay_out_of_the_users_documents(monkeypatch, tmp_path, capsys) -> None:
    database = tmp_path / "documents.db"
    monkeypatch.setenv("MEMORY_BACKEND", "sqlite")
    monkeypatch.setenv("DOCUMENTS_PATH", str(database))
    monkeypatch.setattr("sys.argv", ["answers", "--agent", "documents", "--delay", "0"])
    monkeypatch.setattr("sys.stdout.reconfigure", lambda **kwargs: None, raising=False)
    case = Case(
        question="rent?", agent="documents", must_match=["100"], tool="search_documents",
        files=["supply_agreement.pdf"],
    )  # fmt: skip
    llm = ScriptedLLM(
        routes=[to("documents")], replies=[tool_call("search_documents", query="rent"), AIMessage("100")]
    )
    monkeypatch.setattr(answers, "read_cases", lambda path, case_type: [case])
    monkeypatch.setattr(answers, "get_llm", lambda settings: llm)
    monkeypatch.setattr(answers, "get_backup_llm", lambda settings: None)
    assert answers.main() == 0  # the tool found the file
    assert not database.exists()
