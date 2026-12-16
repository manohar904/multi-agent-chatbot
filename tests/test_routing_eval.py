from app.agents.router import Route
from app.llm import LLMUnavailableError
from evals.common import MAX_ATTEMPTS
from evals.routing import Case, Result, accuracy, build_report, load_cases, run_case
from tests.conftest import ScriptedLLM, to


def case(expected: str = "math", **extra) -> Case:
    return Case(text="q", expected=expected, kind="clear", **extra)


def test_the_dataset_is_valid_and_covers_every_route() -> None:
    cases = load_cases()
    assert {c.expected for c in cases} == set(Route)
    assert len({c.model_dump_json() for c in cases}) == len(cases)
    assert all(bool(c.history) == (c.kind == "follow-up") for c in cases)


def test_the_router_sees_the_earlier_messages() -> None:
    llm = ScriptedLLM(routes=[to("math")])
    past = [{"role": "user", "content": "a"}, {"role": "assistant", "content": "b"}]
    assert run_case(llm, case(history=past)).correct
    seen = [(m.type, m.text) for m in llm._router_inputs[0][1:]]
    assert seen == [("human", "a"), ("ai", "b"), ("human", "q")]


def test_a_temporary_failure_is_retried() -> None:
    waits: list[float] = []
    result = run_case(ScriptedLLM(routes=[RuntimeError("down"), to("math")]), case(), waits.append)
    assert result.correct
    assert len(waits) == 1


def test_outages_are_not_counted_as_mistakes() -> None:
    down = [LLMUnavailableError("down")] * MAX_ATTEMPTS
    failed = run_case(ScriptedLLM(routes=down), case(), lambda seconds: None)
    assert failed.actual is None
    assert accuracy([failed, Result(case(), "math", "")]) == 1.0
    assert accuracy([failed]) == 0.0


def test_the_report_shows_the_score_and_the_mistakes() -> None:
    mistake = Result(case("travel"), "research", "Asks a fact.")
    report = build_report([Result(case(), "math", ""), mistake], "m")
    assert "**50.0%** correct (1 of 2 messages)" in report
    assert "| travel | 0 of 1 |" in report
    assert "expected travel, got research. Asks a fact." in report
