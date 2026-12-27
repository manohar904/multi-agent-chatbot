import pytest
from langchain_core.messages import AIMessage, HumanMessage

from app.chat import thread_config
from app.documents.store import get_document_store
from app.graph import build_graph
from app.numbers import NOTE, unfound_numbers
from tests.conftest import ScriptedLLM, to, tool_call

SEARCH = tool_call("search_documents", query="inspection")
LOG = b"Inspection 30 found a 40 cm crack. The budget rose from 12,500 to 18,000 on 03 March 2026."


@pytest.mark.parametrize(
    "answer",
    [
        "A 40 cm crack was found in inspection 30 [site_log.txt, p. 7].",  # page numbers aren't text
        "The budget rose from $12,500.00 to 18000 on 3 March 2026.",  # written differently
        "1. Inspection 30\n2. The crack was 40 cm",  # list numbers
        "site_log2025.txt says the crack was 40 cm.",  # a file name
    ],
)
def test_numbers_from_the_document_are_not_flagged(answer: str) -> None:
    assert unfound_numbers(answer, LOG.decode(), ["site_log2025.txt"]) == []


def test_numbers_missing_from_the_document_are_flagged_once_in_order() -> None:
    answer = "Inspections 1–584 were routine. Inspection 31 found a 45 cm crack. 584 in all."
    assert unfound_numbers(answer, LOG.decode()) == ["1", "584", "31", "45"]


def run(answer: str, tools: list[AIMessage], question: str = "summarise my log") -> str:
    llm = ScriptedLLM(routes=[to("documents")], replies=[*tools, AIMessage(answer)])
    result = build_graph(llm).invoke({"messages": [HumanMessage(question)]}, thread_config("t"))
    return result["messages"][-1].text


def test_the_document_agent_flags_invented_numbers() -> None:
    get_document_store().add("t", "site_log.txt", LOG)
    answer = run("Inspections 1–584 were routine. A 40 cm crack [site_log.txt].", [SEARCH])
    assert answer.endswith("\n\n" + NOTE.format(numbers="1, 584"))


def test_numbers_from_the_question_are_not_flagged() -> None:
    get_document_store().add("t", "site_log.txt", LOG)
    answer = run("Inspection 31 isn't in the log.", [SEARCH], "what about inspection 31?")
    assert answer == "Inspection 31 isn't in the log."


def test_an_answer_without_document_tools_is_not_checked() -> None:
    get_document_store().add("t", "site_log.txt", LOG)
    assert run("Ask me about page 99.", []) == "Ask me about page 99."


def test_a_long_list_of_numbers_is_shortened() -> None:
    get_document_store().add("t", "site_log.txt", LOG)
    answer = run("Figures: 101 102 103 104 105 106 107.", [SEARCH])
    assert answer.endswith(NOTE.format(numbers="101, 102, 103, 104, 105, …"))


def test_rounded_numbers_count_as_found() -> None:
    assert unfound_numbers("About 1,216.70, or 1,217, or 1216.7.", "The average is 1216.6996.") == []
    assert unfound_numbers("It was 1,216.71.", "The average is 1216.6996.") == ["1,216.71"]
