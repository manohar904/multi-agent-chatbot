import re
import sqlite3
from io import BytesIO
from pathlib import Path
from threading import Lock

import numpy as np
import pytest
from docx import Document as WordFile
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.runnables import RunnableLambda
from pypdf import PdfWriter

from app.chat import thread_config
from app.documents import reader
from app.documents import store as store_module
from app.documents.embedder import LocalEmbedder
from app.documents.reader import DocumentError, read_chunks
from app.documents.store import Document, DocumentStore, get_document_store
from app.graph import build_graph
from app.tools import documents
from app.tools.documents import make_summarize_document, read_document, search_documents
from evals.common import read_cases
from evals.retrieval import CASES_FILE, Case, rank_of_answer
from tests.conftest import ScriptedLLM, WordEmbedder, to, tool_call

SAMPLE = Path(__file__).parents[1] / "evals" / "files" / "supply_agreement.pdf"


@pytest.fixture
def store() -> DocumentStore:
    return get_document_store()


def blank_pdf(password: str = "") -> bytes:
    writer, buffer = PdfWriter(), BytesIO()
    writer.add_blank_page(width=100, height=100)
    if password:
        writer.encrypt(password, algorithm="RC4-128")
    writer.write(buffer)
    return buffer.getvalue()


def test_pdf_chunks_keep_their_page_numbers() -> None:
    chunks = read_chunks(SAMPLE.name, SAMPLE.read_bytes())
    warranty = next(chunk for chunk in chunks if "eighteen (18) months" in " ".join(chunk.text.split()))
    assert warranty.page == 2
    assert {chunk.page for chunk in chunks} == {1, 2}


@pytest.mark.parametrize(
    ("name", "data", "message"),
    [
        ("a.exe", b"x", "can't be read"),
        ("a.pdf", b"not a pdf", "damaged"),
        ("a.pdf", blank_pdf(), "no readable text"),
        ("a.pdf", blank_pdf("secret"), "password-protected"),
        ("a.docx", b"not a word file", "not a real Word file"),
        ("a.txt", b"  \n ", "no readable text"),
        ("a.txt", b"\xff\xfe\x00", "UTF-8"),
        ("a.txt", b"x" * (reader.MAX_FILE_MB * 1024 * 1024 + 1), "larger than"),
    ],
)
def test_unusable_files_are_explained(name: str, data: bytes, message: str) -> None:
    with pytest.raises(DocumentError, match=message):
        read_chunks(name, data)


def test_search_finds_the_matching_document(store: DocumentStore) -> None:
    store.add("t", "cats.txt", b"Cats sleep for most of the day.")
    store.add("t", "rent.txt", b"The rent is due on the first of the month.")
    assert store.search("t", "When is the rent due?")[0].label == "rent.txt"


def test_conversations_cannot_see_each_others_documents(store: DocumentStore) -> None:
    store.add("mine", "a.txt", b"secret plan")
    assert store.search("other", "secret plan") == []
    assert store.documents("other") == []
    assert store.passages("other", "a.txt") == []
    store.remove("other", "a.txt")
    assert store.documents("mine") == [Document("a.txt", None)]


def test_uploading_again_replaces_and_removing_deletes(store: DocumentStore) -> None:
    store.add("t", "a.txt", b"old text")
    store.add("t", "a.txt", b"new words")
    assert [p.text for p in store.passages("t", "a.txt")] == ["new words"]
    store.remove("t", "a.txt")
    assert store.search("t", "old new text words") == []


@pytest.mark.parametrize("query", ['"', "a AND (b OR", "NEAR/2 *", "", "रेंट"])
def test_odd_queries_do_not_break_the_keyword_search(store: DocumentStore, query: str) -> None:
    store.add("t", "a.txt", b"some text")
    assert len(store.search("t", query)) == 1


def test_documents_survive_a_restart(tmp_path: Path) -> None:
    for _ in range(2):
        disk = DocumentStore(WordEmbedder(), tmp_path / "data" / "d.db")
        if not disk.documents("t"):
            disk.add("t", "a.txt", b"kept on disk")
        assert disk.search("t", "kept")[0].text == "kept on disk"
        disk.close()


@pytest.mark.parametrize("name", [SAMPLE.name, "software_license_agreement.txt"])
def test_a_long_document_is_read_in_parts(store: DocumentStore, monkeypatch: pytest.MonkeyPatch, name: str) -> None:
    store.add("t", name, (SAMPLE.parent / name).read_bytes())
    monkeypatch.setattr("app.tools.documents.MAX_READ_CHARS", 1500)
    parts, following = [], 1
    while following:
        args = {"file_name": name, "first_passage": following}
        parts.append(read_document.invoke(args, thread_config("t")))
        more = re.search(r"Continue with first_passage=(\d+)", parts[-1])
        assert not more or int(more[1]) > following  # always moves forward
        following = int(more[1]) if more else None
    assert len(parts) > 1
    for passage in store.passages("t", name):
        assert sum(passage.text in part for part in parts) == 1


def test_reading_can_start_at_a_page(store: DocumentStore) -> None:
    store.add("t", SAMPLE.name, SAMPLE.read_bytes())
    rest = read_document.invoke({"file_name": SAMPLE.name, "first_page": 2}, thread_config("t"))
    assert f"[{SAMPLE.name}, p. 2]" in rest
    assert f"[{SAMPLE.name}, p. 1]" not in rest


def test_a_failed_model_download_is_explained(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def fail(*args, **kwargs):
        raise ValueError("Could not load model from any source.")

    monkeypatch.setattr("fastembed.TextEmbedding", fail)
    disk = DocumentStore(LocalEmbedder(tmp_path))
    with pytest.raises(DocumentError, match="internet connection"):
        disk.add("t", "a.txt", b"text")
    assert disk.documents("t") == []


def test_tools_explain_missing_documents(store: DocumentStore) -> None:
    with pytest.raises(ValueError, match="no documents"):
        search_documents.invoke({"query": "q"}, thread_config("empty"))
    store.add("t", "a.txt", b"x")
    with pytest.raises(ValueError, match=r"Uploaded files: a\.txt"):
        read_document.invoke({"file_name": "b.txt"}, thread_config("t"))


def test_the_agent_searches_only_its_own_conversation(store: DocumentStore) -> None:
    store.add("t", "mine.txt", b"rent is 100")
    store.add("other", "theirs.txt", b"rent is 999")
    llm = ScriptedLLM(routes=[to("documents")], replies=[tool_call("search_documents", query="rent"), AIMessage("100")])
    result = build_graph(llm).invoke({"messages": [HumanMessage("rent?")]}, thread_config("t"))
    [found] = [m.text for m in result["messages"] if isinstance(m, ToolMessage)]
    assert "rent is 100" in found
    assert "999" not in found
    for prompt in (llm._router_inputs[0][0], llm._agent_inputs[0][0]):
        assert "Uploaded files: mine.txt." in prompt.text


def test_the_retrieval_cases_match_the_sample_files(store: DocumentStore) -> None:
    for file in SAMPLE.parent.iterdir():
        store.add("t", file.name, file.read_bytes())
    for case in read_cases(CASES_FILE, Case):
        assert rank_of_answer(case, store.passages("t", case.document)), case.question


def word_file() -> bytes:
    document, buffer = WordFile(), BytesIO()
    document.add_paragraph("Fees are listed below.")
    table = document.add_table(rows=1, cols=2)
    table.rows[0].cells[0].text, table.rows[0].cells[1].text = "Setup", "500"
    document.add_paragraph("Fees are due in June.")
    document.save(buffer)
    return buffer.getvalue()


def test_word_files_keep_paragraphs_and_tables_in_order() -> None:
    [chunk] = read_chunks("fees.DOCX", word_file())
    assert chunk.text == "Fees are listed below.\nSetup | 500\nFees are due in June."
    assert chunk.page is None


def test_a_word_file_that_unpacks_too_large_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(reader, "MAX_UNPACKED_MB", 0)
    with pytest.raises(DocumentError, match="too large when unpacked"):
        read_chunks("a.docx", word_file())


class NoteTaker:
    """A fake model for the summary tool: it answers with the first source label it was shown."""

    def __init__(self) -> None:
        self.calls: list[str] = []
        self._lock = Lock()

    def __call__(self, messages) -> AIMessage:
        system, text = messages[0].text, messages[1].text
        with self._lock:
            self.calls.append(system)
        first_label = re.match(r"\[([^\]]+)\]", text)[1]
        return AIMessage(f"- note from {first_label}")

    @property
    def model(self) -> RunnableLambda:
        return RunnableLambda(self)


def summarize(name: str, notes: NoteTaker, focus: str = "") -> str:
    tool = make_summarize_document(notes.model, None)
    return tool.invoke({"file_name": name, "focus": focus}, thread_config("t"))


def test_a_short_document_is_returned_whole(store: DocumentStore) -> None:
    store.add("t", "notes.txt", b"The rent is 100.")
    notes = NoteTaker()
    assert summarize("notes.txt", notes) == "[notes.txt]\nThe rent is 100."
    assert notes.calls == []  # no model call needed


def test_a_long_document_gets_notes_on_every_part_in_order(store: DocumentStore, monkeypatch) -> None:
    monkeypatch.setattr(documents, "MAX_READ_CHARS", 1000)
    monkeypatch.setattr(documents, "PART_CHARS", 1000)
    store.add("t", SAMPLE.name, SAMPLE.read_bytes())
    pages = [p.page for p in store.passages("t", SAMPLE.name)]
    notes = NoteTaker()

    result = summarize(SAMPLE.name, notes, focus="payment terms")
    found = re.findall(r"Part (\d+) of (\d+)(?: \(pages? ([\d-]+)\))?:\n- note from (.+)", result)
    assert len(found) == len(notes.calls) > 1
    assert [int(number) for number, *_ in found] == list(range(1, len(found) + 1))  # in order
    assert found[0][2].startswith("1") and found[-1][2].endswith(str(pages[-1]))
    assert all("Pay most attention to: payment terms" in call for call in notes.calls)
    assert "Only the first" not in result


def test_a_very_long_document_says_what_was_left_out(store: DocumentStore, monkeypatch) -> None:
    monkeypatch.setattr(documents, "MAX_READ_CHARS", 10)
    monkeypatch.setattr(documents, "PART_CHARS", 10)
    monkeypatch.setattr(documents, "MAX_PARTS", 2)
    store.add("t", "notes.txt", "\n\n".join(f"Paragraph {i} " * 100 for i in range(5)).encode())
    notes = NoteTaker()
    result = summarize("notes.txt", notes)
    assert len(notes.calls) == 2
    total = len(store.passages("t", "notes.txt"))
    assert total > 2
    assert f"Part 1 of {total}:\n- note from notes.txt" in result  # files without pages show no pages
    assert f"Part 3 of {total}" not in result
    assert result.endswith(f"(Only the first 2 of {total} parts were covered.)")


def test_the_summary_tool_explains_a_missing_file(store: DocumentStore) -> None:
    with pytest.raises(ValueError, match="no such file"):
        make_summarize_document(NoteTaker().model, None).func("a.txt", thread_config("t"))


def test_the_document_agent_summarizes_with_the_graph_model(store: DocumentStore) -> None:
    store.add("t", "notes.txt", b"The rent is 100.")
    llm = ScriptedLLM(
        routes=[to("documents")],
        replies=[tool_call("summarize_document", file_name="notes.txt"), AIMessage("Rent: 100 [notes.txt]")],
    )
    result = build_graph(llm).invoke({"messages": [HumanMessage("summarise my notes")]}, thread_config("t"))
    tool_result = next(m for m in result["messages"] if isinstance(m, ToolMessage))
    assert tool_result.status != "error"
    assert tool_result.text == "[notes.txt]\nThe rent is 100."


def scanned_copy(pdf: bytes) -> bytes:
    """Return a PDF with a picture of each page and no text, as a scanner makes."""
    import pypdfium2 as pdfium

    images = [page.render(scale=150 / 72).to_pil().convert("RGB") for page in pdfium.PdfDocument(pdf)]
    buffer = BytesIO()
    images[0].save(buffer, format="PDF", save_all=True, append_images=images[1:], resolution=150)
    return buffer.getvalue()


def text_and_blank_pdf() -> bytes:
    writer, buffer = PdfWriter(), BytesIO()
    writer.append(BytesIO(SAMPLE.read_bytes()), pages=[0])
    writer.add_blank_page(width=100, height=100)
    writer.write(buffer)
    return buffer.getvalue()


def test_scanned_pages_are_read_with_their_page_numbers() -> None:
    chunks = read_chunks("scan.pdf", scanned_copy(SAMPLE.read_bytes()))
    text = {page: " ".join(c.text for c in chunks if c.page == page) for page in {c.page for c in chunks}}
    assert "Brightforge Components Limited" in text[1]
    assert "sixty (60) days" in text[2]


def test_only_pages_without_text_are_recognised(monkeypatch: pytest.MonkeyPatch) -> None:
    asked = []

    def fake_ocr(data: bytes, page_numbers: list[int]) -> dict[int, str]:
        asked.extend(page_numbers)
        return {number: "Handwritten note: the rent is 100." for number in page_numbers}

    monkeypatch.setattr(reader, "read_scanned_pages", fake_ocr)
    chunks = read_chunks("mixed.pdf", text_and_blank_pdf())
    assert asked == [2]
    assert [c.page for c in chunks if "Handwritten" in c.text] == [2]
    assert any("Aldermoor" in c.text for c in chunks if c.page == 1)


def test_too_many_scanned_pages_are_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(reader, "MAX_SCANNED_PAGES", 0)
    with pytest.raises(DocumentError, match="1 scanned pages. At most 0"):
        read_chunks("a.pdf", blank_pdf())


def test_a_recognition_failure_is_explained(monkeypatch: pytest.MonkeyPatch) -> None:
    def broken(data: bytes, page_numbers: list[int]) -> dict[int, str]:
        raise reader.OcrError("model missing")

    monkeypatch.setattr(reader, "read_scanned_pages", broken)
    with pytest.raises(DocumentError, match="scanned pages of a.pdf could not be read: model missing"):
        read_chunks("a.pdf", blank_pdf())


class CountingEmbedder(WordEmbedder):
    """The test embedder under another model name, counting the passages it embeds."""

    def __init__(self, model_name: str) -> None:
        self.model_name = model_name
        self.embedded = 0

    def embed_passages(self, texts) -> np.ndarray:
        self.embedded += len(texts)
        return super().embed_passages(texts)


def test_vectors_are_rebuilt_when_the_search_model_changes(tmp_path: Path) -> None:
    path = tmp_path / "documents.db"
    first = DocumentStore(CountingEmbedder("model-a"), path)
    first.add("t", "lease.txt", b"The rent is 100 a month.")
    first.close()

    same = DocumentStore(CountingEmbedder("model-a"), path)
    assert same.search("t", "rent")
    assert same._embedder.embedded == 0  # nothing to rebuild
    same.close()

    changed = DocumentStore(CountingEmbedder("model-b"), path)
    assert changed.search("t", "rent")[0].text == "The rent is 100 a month."
    assert changed._embedder.embedded == 1
    changed.search("t", "rent")
    assert changed._embedder.embedded == 1  # only once
    changed.close()
    facts = sqlite3.connect(path).execute("SELECT value FROM facts").fetchall()
    assert facts == [("model-b",)]


def test_a_store_from_before_the_model_was_recorded_is_rebuilt(tmp_path: Path) -> None:
    path = tmp_path / "documents.db"
    old = DocumentStore(CountingEmbedder("model-a"), path)
    old.add("t", "lease.txt", b"The rent is 100 a month.")
    old._db.execute("DELETE FROM facts")  # as stores made by earlier versions
    old._db.commit()
    old.close()

    assert DocumentStore(CountingEmbedder(store_module.FIRST_MODEL), path).search("t", "rent")
    current = DocumentStore(CountingEmbedder("model-b"), path)
    current.search("t", "rent")
    assert current._embedder.embedded == 1


@pytest.mark.parametrize(
    ("languages", "model"),
    [("english", "BAAI/bge-small-en-v1.5"), ("multilingual", "google/embeddinggemma-300m")],
)
def test_the_language_setting_chooses_the_search_model(monkeypatch, languages: str, model: str) -> None:
    chosen = []
    monkeypatch.setattr(store_module, "LocalEmbedder", lambda cache_dir, model_name: chosen.append(model_name))
    monkeypatch.setenv("DOCUMENT_LANGUAGES", languages)
    get_document_store()
    assert chosen == [model]


def test_a_failed_download_names_the_size_of_the_model(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def fail(*args, **kwargs):
        raise ValueError("offline")

    monkeypatch.setattr("fastembed.TextEmbedding", fail)
    disk = DocumentStore(LocalEmbedder(tmp_path, "google/embeddinggemma-300m"))
    with pytest.raises(DocumentError, match="about 1,240 MB"):
        disk.add("t", "a.txt", b"text")
