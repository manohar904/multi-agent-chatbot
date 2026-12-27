from datetime import datetime
from io import BytesIO

import pytest
from langchain_core.messages import AIMessage, HumanMessage
from openpyxl import Workbook

from app.chat import thread_config
from app.documents.reader import DocumentError, read_document
from app.documents.store import get_document_store
from app.documents.tables import MAX_ROWS, to_number
from app.graph import build_graph
from app.numbers import NOTE
from app.tools.tables import analyze_table
from tests.conftest import ScriptedLLM, to, tool_call

SALES = [
    ("Region", "Month", "Amount", "Date"),
    ("North", "March", 1200, datetime(2026, 3, 1)),
    ("South", "March", 800.5, datetime(2026, 3, 9)),
    ("North", "April", 1500, datetime(2026, 4, 2)),
    (None, None, None, None),  # a blank row in the middle
    ("East", "April", "n/a", datetime(2026, 4, 20)),
]


def workbook(**sheets: list[tuple]) -> bytes:
    book = Workbook()
    book.remove(book.active)
    for title, rows in sheets.items():
        sheet = book.create_sheet(title)
        for row in rows:
            sheet.append(row)
    buffer = BytesIO()
    book.save(buffer)
    return buffer.getvalue()


@pytest.fixture
def sales() -> str:
    staff = [("Name", "Team"), ("Asha", "North"), ("Ravi", "South")]
    get_document_store().add("t", "sales.xlsx", workbook(Sales=SALES, Staff=staff, Empty=[]))
    return "sales.xlsx"


def analyze(**args) -> str:
    return analyze_table.invoke({"file_name": "sales.xlsx", **args}, thread_config("t"))


def test_sheets_become_tables_and_searchable_rows() -> None:
    chunks, tables = read_document("sales.xlsx", workbook(Sales=SALES, Empty=[]))
    assert [t.sheet for t in tables] == ["Sales"]  # the empty sheet is left out
    assert tables[0].columns == ["Region", "Month", "Amount", "Date"]
    assert tables[0].numbers == [2, 3, 4, 6]  # the spreadsheet's own row numbers
    assert chunks[0].text.startswith("Sheet Sales, rows 2-6:\nRow 2: Region: North | Month: March | Amount: 1200")
    assert "Date: 2026-03-01" in chunks[0].text


def test_csv_files_with_semicolons_and_windows_encoding_are_read() -> None:
    data = "Item;Price\nCafé;€1.200,50\nTea;3\n".encode("cp1252")
    _, [table] = read_document("prices.csv", data)
    assert table.sheet is None
    assert table.rows == [["Café", "€1.200,50"], ["Tea", "3"]]


@pytest.mark.parametrize(
    ("cell", "number"),
    [(1200, 1200), ("1,200", 1200), ("$1,200.50", 1200.5), ("12%", 12), ("(300)", -300), (" 7 ", 7)],
)
def test_numbers_are_read_from_cells(cell, number: float) -> None:
    assert to_number(cell) == number


@pytest.mark.parametrize("cell", ["1,5", "n/a", "", None, True, "12 apples"])
def test_other_cells_are_not_numbers(cell) -> None:
    assert to_number(cell) is None


def test_describe_lists_sheets_columns_and_examples(sales) -> None:
    result = analyze()
    assert "sales.xlsx, sheet Sales: 4 rows. Columns:" in result
    assert "- Amount (numbers, 4 filled, from 800.5 to 1,500; 1 is not a number)" in result
    assert "- Region (text, 4 filled, such as North, South, East)" in result
    assert "sales.xlsx, sheet Staff: 2 rows." in result


def test_sums_and_averages_cover_every_row_and_say_what_was_skipped(sales) -> None:
    assert analyze(operation="sum", column="amount") == (
        "sales.xlsx, sheet Sales: 4 of 4 rows.\nSum of Amount: 3,500.5 (1 value that is not a number was skipped)"
    )
    where = [{"column": "Region", "value": "north"}]
    assert analyze(operation="average", column="Amount", where=where).endswith("Average of Amount: 1,350")


def test_groups_are_largest_first(sales) -> None:
    result = analyze(operation="sum", column="Amount", group_by="Region")
    assert result.splitlines()[1:] == [
        "- North: 2,700",
        "- South: 800.5",
        "- East: no numbers in Amount (1 value that is not a number was skipped)",
    ]


def test_max_shows_the_row_and_dates_compare_as_text(sales) -> None:
    result = analyze(operation="max", column="Amount", where=[{"column": "Date", "op": ">=", "value": "2026-03-05"}])
    assert "3 of 4 rows where Date >= 2026-03-05" in result
    assert "Max of Amount: 1,500" in result and "Row 4: Region: North | Month: April" in result


def test_rows_and_distinct_values(sales) -> None:
    assert "Row 6: Region: East" in analyze(
        operation="rows", where=[{"column": "Amount", "op": "contains", "value": "N/A"}]
    )
    assert analyze(operation="distinct", column="Month").endswith("2 different values of Month: March (2), April (2)")


def test_the_sheet_is_found_from_its_columns(sales) -> None:
    result = analyze(operation="count", where=[{"column": "Team", "value": "North"}])
    assert result == "sales.xlsx, sheet Staff: 1 of 2 rows where Team = North.\n1 row"


@pytest.mark.parametrize(
    ("args", "message"),
    [
        ({"operation": "sum", "column": "Profit"}, "Name the sheet: these sheets exist: Sales, Staff"),
        ({"operation": "sum", "column": "Profit", "sheet": "Sales"}, "No column 'Profit' in Sales. Columns: Region"),
        ({"operation": "sum", "sheet": "Sales"}, "sum needs a column"),
        ({"sheet": "Costs"}, "No sheet Costs"),
    ],
)
def test_mistakes_are_explained(sales, args: dict, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        analyze_table.func(thread_config("t"), "sales.xlsx", **args)


def test_other_documents_are_not_tables() -> None:
    get_document_store().add("t", "notes.txt", b"The rent is 100.")
    with pytest.raises(ValueError, match="not an uploaded spreadsheet"):
        analyze_table.func(thread_config("t"), "notes.txt")


def test_removing_a_spreadsheet_removes_its_tables(sales) -> None:
    get_document_store().remove("t", "sales.xlsx")
    assert get_document_store().tables("t", "sales.xlsx") == []


@pytest.mark.parametrize(
    ("data", "message"),
    [
        (b"not a zip file", "damaged, password-protected or not a real Excel file"),
        (workbook(Big=[("n",)] + [(i,) for i in range(MAX_ROWS + 1)]), "more than 20,000 rows"),
        (workbook(Blank=[]), "has no rows with data"),
    ],
)
def test_unusable_spreadsheets_are_explained(data: bytes, message: str) -> None:
    with pytest.raises(DocumentError, match=message):
        read_document("book.xlsx", data)


def test_calculated_totals_are_not_flagged_as_missing_from_the_file(sales) -> None:
    llm = ScriptedLLM(
        routes=[to("documents")],
        replies=[tool_call("analyze_table", file_name="sales.xlsx", operation="sum", column="Amount"),
                 AIMessage("The total is 3,500.5, and 9,999 is made up [sales.xlsx].")],
    )  # fmt: skip
    result = build_graph(llm).invoke({"messages": [HumanMessage("total amount?")]}, thread_config("t"))
    assert result["messages"][-1].text.endswith(NOTE.format(numbers="9,999"))


def test_groups_can_be_parts_of_a_date(sales) -> None:
    result = analyze(operation="sum", column="Amount", group_by="date", period="month")
    assert result.splitlines() == [
        "sales.xlsx, sheet Sales: 4 of 4 rows, by month of Date:",
        "- March 2026: 2,000.5",
        "- April 2026: 1,500",
    ]
    assert "- Sunday: 1,200" in analyze(operation="sum", column="Amount", group_by="Date", period="weekday")


def test_a_rounded_result_is_not_flagged(sales) -> None:
    llm = ScriptedLLM(
        routes=[to("documents")],
        replies=[tool_call("analyze_table", file_name="sales.xlsx", operation="average", column="Amount"),
                 AIMessage("The average is 1,166.83, about 1,167 [sales.xlsx].")],
    )  # fmt: skip
    result = build_graph(llm).invoke({"messages": [HumanMessage("average amount?")]}, thread_config("t"))
    assert result["messages"][-1].text == "The average is 1,166.83, about 1,167 [sales.xlsx]."


def test_no_tool_offers_an_empty_choice() -> None:
    """Gemini rejects a tool whose parameters allow "" as one of a list of values."""
    from langchain_core.utils.function_calling import convert_to_openai_tool

    from app.agents.registry import AGENTS

    def enums(schema) -> list:
        if isinstance(schema, dict):
            return [*schema.get("enum", []), *(e for value in schema.values() for e in enums(value))]
        return [e for value in schema for e in enums(value)] if isinstance(schema, list) else []

    for agent in AGENTS.values():
        for tool in agent.tools_for(ScriptedLLM()):
            assert "" not in enums(convert_to_openai_tool(tool)), tool.name


def test_search_covers_the_first_rows_and_describe_says_so(monkeypatch) -> None:
    from app.documents import tables

    monkeypatch.setattr(tables, "MAX_SEARCHED_ROWS", 3)
    monkeypatch.setattr("app.tools.tables.MAX_SEARCHED_ROWS", 3)
    data = workbook(Sales=SALES, More=[("Name",), ("Asha",), ("Ravi",)])
    chunks, _ = read_document("sales.xlsx", data)
    assert "Row 4:" in chunks[-1].text and "Row 6" not in "".join(c.text for c in chunks)
    get_document_store().add("t", "sales.xlsx", data)
    assert analyze().endswith(
        "search_documents finds only the first 3 rows of this file. To find other rows, use operation rows with where."
    )
    assert "Row 6: Region: East" in analyze(
        operation="rows", sheet="Sales", where=[{"column": "Region", "value": "East"}]
    )


def test_csv_dates_can_be_filtered_and_grouped_by_month() -> None:
    data = b"Date,Amount\n28/02/2026,100\n01/03/2026,50\n15/03/2026,25\n"
    get_document_store().add("t", "orders.csv", data)
    described = analyze_table.invoke({"file_name": "orders.csv"}, thread_config("t"))
    assert "- Date (dates, 3 filled, from 2026-02-28 to 2026-03-15; read as day/month/year)" in described
    by_month = analyze_table.invoke(
        {"operation": "sum", "column": "Amount", "group_by": "Date", "period": "month"}, thread_config("t")
    )
    assert by_month.splitlines()[1:] == ["- February 2026: 100", "- March 2026: 75"]


def test_the_date_order_setting_decides_unclear_dates(monkeypatch) -> None:
    from app.config import get_settings

    monkeypatch.setenv("DATE_ORDER", "month_first")
    get_settings.cache_clear()
    _, [table] = read_document("orders.csv", b"Date,Amount\n01/03/2026,100\n")
    assert table.rows == [["2026-01-03", "100"]]
    assert "a guess from DATE_ORDER" in table.date_notes["Date"]


def test_the_only_spreadsheet_is_used_when_no_file_is_named(sales) -> None:
    assert analyze_table.invoke({"operation": "count", "sheet": "Sales"}, thread_config("t")).startswith("sales.xlsx")
    get_document_store().add("t", "notes.txt", b"The rent is 100.")  # not a spreadsheet, so still only one
    assert analyze_table.invoke({"operation": "count", "sheet": "Sales"}, thread_config("t")).startswith("sales.xlsx")
    get_document_store().add("t", "costs.csv", b"Item,Cost\nTea,3\n")
    with pytest.raises(ValueError, match="several spreadsheets are uploaded: sales.xlsx, costs.csv"):
        analyze_table.func(thread_config("t"), operation="count")
    with pytest.raises(ValueError, match="No spreadsheet is uploaded"):
        analyze_table.func(thread_config("other"), operation="count")


def test_a_store_from_before_date_notes_still_opens(tmp_path) -> None:
    import sqlite3

    from app.documents.store import DocumentStore
    from tests.conftest import WordEmbedder

    path = tmp_path / "documents.db"
    old = sqlite3.connect(path)
    old.execute(
        "CREATE TABLE tables (id INTEGER PRIMARY KEY, document_id INTEGER NOT NULL, sheet TEXT, "
        "columns TEXT NOT NULL, rows TEXT NOT NULL, numbers TEXT NOT NULL)"
    )
    old.close()
    store = DocumentStore(WordEmbedder(), path)
    store.add("t", "costs.csv", b"Date,Cost\n25/03/2026,3\n")
    assert store.tables("t", "costs.csv")[0].date_notes == {"Date": "read as day/month/year"}
    store.close()


def test_the_model_can_leave_out_the_file_name(sales) -> None:
    llm = ScriptedLLM(
        routes=[to("documents")],
        replies=[tool_call("analyze_table", operation="sum", column="Amount", sheet="Sales"), AIMessage("3,500.5")],
    )
    result = build_graph(llm).invoke({"messages": [HumanMessage("total amount?")]}, thread_config("t"))
    tool_result = next(m for m in result["messages"] if m.type == "tool")
    assert tool_result.status != "error" and "Sum of Amount: 3,500.5" in tool_result.text
