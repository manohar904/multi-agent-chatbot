"""Works out totals, averages, counts and lists over every row of an uploaded spreadsheet.

The model chooses the operation, column and filters; the code does the arithmetic. A search
returns only a few rows, so an answer added up from search results would usually be wrong.
"""

import re
from collections import defaultdict
from collections.abc import Callable, Sequence
from datetime import date
from pathlib import PurePath
from statistics import fmean
from typing import Literal

from langchain_core.runnables import RunnableConfig
from langchain_core.tools import tool
from pydantic import BaseModel

from app.documents.reader import SPREADSHEET_TYPES
from app.documents.store import get_document_store
from app.documents.tables import MAX_SEARCHED_ROWS, Cell, Table, to_number

MAX_GROUPS = 50
MAX_LISTED_ROWS = 30
EXAMPLE_ROWS = 3

Operation = Literal["describe", "count", "sum", "average", "min", "max", "distinct", "rows"]
Comparison = Literal["=", "!=", ">", ">=", "<", "<=", "contains"]
# Gemini rejects an empty string among a parameter's allowed values, so "no period" is None.
Period = Literal["year", "month", "weekday"]

_ISO_DATE = re.compile(r"\d{4}-\d{2}-\d{2}")


class Condition(BaseModel):
    """Keep only the rows where this holds, such as Region = North or Amount > 500."""

    column: str
    op: Comparison = "="
    value: str


@tool
def analyze_table(
    config: RunnableConfig,
    file_name: str = "",
    operation: Operation = "describe",
    column: str = "",
    where: list[Condition] | None = None,
    group_by: str = "",
    period: Period | None = None,
    sheet: str = "",
) -> str:
    """Calculate over every row of an uploaded spreadsheet (.xlsx or .csv).

    file_name can be left out when only one spreadsheet is uploaded.
    Start with operation "describe" to see the sheets, columns and example rows. Then:
    count, sum, average, min or max of a column; distinct values of a column with how often each
    appears; or rows, to list the matching rows. where keeps only matching rows, and all its
    conditions must hold. group_by gives one result for each value of another column, such as
    the sum of Amount for each Region. If group_by is a date column, period groups by the date's
    year, month or weekday instead. Dates are written like 2026-03-01, so compare with that form.
    """
    thread_id = config["configurable"]["thread_id"]
    file_name = file_name or _only_spreadsheet(thread_id)
    tables = get_document_store().tables(thread_id, file_name)
    if not tables:
        raise ValueError(f"{file_name} is not an uploaded spreadsheet. Use search_documents for other files.")
    if operation == "describe":
        chosen = [_pick(tables, sheet, [])] if sheet else tables
        result = "\n\n".join(_describe(table, file_name) for table in chosen)
        if sum(len(table.rows) for table in tables) > MAX_SEARCHED_ROWS:
            result += (
                f"\n\nsearch_documents finds only the first {MAX_SEARCHED_ROWS:,} rows of this file. "
                "To find other rows, use operation rows with where."
            )
        return result

    conditions = where or []
    needed = [c.column for c in conditions] + [name for name in (column, group_by) if name]
    table = _pick(tables, sheet, needed)
    if operation not in ("count", "rows") and not column:
        raise ValueError(f"{operation} needs a column. Columns: {', '.join(table.columns)}")
    rows = [(n, row) for n, row in zip(table.numbers, table.rows, strict=True) if _matches(table, row, conditions)]
    scope = f"{table.describe_sheet(file_name)}: {len(rows):,} of {len(table.rows):,} rows" + _conditions_text(
        conditions
    )
    if operation == "rows":
        return f"{scope}.\n" + _list_rows(table, rows)
    if not group_by:
        return f"{scope}.\n" + _calculate(table, operation, column, rows)
    by = f"{period} of {_column(table, group_by)}" if period else _column(table, group_by)
    lines = [f"{scope}, by {by}:"]
    groups: dict[str, list[tuple[int, list[Cell]]]] = defaultdict(list)
    for number, row in rows:
        cell = row[_index(table, group_by)]
        groups[_date_part(cell, period) if period else _label(cell)].append((number, row))
    results = {name: _calculate(table, operation, column, members, brief=True) for name, members in groups.items()}
    order = sorted(results, key=lambda name: _sort_key(results[name]), reverse=True)  # largest first
    lines += [f"- {name}: {results[name]}" for name in order[:MAX_GROUPS]]
    if len(order) > MAX_GROUPS:
        lines.append(f"({len(order) - MAX_GROUPS} more groups not shown.)")
    return "\n".join(lines)


def _calculate(
    table: Table, operation: str, column: str, rows: Sequence[tuple[int, list[Cell]]], brief: bool = False
) -> str:
    if operation == "count":
        return _count(len(rows), "row", "rows")
    index = _index(table, column)
    name = table.columns[index]
    if operation == "distinct":
        counts: dict[str, int] = defaultdict(int)
        for _, row in rows:
            counts[_label(row[index])] += 1
        ranked = sorted(counts.items(), key=lambda item: -item[1])
        shown = ", ".join(f"{value} ({count})" for value, count in ranked[:MAX_GROUPS])
        more = f", and {len(ranked) - MAX_GROUPS} more" if len(ranked) > MAX_GROUPS else ""
        return f"{len(ranked):,} different values of {name}: {shown}{more}"

    numbers = [(n, row, value) for n, row in rows if (value := to_number(row[index])) is not None]
    skipped = sum(row[index] is not None for _, row in rows) - len(numbers)
    note = (
        f" ({_count(skipped, 'value that is not a number was', 'values that are not numbers were')} skipped)"
        if skipped
        else ""
    )
    if not numbers:
        return f"no numbers in {name}{note}"
    values = [value for *_, value in numbers]
    if operation in ("sum", "average"):
        result = sum(values) if operation == "sum" else fmean(values)
        return f"{_number(result)}" if brief else f"{operation.title()} of {name}: {_number(result)}{note}"
    pick: Callable = min if operation == "min" else max
    best = pick(values)
    if brief:
        return _number(best)
    found = [(n, row) for n, row, value in numbers if value == best]
    where = _count(len(found), "row", "rows")
    return f"{operation.title()} of {name}: {_number(best)}{note}, in {where}:\n" + _list_rows(table, found)


def _pick(tables: list[Table], sheet: str, columns: list[str]) -> Table:
    """Choose the sheet: the one named, the only one, or the only one with all these columns."""
    if sheet:
        for table in tables:
            if (table.sheet or "").casefold() == sheet.strip().casefold():
                return table
        raise ValueError(f"No sheet {sheet}. Sheets: {', '.join(t.sheet or 'the only one' for t in tables)}")
    if len(tables) == 1:
        return tables[0]
    fitting = [t for t in tables if all(_find(t, c) is not None for c in columns)]
    if len(fitting) == 1:
        return fitting[0]
    names = ", ".join(t.sheet or "" for t in (fitting or tables))
    raise ValueError(f"Name the sheet: these sheets {'have those columns' if fitting else 'exist'}: {names}")


def _find(table: Table, column: str) -> int | None:
    wanted = " ".join(column.split()).casefold()
    return next((i for i, name in enumerate(table.columns) if name.casefold() == wanted), None)


def _index(table: Table, column: str) -> int:
    index = _find(table, column)
    if index is None:
        raise ValueError(f"No column {column!r} in {table.sheet or 'the file'}. Columns: {', '.join(table.columns)}")
    return index


def _column(table: Table, column: str) -> str:
    return table.columns[_index(table, column)]


def _matches(table: Table, row: list[Cell], conditions: Sequence[Condition]) -> bool:
    return all(_holds(row[_index(table, c.column)], c.op, c.value) for c in conditions)


def _holds(cell: Cell, op: str, value: str) -> bool:
    if op == "contains":
        return value.strip().casefold() in _label(cell).casefold()
    left, right = to_number(cell), to_number(value)
    if left is None or right is None:  # compare as text: names, and dates such as 2026-03-01
        if cell is None:
            return op == "!=" if value.strip() else op == "="
        left, right = _label(cell).casefold(), value.strip().casefold()
    match op:
        case "=":
            return left == right
        case "!=":
            return left != right
        case ">":
            return left > right
        case ">=":
            return left >= right
        case "<":
            return left < right
        case _:
            return left <= right


def _date_part(cell: Cell, period: str) -> str:
    """Return the year, month or weekday of a date such as 2026-03-01, which is how dates are stored."""
    try:
        day = date.fromisoformat(str(cell)[:10])
    except ValueError:
        return "(not a date)"
    return {"year": f"{day:%Y}", "month": f"{day:%B %Y}", "weekday": f"{day:%A}"}[period]


def _only_spreadsheet(thread_id: str) -> str:
    """Return the conversation's one spreadsheet, for a call that names no file."""
    names = [
        d.name
        for d in get_document_store().documents(thread_id)
        if PurePath(d.name).suffix.lower()[1:] in SPREADSHEET_TYPES
    ]
    if len(names) == 1:
        return names[0]
    if not names:
        raise ValueError("No spreadsheet is uploaded to this conversation. Use search_documents for other files.")
    raise ValueError(f"Give file_name: several spreadsheets are uploaded: {', '.join(names)}")


def _describe(table: Table, file_name: str) -> str:
    lines = [f"{table.describe_sheet(file_name)}: {len(table.rows):,} rows. Columns:"]
    for index, name in enumerate(table.columns):
        cells = [row[index] for row in table.rows if row[index] is not None]
        numeric = sum(to_number(cell) is not None for cell in cells)
        kind = "numbers" if cells and numeric > len(cells) / 2 else "text"
        if cells and all(isinstance(cell, str) and _ISO_DATE.match(cell) for cell in cells):
            kind = "dates"
            examples = f", from {min(cells)} to {max(cells)}"
            if note := table.date_notes.get(name):
                examples += f"; {note}"
        elif kind == "numbers":
            values = [v for cell in cells if (v := to_number(cell)) is not None]
            others = len(cells) - numeric
            examples = f", from {_number(min(values))} to {_number(max(values))}"
            examples += f"; {_count(others, 'is not a number', 'are not numbers')}" if others else ""
        else:
            different = list(dict.fromkeys(map(_label, cells)))
            examples = f", such as {', '.join(different[:5])}" if different else ""
        lines.append(f"- {name} ({kind}, {len(cells):,} filled{examples})")
    lines.append(f"First {min(EXAMPLE_ROWS, len(table.rows))} rows:")
    lines.append(_list_rows(table, list(zip(table.numbers, table.rows, strict=True))[:EXAMPLE_ROWS]))
    return "\n".join(lines)


def _list_rows(table: Table, rows: Sequence[tuple[int, list[Cell]]]) -> str:
    lines = [
        f"Row {number}: "
        + " | ".join(
            f"{name}: {_label(cell)}" for name, cell in zip(table.columns, row, strict=True) if cell is not None
        )
        for number, row in rows[:MAX_LISTED_ROWS]
    ]
    if len(rows) > MAX_LISTED_ROWS:
        lines.append(f"({len(rows) - MAX_LISTED_ROWS:,} more rows not shown. Use where to narrow them down.)")
    return "\n".join(lines)


def _conditions_text(conditions: Sequence[Condition]) -> str:
    return " where " + " and ".join(f"{c.column} {c.op} {c.value}" for c in conditions) if conditions else ""


def _label(cell: Cell) -> str:
    if cell is None:
        return "(empty)"
    if isinstance(cell, float) and cell.is_integer():
        return str(int(cell))
    return str(cell)


def _count(number: int, one: str, many: str) -> str:
    return f"{number:,} {one if number == 1 else many}"


def _number(value: float) -> str:
    """Write a result plainly: 1234.5 as 1,234.5 and 2.0 as 2. At most 4 decimals."""
    if value.is_integer():
        return f"{int(value):,}"
    return f"{value:,.4f}".rstrip("0").rstrip(".")


def _sort_key(result: str) -> float:
    """Sort groups by their number, largest first. Results that aren't numbers go last."""
    number = to_number(result.split(" ")[0])
    return number if number is not None else float("-inf")
