"""Reads spreadsheets (.xlsx and .csv) into tables, and turns their rows into searchable text.

The tables are stored as well as the text, so totals and averages can be worked out over every
row by code (app/tools/tables.py), instead of by the model from a few search results.
"""

import csv
import re
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import date, datetime, time
from io import BytesIO, StringIO
from zipfile import ZipFile

from app.documents.dates import read_dates

MAX_ROWS = 20_000  # stored whole, for calculations over every row
# Indexing takes about 2 seconds for every 100 rows, so search covers only the first ones.
MAX_SEARCHED_ROWS = 1_000
MAX_COLUMNS = 100
MAX_UNPACKED_MB = 100  # .xlsx files are zip archives, like Word files
PASSAGE_CHARS = 1000  # the same size as the passages of other documents

Cell = str | int | float | None


class TableError(Exception):
    """The spreadsheet can't be used. The message is safe to show to the user."""


@dataclass(frozen=True)
class Table:
    """One sheet. `numbers` are the spreadsheet's own row numbers, for citing a row."""

    sheet: str | None  # None for a CSV file, which has one table
    columns: list[str]
    rows: list[list[Cell]]
    numbers: list[int]
    # How text dates were read, by column, such as {"Date": "read as day/month/year"}.
    date_notes: dict[str, str] = field(default_factory=dict)

    def describe_sheet(self, file_name: str) -> str:
        return f"{file_name}, sheet {self.sheet}" if self.sheet else file_name


def read_tables(name: str, data: bytes, file_type: str, day_first: bool = True) -> list[Table]:
    """Read every sheet that has data. The first row with any text is taken as the column names.

    Dates written as text become 2026-03-01. `day_first` decides 01/03/2026 when the column doesn't.
    """
    sheets = _read_csv(name, data) if file_type == "csv" else _read_xlsx(name, data)
    tables = [table for sheet, rows in sheets if (table := _to_table(name, sheet, rows, day_first))]
    if sum(len(table.rows) for table in tables) > MAX_ROWS:
        raise TableError(f"{name} has more than {MAX_ROWS:,} rows. Split it, or upload only the rows you need.")
    return tables


def table_passages(tables: Iterable[Table]) -> Iterator[str]:
    """Yield the first MAX_SEARCHED_ROWS rows as text, a few at a time, each row with its column names."""
    left = MAX_SEARCHED_ROWS
    for table in tables:
        if left <= 0:
            return
        heading = f"Sheet {table.sheet}, " if table.sheet else ""
        lines: list[str] = []
        first = last = 0
        for number, row in zip(table.numbers[:left], table.rows[:left], strict=True):
            line = " | ".join(
                f"{column}: {_text(cell)}" for column, cell in zip(table.columns, row, strict=True) if cell is not None
            )
            if lines and sum(map(len, lines)) + len(line) > PASSAGE_CHARS:
                yield _passage(heading, first, last, lines)
                lines = []
            if not lines:
                first = number
            lines.append(f"Row {number}: {line}")
            last = number
        if lines:
            yield _passage(heading, first, last, lines)
        left -= len(table.rows)


def to_number(cell: Cell) -> float | None:
    """Read a cell as a number: 1200, "1,200", "$1,200.50", "12%" or "(300)" for -300."""
    if isinstance(cell, bool):
        return None
    if isinstance(cell, int | float):
        return float(cell)
    if not isinstance(cell, str):
        return None
    text = re.sub(r"[\s$€£₹¥]", "", cell).removesuffix("%")
    negative = text.startswith("(") and text.endswith(")")
    text = text.strip("()")
    if "," in text:
        # Only commas between groups of three digits. "1,5" is a decimal comma in many
        # countries, so it isn't read as 15.
        if not re.fullmatch(r"-?\d{1,3}(,\d{3})+(\.\d+)?", text):
            return None
        text = text.replace(",", "")
    try:
        value = float(text)
    except ValueError:
        return None
    return -value if negative else value


def _passage(heading: str, first: int, last: int, lines: list[str]) -> str:
    rows = f"row {first}" if first == last else f"rows {first}-{last}"
    return f"{heading}{rows}:\n" + "\n".join(lines)


def _text(cell: Cell) -> str:
    if isinstance(cell, float) and cell.is_integer():
        return str(int(cell))
    return str(cell)


def _to_table(name: str, sheet: str | None, rows: Iterable[list[Cell]], day_first: bool = True) -> Table | None:
    """Make a table of the rows, from the first row with any text. None if the sheet is empty."""
    columns: list[str] | None = None
    body: list[list[Cell]] = []
    numbers: list[int] = []
    for number, row in enumerate(rows, start=1):
        if all(cell is None or cell == "" for cell in row):
            continue
        if columns is None:
            columns = _column_names(row)
            if len(columns) > MAX_COLUMNS:
                raise TableError(f"{name} has more than {MAX_COLUMNS} columns.")
            continue
        body.append([None if cell == "" else cell for cell in row[: len(columns)]] + [None] * (len(columns) - len(row)))
        numbers.append(number)
        if len(body) > MAX_ROWS:
            raise TableError(f"{name} has more than {MAX_ROWS:,} rows. Split it, or upload only the rows you need.")
    if columns is None:
        return None
    # Drop columns with no name and no values, which spreadsheets often have at the right.
    keep = [
        i for i, column in enumerate(columns) if not column.startswith("Column ") or any(r[i] is not None for r in body)
    ]
    names = [columns[i] for i in keep]
    cells = [[row[i] for row in body] for i in keep]  # one list for each column
    notes: dict[str, str] = {}
    for position, column in enumerate(names):
        cells[position], note = read_dates(cells[position], day_first)
        if note:
            notes[column] = note
    return Table(sheet, names, [list(row) for row in zip(*cells, strict=True)] if body else [], numbers, notes)


def _column_names(row: list[Cell]) -> list[str]:
    """Name every column. Blank names become "Column 3", and repeated ones get a number."""
    names: list[str] = []
    for position, cell in enumerate(row, start=1):
        name = " ".join(_text(cell).split()) if cell not in (None, "") else f"Column {position}"
        base, count = name, 2
        while name.casefold() in (n.casefold() for n in names):
            name, count = f"{base} ({count})", count + 1
        names.append(name)
    return names


def _read_csv(name: str, data: bytes) -> list[tuple[None, Iterator[list[Cell]]]]:
    """Return the one table of a CSV file. Its separator, such as a comma or semicolon, is detected."""
    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = data.decode("cp1252", errors="replace")  # Excel on Windows saves CSV files in this
    try:
        dialect = csv.Sniffer().sniff(text[:10_000], delimiters=",;\t|")
    except csv.Error:
        dialect = csv.excel  # one column, or too little text to tell
    rows = csv.reader(StringIO(text, newline=""), dialect)
    return [(None, ([cell.strip() for cell in row] for row in _checked(name, rows)))]


def _checked(name: str, rows: Iterator[list[str]]) -> Iterator[list[str]]:
    try:
        yield from rows
    except csv.Error as exc:
        raise TableError(f"{name} is not a readable CSV file: {exc}") from exc


def _read_xlsx(name: str, data: bytes) -> Iterator[tuple[str, Iterator[list[Cell]]]]:
    """Yield each sheet with its rows. Rows are read one at a time, so a huge sheet stops at the limit."""
    from openpyxl import load_workbook  # imported here, as only spreadsheets need it

    with _damage_explained(name):
        with ZipFile(BytesIO(data)) as archive:
            if sum(part.file_size for part in archive.infolist()) > MAX_UNPACKED_MB * 1024 * 1024:
                raise TableError(f"{name} is too large when unpacked.")
        # data_only: the values Excel last calculated, not the formulas.
        book = load_workbook(BytesIO(data), read_only=True, data_only=True)
    try:
        for sheet in book.worksheets:
            yield sheet.title, _xlsx_rows(name, sheet)
    finally:
        book.close()


def _xlsx_rows(name: str, sheet) -> Iterator[list[Cell]]:
    with _damage_explained(name):
        for row in sheet.iter_rows(values_only=True):
            yield list(map(_cell, row))


@contextmanager
def _damage_explained(name: str) -> Iterator[None]:
    try:
        yield
    except TableError:
        raise
    except Exception as exc:  # damaged files raise many types of error
        raise TableError(f"{name} is damaged, password-protected or not a real Excel file.") from exc


def _cell(value: object) -> Cell:
    """Keep numbers and text. Dates become ISO text, such as 2026-03-01, which sorts correctly."""
    if value is None or isinstance(value, str):
        return value.strip() if isinstance(value, str) else None
    if isinstance(value, bool):
        return "TRUE" if value else "FALSE"
    if isinstance(value, int | float):
        return value
    if isinstance(value, datetime):
        return value.date().isoformat() if value.time() == time() else value.isoformat(sep=" ")
    if isinstance(value, date | time):
        return value.isoformat()
    return str(value)
