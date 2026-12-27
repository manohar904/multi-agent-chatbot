"""Turns dates written as text, such as 01/03/2026 or 1 Mar 2026, into 2026-03-01.

Spreadsheet tools compare and group dates as text, which works only in that form. Excel stores
real dates, but CSV files and text cells hold whatever was typed.

Whether 01/03/2026 is 1 March or 3 January is decided for the whole column: a value such as
25/03/2026 shows the day comes first, and 03/25/2026 that the month does. Only when every
value fits both orders is the DATE_ORDER setting used, and the table says it was a guess.
"""

import re
from collections.abc import Sequence
from datetime import date, datetime

MIN_SHARE = 0.8  # at least this share of a column's filled cells must be dates
SAMPLE = 200  # checked first, so a long column that isn't dates is passed over quickly

# 01/03/2026, 1-3-26, 1.3.2026 and 2026/03/01, each with an optional time such as 14:30.
_NUMERIC = re.compile(r"(\d{1,4})[/.-](\d{1,2})[/.-](\d{1,4})(?:[ T](\d{1,2}):(\d{2})(?::(\d{2}))?)?")
# Month names say which part is the month, so these are never ambiguous.
_LETTER, _DIGIT = re.compile(r"[A-Za-z]"), re.compile(r"\d")
_NAMED = ("%d %b %Y", "%d %B %Y", "%d-%b-%Y", "%d-%b-%y", "%b %d, %Y", "%B %d, %Y", "%b %d %Y", "%B %d %Y")


def read_dates(values: Sequence[object], day_first: bool) -> tuple[list[object], str]:
    """Return the column with its text dates in ISO form, and how they were read.

    The note is "" if the column isn't dates, or needed no change.
    """
    texts = [v.strip() for v in values if isinstance(v, str) and v.strip()]
    filled = sum(v is not None and v != "" for v in values)
    if not texts or filled == 0:
        return list(values), ""
    sample = texts[:SAMPLE]
    if sum(bool(_parse(t, True) or _parse(t, False)) for t in sample) < MIN_SHARE * len(sample):
        return list(values), ""
    order, guessed = _order(texts, day_first)
    if order is None:
        return list(values), ""
    converted = [_parse(v, order == "day") if isinstance(v, str) else None for v in values]
    found = sum(c is not None for c in converted)
    if found < MIN_SHARE * filled or all(_parse(t, True) == t for t in texts if _parse(t, True)):
        return list(values), ""  # not a date column, or already in ISO form
    column = [c if c is not None else v for v, c in zip(values, converted, strict=True)]
    if not any(_NUMERIC.fullmatch(t) and not _is_iso(t) for t in texts):
        return column, "read from dates with month names"
    form = "day/month/year" if order == "day" else "month/day/year"
    return column, f"read as {form}" + (", a guess from DATE_ORDER, as every value fits both" if guessed else "")


def _order(texts: Sequence[str], day_first: bool) -> tuple[str | None, bool]:
    """Decide whether the day or the month comes first. None if the column disagrees with itself."""
    day_shown = month_shown = False
    for text in texts:
        match = _NUMERIC.fullmatch(text)
        if not match or len(match[1]) == 4:  # year first, such as 2026/03/01: always year/month/day
            continue
        first, second = int(match[1]), int(match[2])
        day_shown |= first > 12
        month_shown |= second > 12
    if day_shown and month_shown:
        return None, False
    if day_shown or month_shown:
        return ("day" if day_shown else "month"), False
    return ("day" if day_first else "month"), True


def _parse(text: str, day_first: bool) -> str | None:
    """Return the date in ISO form, with its time if it has one, or None if it isn't a date."""
    text = text.strip()
    if match := _NUMERIC.fullmatch(text):
        a, b, c, hour, minute, second = match.groups()
        if len(a) == 4:
            year, month, day = int(a), int(b), int(c)
        elif len(c) in (2, 4):
            day, month = (int(a), int(b)) if day_first else (int(b), int(a))
            year = int(c) + 2000 if len(c) == 2 else int(c)  # 26 is 2026
        else:
            return None
        try:
            found = date(year, month, day).isoformat()
        except ValueError:
            return None
        if hour is None:
            return found
        if int(hour) > 23 or int(minute) > 59:
            return None
        return f"{found} {int(hour):02d}:{minute}" + (f":{second}" if second else "")
    if not (_LETTER.search(text) and _DIGIT.search(text)):  # month names come with a day
        return None
    for form in _NAMED:
        try:
            return datetime.strptime(text, form).date().isoformat()
        except ValueError:
            continue
    return None


def _is_iso(text: str) -> bool:
    return bool(re.fullmatch(r"\d{4}-\d{2}-\d{2}( .*)?", text))
