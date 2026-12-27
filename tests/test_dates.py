import pytest

from app.documents.dates import read_dates

GUESS = ", a guess from DATE_ORDER, as every value fits both"


@pytest.mark.parametrize(
    ("values", "dates", "note"),
    [
        # 25 can only be a day, so the whole column is day first.
        (["01/03/2026", "25/03/2026"], ["2026-03-01", "2026-03-25"], "read as day/month/year"),
        # and here 25 can only be a day in second place, so the month comes first.
        (["01/03/2026", "03/25/2026"], ["2026-01-03", "2026-03-25"], "read as month/day/year"),
        (["1-3-26", "2.4.2026"], ["2026-03-01", "2026-04-02"], "read as day/month/year" + GUESS),
        (["1 Mar 2026", "March 5, 2026", "07-Apr-26"], ["2026-03-01", "2026-03-05", "2026-04-07"],
         "read from dates with month names"),
        (["01/03/2026 14:30", "02/03/2026 09:05:10"], ["2026-03-01 14:30", "2026-03-02 09:05:10"],
         "read as day/month/year" + GUESS),
        (["2026/03/01", "2026.3.2"], ["2026-03-01", "2026-03-02"], "read as day/month/year" + GUESS),
    ],
)  # fmt: skip
def test_text_dates_become_iso(values: list, dates: list, note: str) -> None:
    assert read_dates(values, day_first=True) == (dates, note)


def test_an_unclear_column_follows_the_setting() -> None:
    assert read_dates(["01/03/2026", "02/03/2026"], day_first=False) == (
        ["2026-01-03", "2026-02-03"],
        "read as month/day/year" + GUESS,
    )


def test_blanks_and_a_few_other_values_are_kept() -> None:
    values = ["01/03/2026", None, "02/03/2026", "03/03/2026", "04/03/2026", "unknown"]
    dates, _ = read_dates(values, day_first=True)
    assert dates == ["2026-03-01", None, "2026-03-02", "2026-03-03", "2026-03-04", "unknown"]


@pytest.mark.parametrize(
    "values",
    [
        ["25/03/2026", "03/25/2026"],  # each order is shown, so it isn't one date column
        ["North", "South"],
        [1200, 800.5],
        ["1.2.3", "10.0.1"],  # version numbers
        ["2026-03-01", "2026-03-02"],  # already ISO
        ["01/03/2026", "x", "y"],  # too few dates
        ["31/02/2026", "30/02/2026"],  # no such days
    ],
)
def test_other_columns_are_left_alone(values: list) -> None:
    assert read_dates(values, day_first=True) == (values, "")
