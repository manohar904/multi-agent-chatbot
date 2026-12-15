import pytest

from app.tools.calculator import calculate, evaluate, summarize_numbers


@pytest.mark.parametrize(
    ("expression", "expected"),
    [
        ("0.175 * 2340 + sqrt(144)", "421.5"),
        ("0.1 + 0.2", "0.3"),
        ("-3 ** 2", "-9"),
        ("10 % 3", "1"),
        ("log(8, 2)", "3"),
        ("max(1, 2.5)", "2.5"),
        ("2 ** 100", "1267650600228229401496703205376"),
    ],
)
def test_calculates(expression: str, expected: str) -> None:
    assert calculate.invoke({"expression": expression}) == expected


@pytest.mark.parametrize(
    "expression",
    ["__import__('os').system('dir')", "open('x')", "(1).__class__", "lambda: 1", "[1]", "'a' * 9", "x + 1"],
)
def test_rejects_anything_but_arithmetic(expression: str) -> None:
    with pytest.raises(ValueError, match="unsupported syntax"):
        evaluate(expression)


@pytest.mark.parametrize(
    "expression",
    ["9 ** 9 ** 9", "factorial(171)", "1 / 0", "(-8) ** 0.5", "sqrt(-1)", "1e999", "2 +", "", "1" * 501],
)
def test_rejects_impossible_or_huge_sums(expression: str) -> None:
    with pytest.raises(ValueError):
        evaluate(expression)


def test_handles_integers_too_big_for_a_float() -> None:
    assert evaluate("3 ** 1900") == 3**1900


def test_summarizes_numbers() -> None:
    summary = summarize_numbers.invoke({"numbers": [12, 15, 11, 20, 18]})
    assert "mean=15.2, median=15, min=11, max=20" in summary


def test_summarize_needs_at_least_one_number() -> None:
    with pytest.raises(ValueError):
        summarize_numbers.invoke({"numbers": []})
