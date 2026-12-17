"""Safe numeric tools.

Expressions are parsed into a syntax tree and only whitelisted nodes are evaluated.
eval() is never used, so the model cannot run arbitrary code.
"""

import ast
import math
import operator
import statistics
from collections.abc import Callable

from langchain_core.tools import tool

Number = int | float

MAX_EXPRESSION_CHARS = 500
MAX_RESULT_BITS = 4_000  # about 1,200 digits
MAX_FACTORIAL = 170
MAX_VALUES = 10_000


def _power(base: Number, exponent: Number) -> Number:
    """Check the size first: 9**9**9 would otherwise hang the app."""
    if isinstance(base, int) and isinstance(exponent, int) and base.bit_length() * abs(exponent) > MAX_RESULT_BITS:
        raise ValueError("the result of this power is too large")
    return base**exponent


def _factorial(n: Number) -> int:
    if n > MAX_FACTORIAL:
        raise ValueError(f"factorial is limited to {MAX_FACTORIAL}")
    return math.factorial(n)


_BINARY: dict[type[ast.operator], Callable] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: _power,
}
_UNARY: dict[type[ast.unaryop], Callable] = {ast.UAdd: operator.pos, ast.USub: operator.neg}
_CONSTANTS = {"pi": math.pi, "e": math.e}
_FUNCTIONS: dict[str, Callable] = {
    "abs": abs,
    "round": round,
    "min": min,
    "max": max,
    "floor": math.floor,
    "ceil": math.ceil,
    "sqrt": math.sqrt,
    "exp": math.exp,
    "log": math.log,
    "log2": math.log2,
    "log10": math.log10,
    "factorial": _factorial,
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "radians": math.radians,
    "degrees": math.degrees,
}


def evaluate(expression: str) -> Number:
    """Evaluate an arithmetic expression, or raise ValueError saying what is wrong."""
    if len(expression) > MAX_EXPRESSION_CHARS:
        raise ValueError(f"the expression is longer than {MAX_EXPRESSION_CHARS} characters")
    try:
        result = _eval(ast.parse(expression.strip(), mode="eval").body)
    except SyntaxError as exc:
        raise ValueError("this is not a valid arithmetic expression") from exc
    except (ArithmeticError, TypeError, RecursionError) as exc:
        raise ValueError(str(exc) or type(exc).__name__) from exc
    if isinstance(result, complex) or (isinstance(result, float) and not math.isfinite(result)):
        raise ValueError("the result is not a finite real number")
    return result


def _eval(node: ast.expr) -> Number:
    match node:
        case ast.Constant(value=value) if type(value) in (int, float):
            return value
        case ast.Name(id=name) if name in _CONSTANTS:
            return _CONSTANTS[name]
        case ast.UnaryOp(op=op, operand=operand) if type(op) in _UNARY:
            return _UNARY[type(op)](_eval(operand))
        case ast.BinOp(left=left, op=op, right=right) if type(op) in _BINARY:
            return _BINARY[type(op)](_eval(left), _eval(right))
        case ast.Call(func=ast.Name(id=name), args=args, keywords=[]) if name in _FUNCTIONS:
            return _FUNCTIONS[name](*(_eval(arg) for arg in args))
    raise ValueError(f"unsupported syntax: {ast.unparse(node)[:80]}")


def _format(value: Number) -> str:
    """Hide binary rounding noise: 0.1 + 0.2 is shown as 0.3."""
    return f"{value:.15g}" if isinstance(value, float) else str(value)


@tool
def calculate(expression: str) -> str:
    """Evaluate one arithmetic expression exactly, for example "0.175 * 2340 + sqrt(144)".

    Operators: + - * / // % ** and parentheses. % means remainder, so write 17.5% as 0.175.
    Constants: pi, e. Angles are in radians. Functions: abs, round, min, max, floor, ceil,
    sqrt, exp, log (natural, or log(x, base)), log2, log10, factorial, sin, cos, tan,
    radians, degrees.
    """
    return _format(evaluate(expression))


@tool
def summarize_numbers(numbers: list[float]) -> str:
    """Return count, sum, mean, median, min, max and sample standard deviation of a list."""
    if not 1 <= len(numbers) <= MAX_VALUES:
        raise ValueError(f"provide between 1 and {MAX_VALUES} numbers")
    stats: dict[str, Number] = {
        "count": len(numbers),
        "sum": math.fsum(numbers),
        "mean": statistics.fmean(numbers),
        "median": statistics.median(numbers),
        "min": min(numbers),
        "max": max(numbers),
    }
    if len(numbers) > 1:
        stats["sample_stdev"] = statistics.stdev(numbers)
    return ", ".join(f"{name}={_format(value)}" for name, value in stats.items())
