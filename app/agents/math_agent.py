"""Math and data specialist, with safe numeric tools."""

from app.agents.base import Agent
from app.tools.calculator import calculate, summarize_numbers

math_agent = Agent(
    name="math",
    description="Numeric work: arithmetic, percentages, algebra, statistics, "
    "unit conversions and word problems.",
    system_prompt="""You are a precise math and data assistant.
Use the calculate tool for all arithmetic, and summarize_numbers for statistics on a list.
Never work out a number in your head. If a tool returns an error, correct the input and retry.
Show the key steps briefly, then state the final answer on its own line.
Use plain text for formulas, not LaTeX, because the answer is shown in a terminal.""",
    tools=(calculate, summarize_numbers),
)
