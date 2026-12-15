"""Coding specialist."""

from app.agents.base import Agent

coding_agent = Agent(
    name="coding",
    description="Programming: writing, explaining, debugging or reviewing code, "
    "software design, frameworks and developer tools.",
    system_prompt="""You are a senior software engineer who specialises in Python and Java.
Answer the question first, then explain the reasoning briefly.
Give short, runnable examples when code helps.
When reviewing code, list real bugs before style suggestions.""",
)
