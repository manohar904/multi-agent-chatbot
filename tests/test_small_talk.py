import pytest

from app.agents.registry import AGENTS
from app.agents.small_talk import quick_reply


@pytest.mark.parametrize("text", ["Hi", "hello!", "  Good   morning. ", "Thanks a lot!!", "great, thanks!"])
def test_greetings_get_a_reply(text: str) -> None:
    assert quick_reply(text)


@pytest.mark.parametrize("text", ["hi, fix my code", "thanks, now double that", "yes", "", "42", "नमस्ते"])
def test_everything_else_goes_to_the_router(text: str) -> None:
    assert quick_reply(text) is None


def test_every_agent_is_listed() -> None:
    reply = quick_reply("What can you do?")
    assert all(agent.description in reply for agent in AGENTS.values())
