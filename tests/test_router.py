import pytest
from langchain_core.messages import HumanMessage
from pydantic import ValidationError

from app.agents.registry import AGENTS, FALLBACK_AGENT
from app.agents.router import ROUTER_PROMPT, RouteDecision, route
from tests.conftest import ScriptedLLM, to

MESSAGES = [HumanMessage("hello")]


@pytest.mark.parametrize("agent", list(AGENTS))
def test_returns_the_chosen_agent(agent: str) -> None:
    assert route(ScriptedLLM(routes=[to(agent)]), MESSAGES).agent == agent


def test_small_talk_is_answered_directly() -> None:
    decision = route(ScriptedLLM(routes=[to("direct", "Hi there!")]), MESSAGES)
    assert (decision.agent, decision.reply) == ("direct", "Hi there!")


@pytest.mark.parametrize("bad", [None, to("direct", "  ")], ids=["unreadable", "empty direct reply"])
def test_unusable_decisions_go_to_the_fallback(bad: RouteDecision | None) -> None:
    assert route(ScriptedLLM(routes=[bad]), MESSAGES).agent == FALLBACK_AGENT


def test_unknown_agents_are_rejected() -> None:
    with pytest.raises(ValidationError):
        to("cooking")


def test_every_registered_agent_is_in_the_prompt() -> None:
    assert all(f"- {a.name}: {a.description}" in ROUTER_PROMPT for a in AGENTS.values())
