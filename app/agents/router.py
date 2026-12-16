"""Router (supervisor): decides who answers each message."""

import logging
from collections.abc import Sequence
from enum import StrEnum

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import BaseMessage, SystemMessage
from pydantic import BaseModel, Field

from app.agents.registry import AGENTS, FALLBACK_AGENT
from app.llm import StructuredOutputError, invoke_structured

logger = logging.getLogger(__name__)

DIRECT = "direct"  # the router answers small talk itself

# Built from the registry, so the model can only pick an agent that exists.
Route = StrEnum("Route", {name.upper(): name for name in (*AGENTS, DIRECT)})


class RouteDecision(BaseModel):
    """The router's structured answer."""

    reason: str = Field(description="One short sentence explaining the choice.")
    agent: Route = Field(description="Who should answer the latest message.")
    reply: str = Field(
        description=f"Your reply to the user if agent is '{DIRECT}', otherwise an empty string."
    )


def _build_prompt() -> str:
    specialists = "\n".join(f"- {a.name}: {a.description}" for a in AGENTS.values())
    return f"""You are the supervisor of a team of specialist agents.
Choose who should answer the user's latest message:

{specialists}
- {DIRECT}: only greetings, thanks, goodbyes and questions about what this chatbot can do.

If the latest message is a follow-up ("now double that", "why?", "and in Java?"), use the
conversation to work out what it refers to, then choose the agent for that task.
Judge by what the user wants, not by keywords. "Write a Python function that computes
an average" is coding; "what is the average of 4 and 9" is math.
For {DIRECT}, write a short, friendly reply. Never answer a specialist's question yourself."""


ROUTER_PROMPT = _build_prompt()


def route(
    llm: BaseChatModel,
    messages: Sequence[BaseMessage],
    backup: BaseChatModel | None = None,
    files: Sequence[str] = (),
) -> RouteDecision:
    """Classify the latest message. An unusable answer goes to the fallback agent.

    `files` are the names of the uploaded documents. Without them, the router couldn't tell
    that "what is the notice period?" is about a contract.
    """
    try:
        uploaded = f"\n\nUploaded files: {', '.join(files) or 'none'}."
        prompt = [SystemMessage(ROUTER_PROMPT + uploaded), *messages]
        decision = invoke_structured(llm, RouteDecision, prompt, backup)
    except StructuredOutputError as exc:
        logger.warning("%s. Using the %s agent.", exc, FALLBACK_AGENT)
        return _fallback("The router's answer could not be read.")
    if decision.agent == DIRECT and not decision.reply.strip():
        return _fallback("The router chose to reply directly but gave no reply.")
    return decision


def _fallback(reason: str) -> RouteDecision:
    return RouteDecision(reason=reason, agent=Route(FALLBACK_AGENT), reply="")
