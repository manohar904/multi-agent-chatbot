"""The common shape of a specialist agent."""

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, AnyMessage, SystemMessage
from langchain_core.tools import BaseTool

from app.history import current_turn
from app.llm import invoke_llm

MAX_TOOL_ROUNDS = 3
OUT_OF_TOOLS = """You have used all your tool calls for this message. Do not call another tool.
Answer now with what you have, and say clearly what you could not check."""


@dataclass(frozen=True)
class Agent:
    """A specialist. The router chooses between agents by `description`."""

    name: str
    description: str
    system_prompt: str
    tools: tuple[BaseTool, ...] = ()

    def respond(self, llm: BaseChatModel, messages: Sequence[AnyMessage]) -> AIMessage:
        """Answer the conversation, or ask for tool calls that the graph then runs."""
        model = llm.bind_tools(self.tools) if self.tools else llm
        # Models don't know today's date, which matters for "latest" questions.
        prompt = f"{self.system_prompt}\n\nToday's date is {date.today():%d %B %Y}."
        if _tool_rounds(messages) >= MAX_TOOL_ROUNDS:
            prompt += f"\n\n{OUT_OF_TOOLS}"
        return invoke_llm(model, [SystemMessage(prompt), *messages])


def _tool_rounds(messages: Sequence[AnyMessage]) -> int:
    """Count the replies that asked for tools since the user's latest message."""
    return sum(isinstance(m, AIMessage) and bool(m.tool_calls) for m in current_turn(messages))
