"""The common shape of a specialist agent."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import date

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, AnyMessage, SystemMessage
from langchain_core.tools import BaseTool

from app.history import current_turn, tool_rounds_as_text
from app.llm import invoke_llm

# Builds a tool that itself calls the model, from the main model and the backup.
ToolFactory = Callable[[BaseChatModel, BaseChatModel | None], BaseTool]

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
    knows_files: bool = False  # tell this agent the names of the uploaded files
    model_tools: tuple[ToolFactory, ...] = ()  # tools that need the model, built by the graph

    def tools_for(self, llm: BaseChatModel, backup: BaseChatModel | None = None) -> list[BaseTool]:
        """Return every tool of this agent, with the model-using ones built for these models."""
        return [*self.tools, *(make(llm, backup) for make in self.model_tools)]

    def respond(
        self,
        llm: BaseChatModel,
        messages: Sequence[AnyMessage],
        backup: BaseChatModel | None = None,
        files: Sequence[str] = (),
        memory: str = "",
    ) -> AIMessage:
        """Answer the conversation, or ask for tool calls that the graph then runs."""
        # Models don't know today's date, which matters for "latest" questions.
        prompt = f"{self.system_prompt}\n\nToday's date is {date.today():%d %B %Y}."
        if self.knows_files:
            prompt += f"\n\nUploaded files: {', '.join(files) or 'none'}."
        if memory:  # facts about the user from earlier conversations
            prompt += f"\n\n{memory}"
        if _tool_rounds(messages) >= MAX_TOOL_ROUNDS:
            # Models can ignore an instruction, so the tools are taken away. Without tools, the
            # earlier tool calls must be text, because providers reject calls to unknown tools.
            prompt += f"\n\n{OUT_OF_TOOLS}"
            messages = tool_rounds_as_text(messages, lambda message: True)
        elif tools := self.tools_for(llm, backup):
            llm = llm.bind_tools(tools)
            backup = backup and backup.bind_tools(tools)
        return invoke_llm(llm, [SystemMessage(prompt), *messages], backup)


def _tool_rounds(messages: Sequence[AnyMessage]) -> int:
    """Count the replies that asked for tools since the user's latest message."""
    return sum(isinstance(m, AIMessage) and bool(m.tool_calls) for m in current_turn(messages))
