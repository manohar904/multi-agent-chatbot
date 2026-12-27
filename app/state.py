"""State shared by every node in the graph."""

from typing import Annotated, NotRequired, TypedDict

from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages


class ChatState(TypedDict):
    """Each node returns only the keys it changes."""

    # add_messages is a reducer: new messages are appended, not overwritten.
    messages: Annotated[list[AnyMessage], add_messages]
    agent: str  # who answers this turn, chosen by the router
    route_reason: str
    title: NotRequired[str]  # set when the user renames the conversation
    memory_note: NotRequired[str]  # what the router saved or forgot this turn, such as "Saved: Lives in Pune"
