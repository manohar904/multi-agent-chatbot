"""The LangGraph workflow.

START -> router -> specialist -> END, or straight to END for small talk.
A specialist with tools loops: specialist -> its tools -> specialist, until it answers.
"""

import logging
import re
from collections.abc import Callable, Mapping
from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import BaseTool
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.prebuilt import ToolNode, tools_condition

from app import usage
from app.agents.base import Agent
from app.agents.registry import AGENTS
from app.agents.router import DIRECT, RouteDecision, route
from app.agents.small_talk import quick_reply
from app.documents.store import get_document_store
from app.history import current_turn, model_view
from app.numbers import with_number_check
from app.sources import with_sources
from app.state import ChatState
from app.user_facts import as_prompt, get_fact_store, owner_of

logger = logging.getLogger(__name__)

Node = Callable[[ChatState], dict]

# Never saved as a fact, even if the router picks it out: secrets, and long numbers such as card numbers.
_SECRET = re.compile(r"\d[\d -]{7,}\d|password|passcode|\bpin\b|\botp\b|api key|cvv", re.IGNORECASE)

# Safety net if a model ignores the tool limit in agents/base.py. Steps per message:
# 1 for the router, 2 per round of tool calls, 1 for the answer.
MAX_STEPS = 12


def build_graph(
    llm: BaseChatModel,
    checkpointer: BaseCheckpointSaver | None = None,
    backup: BaseChatModel | None = None,
) -> CompiledStateGraph:
    """Compile the graph. The model is passed in, so tests can supply a fake one.

    With a checkpointer, the state is saved after every step under the thread_id given to
    invoke(), and the next call with that thread_id continues the conversation.
    """
    builder = StateGraph(ChatState)
    builder.add_node("router", _router_node(llm, backup))
    builder.add_edge(START, "router")

    for agent in AGENTS.values():
        builder.add_node(agent.name, _agent_node(agent, llm, backup))
        if tools := agent.tools_for(llm, backup):
            _add_tool_loop(builder, agent, tools)
        else:
            builder.add_edge(agent.name, END)

    builder.add_conditional_edges(
        "router",
        lambda state: state["agent"],
        {**{name: name for name in AGENTS}, DIRECT: END},
    )
    return builder.compile(checkpointer=checkpointer).with_config(recursion_limit=MAX_STEPS)


def _add_tool_loop(builder: StateGraph, agent: Agent, tools: list[BaseTool]) -> None:
    tools_node = f"{agent.name}_tools"
    # Tool errors go back to the model as messages, so it can fix its input and retry.
    builder.add_node(tools_node, ToolNode(tools, handle_tool_errors=_describe_tool_error))
    builder.add_conditional_edges(agent.name, tools_condition, {"tools": tools_node, END: END})
    builder.add_edge(tools_node, agent.name)


def _describe_tool_error(exc: Exception) -> str:
    logger.warning("tool error: %s", exc)
    return f"Tool error: {exc}"


def _router_node(llm: BaseChatModel, backup: BaseChatModel | None) -> Node:
    def node(state: ChatState, config: RunnableConfig) -> dict:
        if reply := quick_reply(state["messages"][-1].text):
            decision = RouteDecision(reason="A common greeting.", agent=DIRECT, reply=reply)
        else:
            files = _uploaded_files(config)
            decision = route(llm, model_view(state["messages"]), backup, files, _memory(config))
        update = {
            "agent": decision.agent.value,
            "route_reason": decision.reason,
            "memory_note": _update_memory(decision, config),  # "" clears the last turn's note
        }
        if decision.agent == DIRECT:
            update["messages"] = [_label(AIMessage(decision.reply), update)]
        return update

    return node


def _memory(config: RunnableConfig) -> str | None:
    """Describe the saved facts about this conversation's user. None if facts aren't kept."""
    store = get_fact_store()
    if store is None:
        return None
    return as_prompt(store.facts(owner_of(config["configurable"].get("thread_id"))))


def _update_memory(decision: RouteDecision, config: RunnableConfig) -> str:
    """Save and forget what the router chose. Returns a note for the user, or "" if nothing changed."""
    store = get_fact_store()
    thread_id = config["configurable"].get("thread_id")
    if store is None or not thread_id:  # without a conversation there is no user to remember
        return ""
    owner = owner_of(thread_id)
    forgotten = [fact.text for fact_id in decision.forget if (fact := store.remove(owner, fact_id))]
    wanted = [text for text in decision.remember if not _SECRET.search(text)]
    saved = [fact.text for text in wanted if (fact := store.add(owner, text))]
    if len(wanted) < len(decision.remember):
        logger.info("did not save %d facts that looked like secrets", len(decision.remember) - len(wanted))
    parts = []
    if saved:
        parts.append(f"Saved to memory: {'; '.join(saved)}")
    if forgotten:
        parts.append(f"Forgotten: {'; '.join(forgotten)}")
    return ". ".join(parts)


def _uploaded_files(config: RunnableConfig) -> list[str]:
    thread_id = config["configurable"].get("thread_id")  # absent without a checkpointer
    return [d.name for d in get_document_store().documents(thread_id)] if thread_id else []


def _agent_node(agent: Agent, llm: BaseChatModel, backup: BaseChatModel | None) -> Node:
    def node(state: ChatState, config: RunnableConfig) -> dict:
        files = _uploaded_files(config) if agent.knows_files else ()
        memory = _memory(config) or ""
        reply = agent.respond(llm, model_view(state["messages"]), backup, files, memory)
        turn = current_turn(state["messages"])
        reply = with_sources(reply, turn)
        if agent.knows_files:
            reply = with_number_check(reply, turn, config["configurable"].get("thread_id"), files)
        return {"messages": [_label(reply, state)]}

    return node


def _label(reply: AIMessage, routing: Mapping[str, Any]) -> AIMessage:
    """Record who answered, why, and the tokens used, on the message itself, so a UI can redraw old turns."""
    labels = {"agent": routing["agent"], "route_reason": routing["route_reason"]}
    if note := routing.get("memory_note"):
        labels["memory_note"] = note
    if tokens := usage.current():  # this is the turn's last model call, so the count is complete
        labels[usage.METADATA_KEY] = tokens
    return reply.model_copy(update={"response_metadata": {**reply.response_metadata, **labels}})
