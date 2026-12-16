"""Terminal chat. Run with: uv run cli.py [--thread ID]"""

import argparse
import logging
import sys
import uuid
from pathlib import Path

from langchain_core.messages import AIMessage, AnyMessage, HumanMessage
from langgraph.errors import GraphRecursionError
from pydantic import ValidationError

from app.chat import thread_config
from app.config import get_settings
from app.documents.reader import DocumentError
from app.documents.store import get_document_store
from app.graph import build_graph
from app.history import current_turn, split_turns
from app.llm import LLMConfigError, LLMUnavailableError, get_backup_llm, get_llm
from app.logs import configure_logging
from app.memory import get_checkpointer

logger = logging.getLogger("app.cli")

EXIT_COMMANDS = {"exit", "quit"}
NEW_COMMAND = "/new"
UPLOAD_COMMAND = "/upload "


def new_thread_id() -> str:
    """Return a short random ID that names one conversation."""
    return uuid.uuid4().hex[:8]


def upload(path: str, thread_id: str) -> None:
    """Add a file to this conversation."""
    try:
        file = Path(path).expanduser()
        document = get_document_store().add(thread_id, file.name, file.read_bytes())
    except (DocumentError, OSError) as exc:
        print(f"Error: {exc}\n")
    else:
        print(f"Added {document.name}. You can now ask about it.\n")


def print_tool_calls(messages: list[AnyMessage]) -> None:
    """Show which tools the agent used, and with what input."""
    for message in messages:
        if isinstance(message, AIMessage):
            for call in message.tool_calls:
                args = ", ".join(f"{name}={value!r}" for name, value in call["args"].items())
                print(f"  [tool] {call['name']}({args})")


def main() -> int:
    """Run the chat loop and return a process exit code."""
    parser = argparse.ArgumentParser(description="Chat with the multi-agent chatbot.")
    parser.add_argument("--thread", help="conversation ID to continue (needs MEMORY_BACKEND=sqlite)")
    thread_id = parser.parse_args().thread or new_thread_id()

    sys.stdout.reconfigure(encoding="utf-8")  # older Windows consoles default to cp1252
    try:
        settings = get_settings()
        configure_logging(settings.log_level)
        graph = build_graph(get_llm(settings), get_checkpointer(settings), get_backup_llm(settings))
    except (ValidationError, LLMConfigError, ValueError) as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return 1

    saved = graph.get_state(thread_config(thread_id)).values.get("messages", [])
    print(f"Chatting with {settings.llm_provider}.", end=" ")
    print(f"Type '{NEW_COMMAND}' for a new conversation,", end=" ")
    print(f"'{UPLOAD_COMMAND}<file>' to add a document, 'exit' to quit.")
    print(f"Conversation {thread_id}. Earlier messages: {len(split_turns(saved))}\n")
    while True:
        try:
            text = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return 0
        if not text:
            continue
        if text.lower() in EXIT_COMMANDS:
            return 0

        if text.lower() == NEW_COMMAND:
            thread_id = new_thread_id()
            print(f"Conversation {thread_id}\n")
            continue

        if text.lower().startswith(UPLOAD_COMMAND):
            upload(text[len(UPLOAD_COMMAND) :].strip().strip('"'), thread_id)
            continue

        # The checkpointer loads this thread's history and adds the new message to it.
        try:
            result = graph.invoke({"messages": [HumanMessage(text)]}, thread_config(thread_id))
        except LLMUnavailableError as exc:
            print(f"Error: {exc}\nYour message was not answered. Please send it again.\n")
            continue
        except GraphRecursionError:
            print("Error: the agent used too many tool calls without reaching an answer.\n")
            continue
        logger.info("routed to %s: %s", result["agent"], result["route_reason"])
        print_tool_calls(current_turn(result["messages"]))
        print(f"Bot [{result['agent']}]: {result['messages'][-1].text}\n")


if __name__ == "__main__":
    raise SystemExit(main())
