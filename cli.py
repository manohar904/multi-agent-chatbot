"""Terminal chat. Run with: uv run cli.py [--thread ID]"""

import argparse
import logging
import sys
import uuid
from pathlib import Path

from langchain_core.messages import AIMessage, AnyMessage, HumanMessage
from langgraph.errors import GraphRecursionError
from langgraph.graph.state import CompiledStateGraph
from pydantic import ValidationError

from app.chat import (
    conversation_title,
    delete_conversation,
    describe_tokens,
    export_file_name,
    export_markdown,
    list_conversations,
    rename_conversation,
    thread_config,
)
from app.config import get_settings
from app.documents.reader import DocumentError
from app.documents.store import get_document_store
from app.graph import build_graph
from app.history import current_turn, split_turns
from app.llm import LLMConfigError, LLMUnavailableError, get_backup_llm, get_llm
from app.logs import configure_logging
from app.memory import get_checkpointer
from app.usage import METADATA_KEY, counting
from app.user_facts import get_fact_store

logger = logging.getLogger("app.cli")

EXIT_COMMANDS = {"exit", "quit"}
NEW_COMMAND = "/new"
UPLOAD_COMMAND = "/upload"
FILES_COMMAND = "/files"
REMOVE_COMMAND = "/remove"
LIST_COMMAND = "/list"
OPEN_COMMAND = "/open"
DELETE_COMMAND = "/delete"
RENAME_COMMAND = "/rename"
EXPORT_COMMAND = "/export"
MEMORY_COMMAND = "/memory"
FORGET_COMMAND = "/forget"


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


def list_files(thread_id: str) -> None:
    """Show this conversation's documents."""
    documents = get_document_store().documents(thread_id)
    for document in documents:
        print(f"  {document.name}" + (f" ({document.pages} pages)" if document.pages else ""))
    print("" if documents else f"No documents. Add one with {UPLOAD_COMMAND} <file>.\n")


def remove(name: str, thread_id: str) -> None:
    """Delete a document from this conversation."""
    store = get_document_store()
    if name in [document.name for document in store.documents(thread_id)]:
        store.remove(thread_id, name)
        print(f"Removed {name}.\n")
    else:
        print(f"Error: there is no document called {name}. Type {FILES_COMMAND} to list them.\n")


def run_memory_command(text: str) -> bool:
    """List or forget the facts kept across conversations. Return False if the text isn't a memory command."""
    command, _, argument = text.partition(" ")
    command, argument = command.lower(), argument.strip()
    if command not in (MEMORY_COMMAND, FORGET_COMMAND):
        return False
    store = get_fact_store()
    if store is None:
        print("Memory is off. Set REMEMBER_FACTS=true in .env to keep facts across conversations.\n")
    elif command == MEMORY_COMMAND:
        facts = store.facts("")  # the command line has no logins, so it has one user
        for fact in facts:
            print(f"  {fact.id}. {fact.text}  (saved {fact.saved})")
        print("" if facts else "Nothing saved yet. Tell the chatbot about yourself, and it will remember.\n")
    elif not argument.isdigit():
        print(f"Usage: {FORGET_COMMAND} <number from {MEMORY_COMMAND}>\n")
    elif fact := store.remove("", int(argument)):
        print(f"Forgot: {fact.text}\n")
    else:
        print(f"Error: there is no fact {argument}. Type {MEMORY_COMMAND} to list them.\n")
    return True


def run_file_command(text: str, thread_id: str) -> bool:
    """Run a document command. Return False if the text isn't one."""
    command, _, argument = text.partition(" ")
    command, argument = command.lower(), argument.strip().strip('"')
    if command == FILES_COMMAND:
        list_files(thread_id)
    elif command in (UPLOAD_COMMAND, REMOVE_COMMAND) and not argument:
        print(f"Usage: {command} <file>\n")
    elif command == UPLOAD_COMMAND:
        upload(argument, thread_id)
    elif command == REMOVE_COMMAND:
        remove(argument, thread_id)
    else:
        return False
    return True


def run_conversation_command(graph: CompiledStateGraph, text: str, thread_id: str) -> str | None:
    """Run a conversation command and return the conversation to continue.

    Return None if the text isn't one of these commands.
    """
    command, _, chosen = text.partition(" ")
    command, chosen = command.lower(), chosen.strip()
    if command == RENAME_COMMAND:
        rename(graph, chosen, thread_id)
    elif command == EXPORT_COMMAND:
        export(graph, chosen.strip('"'), thread_id)
    elif command == NEW_COMMAND and not chosen:
        thread_id = new_thread_id()
        print(f"Conversation {thread_id}\n")
    elif command == LIST_COMMAND and not chosen:
        conversations = list_conversations(graph)
        for conversation in conversations:
            mark = "*" if conversation.thread_id == thread_id else " "
            print(f"{mark} {conversation.thread_id}  {conversation.title}")
        print("" if conversations else "No conversations yet.\n")
    elif command in (OPEN_COMMAND, DELETE_COMMAND):
        if not chosen:
            print(f"Usage: {command} <conversation ID>\n")
        elif not count_turns(graph, chosen):
            print(f"Error: there is no conversation {chosen}. Type {LIST_COMMAND} to see them.\n")
        elif command == OPEN_COMMAND:
            thread_id = chosen
            print(f"Conversation {thread_id}. Earlier messages: {count_turns(graph, thread_id)}\n")
        elif input(f"Delete {chosen} and its documents? This can't be undone. (y/n) ").strip().lower() == "y":
            delete_conversation(graph, chosen)
            print(f"Deleted {chosen}.")
            if chosen == thread_id:
                thread_id = new_thread_id()
            print(f"Conversation {thread_id}\n")
        else:
            print("Not deleted.\n")
    else:
        return None
    return thread_id


def rename(graph: CompiledStateGraph, title: str, thread_id: str) -> None:
    """Rename this conversation."""
    if not title:
        print(f"Usage: {RENAME_COMMAND} <new title>\n")
    elif not conversation_title(graph, thread_id):
        print("Error: ask something first. An empty conversation isn't saved.\n")
    else:
        rename_conversation(graph, thread_id, title)
        print(f"Renamed to: {conversation_title(graph, thread_id)}\n")


def export(graph: CompiledStateGraph, path: str, thread_id: str) -> None:
    """Save this conversation as a Markdown file."""
    title = conversation_title(graph, thread_id)
    if not title:
        print("Error: there is nothing to export yet.\n")
        return
    file = Path(path).expanduser() if path else Path(export_file_name(title, thread_id))
    try:
        file.write_text(export_markdown(graph, thread_id), encoding="utf-8")
    except OSError as exc:
        print(f"Error: could not save {file}: {exc.strerror or exc}\n")
    else:
        print(f"Saved to {file.resolve()}\n")


def count_turns(graph: CompiledStateGraph, thread_id: str) -> int:
    """Return how many messages the user has sent in a conversation."""
    state = graph.get_state(thread_config(thread_id)).values
    return len(split_turns(state.get("messages", [])))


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
        get_document_store()  # opened now, so a wrong encryption key is reported at startup
    except (ValidationError, LLMConfigError, ValueError) as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return 1

    print(f"Chatting with {settings.llm_provider}. Type 'exit' to quit, or press Ctrl+C to stop a reply.")
    print(f"Conversations: {NEW_COMMAND}, {LIST_COMMAND}, {OPEN_COMMAND} <ID>, {DELETE_COMMAND} <ID>")
    print(f"This conversation: {RENAME_COMMAND} <title>, {EXPORT_COMMAND} [file]")
    print(f"Documents: {UPLOAD_COMMAND} <file>, {FILES_COMMAND}, {REMOVE_COMMAND} <file>")
    print(f"Memory: {MEMORY_COMMAND}, {FORGET_COMMAND} <number>")
    print(f"Conversation {thread_id}. Earlier messages: {count_turns(graph, thread_id)}\n")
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

        try:
            next_thread_id = run_conversation_command(graph, text, thread_id)
        except (EOFError, KeyboardInterrupt):  # while confirming a deletion
            print()
            return 0
        if next_thread_id:
            thread_id = next_thread_id
            continue

        if run_memory_command(text) or run_file_command(text, thread_id):
            continue

        # The checkpointer loads this thread's history and adds the new message to it.
        try:
            with counting():  # the graph stores the count on the answer
                result = graph.invoke({"messages": [HumanMessage(text)]}, thread_config(thread_id))
        except LLMUnavailableError as exc:
            print(f"Error: {exc}\nYour message was not answered. Please send it again.\n")
            continue
        except GraphRecursionError:
            print("Error: the agent used too many tool calls without reaching an answer.\n")
            continue
        except KeyboardInterrupt:  # Ctrl+C stops this reply, not the chat
            print("\nStopped. Your message was not answered. Type 'exit' to quit.\n")
            continue
        logger.info("routed to %s: %s", result["agent"], result["route_reason"])
        print_tool_calls(current_turn(result["messages"]))
        answer = result["messages"][-1]
        print(f"Bot [{result['agent']}]: {answer.text}")
        if note := answer.response_metadata.get("memory_note"):
            print(f"({note})")
        if used := describe_tokens(answer.response_metadata.get(METADATA_KEY)):
            print(f"({used})")
        print()


if __name__ == "__main__":
    raise SystemExit(main())
