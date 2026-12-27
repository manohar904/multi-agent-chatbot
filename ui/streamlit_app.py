"""Web chat. Run from the project folder with: uv run streamlit run ui/streamlit_app.py"""

import re
import sys
import uuid
from functools import partial
from pathlib import Path

import streamlit as st
from langgraph.errors import GraphRecursionError
from langgraph.graph.state import CompiledStateGraph
from pydantic import ValidationError

# Streamlit only puts ui/ on the import path, so add the project folder.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.chat import (
    MAX_SAVED_TITLE_CHARS,
    AnswerReplaced,
    Conversation,
    Counted,
    MemoryUpdated,
    Routed,
    Token,
    ToolFinished,
    ToolStarted,
    ToolUse,
    conversation_title,
    delete_conversation,
    describe_tokens,
    export_file_name,
    export_markdown,
    list_conversations,
    load_turns,
    rename_conversation,
    stream_reply,
)
from app.config import get_settings
from app.documents.reader import SUPPORTED_TYPES, DocumentError
from app.documents.store import get_document_store
from app.graph import build_graph
from app.llm import LLMConfigError, LLMUnavailableError, get_backup_llm, get_llm
from app.logs import configure_logging
from app.memory import get_checkpointer
from app.user_facts import get_fact_store
from app.users import OWNER_SEPARATOR, UserError, UserStore, owns

_CODE_OR_SPECIAL = re.compile(r"(```.*?(?:```|\Z)|`[^`\n]*`)|(\$)|(!\[)", re.DOTALL)


@st.cache_resource
def get_graph() -> CompiledStateGraph:
    """Build the graph once. Streamlit reruns this whole file on every interaction."""
    settings = get_settings()
    configure_logging(settings.log_level)
    get_document_store()  # opened now, so a wrong encryption key is reported at startup
    return build_graph(get_llm(settings), get_checkpointer(settings), get_backup_llm(settings))


def to_markdown(text: str) -> str:
    """Make model text safe to show: outside code, `$` isn't a formula and images aren't loaded.

    Loading images from model text could leak data if a web page tricked the model.
    """
    return _CODE_OR_SPECIAL.sub(lambda m: m[1] or (r"\$" if m[2] else r"!\["), text)


def show_agent(target, agent: str, reason: str, tokens: dict[str, int] | None = None) -> None:
    """Show who is answering, why, and, once the reply is finished, the tokens it used."""
    used = f" · {describe_tokens(tokens)}" if tokens else ""
    target.caption(f"**{agent}** agent · {to_markdown(reason)}{used}")


def show_memory_note(target, note: str) -> None:
    """Say which facts about the user were saved or forgotten."""
    target.caption(f":material/bookmark: {to_markdown(note)}")


def show_tool(use: ToolUse) -> None:
    """Show a tool call that can be opened to see its input and output."""
    with st.expander(f"{use.name} {'failed' if use.is_error else 'used'}", icon=":material/build:"):
        st.json(use.args)
        st.code(use.result, language=None, wrap_lines=True)


def show_history(graph: CompiledStateGraph, thread_id: str) -> None:
    """Redraw the conversation from the checkpointer."""
    for turn in load_turns(graph, thread_id):
        st.chat_message("user").markdown(to_markdown(turn.question))
        with st.chat_message("assistant"):
            if turn.answer is None:
                st.caption("This message was not answered. Please send it again.")
                continue
            if turn.agent:
                show_agent(st, turn.agent, turn.reason or "", turn.tokens)
            if turn.memory_note:
                show_memory_note(st, turn.memory_note)
            for use in turn.tools:
                show_tool(use)
            st.markdown(to_markdown(turn.answer))


def show_live_reply(graph: CompiledStateGraph, question: str, thread_id: str) -> None:
    """Draw the reply while it is being produced."""
    header, note, tools, answer = st.empty(), st.empty(), st.container(), st.empty()
    header.caption("Choosing an agent...")
    reply, routed = "", ("", "")
    for event in stream_reply(graph, question, thread_id):
        match event:
            case Routed(agent, reason):
                routed = (agent, reason)
                show_agent(header, agent, reason)
            case Counted(tokens):
                show_agent(header, *routed, tokens)
            case MemoryUpdated(text):
                show_memory_note(note, text)
            case ToolStarted(name):
                reply = ""  # text before a tool call is not the final answer
                answer.caption(f"Running {name}...")
            case ToolFinished(use):
                with tools:
                    show_tool(use)
                answer.caption("Writing the answer...")
            case Token(piece):
                reply += piece
                answer.markdown(to_markdown(reply))
            case AnswerReplaced(text):
                reply = text
                answer.markdown(to_markdown(reply))


def show_documents(thread_id: str) -> None:
    """Let the user add and remove this conversation's documents."""
    store = get_document_store()
    st.subheader("Documents")
    # The key includes the conversation, so a new one starts with an empty uploader.
    uploads = st.file_uploader(
        "Ask questions about a file",
        type=list(SUPPORTED_TYPES),
        accept_multiple_files=True,
        key=f"uploads-{thread_id}",
    )
    indexed = st.session_state.setdefault("indexed", set())
    for file in uploads:
        if file.file_id in indexed:  # this code runs again on every interaction
            continue
        with st.spinner(f"Reading {file.name}..."):
            try:
                store.add(thread_id, file.name, file.getvalue())
            except DocumentError as exc:
                st.error(str(exc))
                continue
        indexed.add(file.file_id)

    for document in store.documents(thread_id):
        name, button = st.columns([5, 1], vertical_alignment="center")
        name.caption(document.name + (f" ({document.pages} pages)" if document.pages else ""))
        if button.button("", icon=":material/delete:", key=f"delete-{document.name}", help="Remove"):
            store.remove(thread_id, document.name)
            st.rerun()
    st.caption("Files stay on this computer, but passages used in answers are sent to the model provider.")


def show_memory(user: str | None) -> None:
    """List the facts kept about the user across conversations, each with a delete button."""
    store = get_fact_store()
    if store is None:
        return
    owner = user or ""
    facts = store.facts(owner)
    st.subheader("Memory")
    if not facts:
        st.caption("Tell the chatbot about yourself, such as your home city, and it will remember it.")
        return
    for fact in facts:
        text, button = st.columns([5, 1], vertical_alignment="center")
        text.caption(to_markdown(fact.text))
        if button.button("", icon=":material/delete:", key=f"forget-{fact.id}", help="Forget"):
            store.remove(owner, fact.id)
            st.rerun()
    st.caption("These are sent to the model provider with each message.")


def open_conversation(thread_id: str) -> None:
    """Switch to a stored conversation."""
    st.query_params["thread"] = thread_id


def remove_conversation(graph: CompiledStateGraph, thread_id: str) -> None:
    """Delete a conversation. If it is the open one, start a new one."""
    delete_conversation(graph, thread_id)
    if st.query_params.get("thread") == thread_id:
        del st.query_params["thread"]


def save_title(graph: CompiledStateGraph, thread_id: str) -> None:
    """Rename a conversation to the title typed in its menu."""
    key = f"title-{thread_id}"
    rename_conversation(graph, thread_id, st.session_state[key])
    # An empty title brings back the first question, so show that in the box.
    st.session_state[key] = conversation_title(graph, thread_id)


def show_conversation_menu(graph: CompiledStateGraph, conversation: Conversation) -> None:
    """Rename, download or delete one conversation."""
    thread_id = conversation.thread_id
    with st.form(key=f"rename-{thread_id}", border=False):
        st.text_input("Title", value=conversation.full_title, max_chars=MAX_SAVED_TITLE_CHARS, key=f"title-{thread_id}")
        st.form_submit_button("Rename", on_click=save_title, args=(graph, thread_id))
    st.download_button(
        "Download as Markdown",
        data=partial(export_markdown, graph, thread_id),  # built only when clicked
        file_name=export_file_name(conversation.full_title, thread_id),
        mime="text/markdown",
        icon=":material/download:",
        key=f"export-{thread_id}",
        on_click="ignore",
    )
    st.divider()
    st.write("Delete this conversation and its documents? This can't be undone.")
    st.button(
        "Delete",
        key=f"delete-conversation-{thread_id}",
        type="primary",
        on_click=remove_conversation,
        args=(graph, thread_id),
    )


def show_conversations(graph: CompiledStateGraph, conversations: list[Conversation], thread_id: str) -> None:
    """List past conversations, to reopen, rename, download or delete. The open one has a border."""
    if not conversations:
        return
    st.subheader("Conversations")
    for conversation in conversations:
        title, menu = st.columns([4, 1], vertical_alignment="center")
        title.button(
            to_markdown(conversation.title),
            key=f"open-{conversation.thread_id}",
            type="secondary" if conversation.thread_id == thread_id else "tertiary",
            on_click=open_conversation,
            args=(conversation.thread_id,),
        )
        # With its own state, an open popover closes when its conversation is deleted. Otherwise
        # the browser would reuse it for the next one, and a double-click would delete both.
        options = menu.popover(
            "",
            icon=":material/more_vert:",
            type="tertiary",
            help="Rename, download or delete",
            key=f"menu-{conversation.thread_id}",
            on_change="rerun",
        )
        with options:
            show_conversation_menu(graph, conversation)


def current_thread_id(user: str | None) -> str:
    """Keep the conversation ID in the URL, so refreshing the page doesn't lose the chat.

    With a login, IDs start with the user's name, and another user's conversation can't be opened.
    """
    if "thread" not in st.query_params or (user and not owns(user, st.query_params["thread"])):
        prefix = user + OWNER_SEPARATOR if user else ""
        st.query_params["thread"] = prefix + uuid.uuid4().hex[:8]
    return st.query_params["thread"]


@st.cache_resource
def get_users() -> UserStore:
    """One store for every session, so wrong passwords are counted across browser tabs."""
    return UserStore(get_settings().users_path)


def log_in(users: UserStore) -> str | None:
    """Return the logged-in user. Without any users, there is no login and this returns None."""
    if not users.names():
        if get_settings().require_login:  # the app can be reached from the network
            st.error(
                "Logins are required, but no user exists yet. Add one on the computer running the app, "
                "with: docker compose exec chatbot python -m app.users add <name>"
            )
            st.stop()
        return None
    if user := st.session_state.get("user"):
        return user
    with st.form("login"):
        st.subheader("Log in")
        name = st.text_input("Name", key="login-name")
        password = st.text_input("Password", type="password", key="login-password")
        submitted = st.form_submit_button("Log in", type="primary")
    if submitted:
        try:
            if users.check(name.strip().lower(), password):
                st.session_state["user"] = name.strip().lower()
                st.query_params.pop("thread", None)  # never continue the previous user's conversation
                st.rerun()
            st.error("Wrong name or password.")
        except UserError as exc:
            st.error(str(exc))
    st.stop()


def log_out() -> None:
    """Forget the user and the open conversation."""
    st.session_state.pop("user", None)
    st.query_params.pop("thread", None)


def main() -> None:
    """Draw the page."""
    st.set_page_config(page_title="Multi-agent chatbot", page_icon=":material/forum:")
    st.title("Multi-agent chatbot")
    try:
        graph = get_graph()
        settings = get_settings()
    except (ValidationError, LLMConfigError, ValueError) as exc:
        st.error(f"Configuration error: {exc}")
        st.stop()

    user = log_in(get_users())
    with st.sidebar:
        if st.button("New conversation", icon=":material/add:", width="stretch"):
            st.query_params.pop("thread", None)
        thread_id = current_thread_id(user)
        show_documents(thread_id)
        conversations = list_conversations(graph, user + OWNER_SEPARATOR if user else "")
        show_conversations(graph, conversations, thread_id)
        show_memory(user)
        st.divider()
        if user:
            st.caption(f"Logged in as **{user}**")
            st.button("Log out", key="log-out", icon=":material/logout:", on_click=log_out)
        st.caption(f"Conversation: {thread_id}")
        st.caption(f"Model provider: {settings.llm_provider}")
        st.caption(f"Memory: {settings.memory_backend}")

    show_history(graph, thread_id)

    if text := st.chat_input("Ask a question, or about a document you added"):
        st.chat_message("user").markdown(to_markdown(text))
        with st.chat_message("assistant"):
            try:
                show_live_reply(graph, text, thread_id)
            except LLMUnavailableError as exc:
                st.error(f"{exc}\n\nYour message was not answered. Please send it again.")
            except GraphRecursionError:
                st.error("The agent used too many tool calls without reaching an answer.")
            else:
                # The sidebar was drawn before this message, so move this conversation to the top.
                if not conversations or conversations[0].thread_id != thread_id:
                    st.rerun()


main()
