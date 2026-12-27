from pathlib import Path

import pytest
import streamlit as st
from langchain_core.messages import AIMessage
from streamlit.testing.v1 import AppTest

import app.llm
from app.documents.store import get_document_store
from app.users import UserStore
from tests.conftest import ScriptedLLM, to, tool_call

APP = str(Path(__file__).resolve().parents[1] / "ui" / "streamlit_app.py")


def start(monkeypatch: pytest.MonkeyPatch, llm: ScriptedLLM) -> AppTest:
    st.cache_resource.clear()
    monkeypatch.setattr(app.llm, "get_llm", lambda settings: llm)
    monkeypatch.setattr(app.llm, "get_backup_llm", lambda settings: None)
    return AppTest.from_file(APP, default_timeout=30).run()


def test_shows_the_agent_the_tool_and_the_answer(monkeypatch) -> None:
    llm = ScriptedLLM(
        routes=[to("math")], replies=[tool_call("calculate", expression="6*7"), AIMessage("It costs $42")]
    )
    page = start(monkeypatch, llm)
    page.chat_input[0].set_value("6 times 7").run()
    for _ in range(2):  # live, then redrawn from memory
        assert not page.exception
        reply = page.chat_message[1]
        assert "math" in reply.caption[0].value
        assert reply.expander[0].label == "calculate used"
        assert r"It costs \$42" in reply.markdown[0].value
        page.run()


def test_shows_a_clear_error(monkeypatch) -> None:
    page = start(monkeypatch, ScriptedLLM(routes=[TimeoutError()]))
    page.chat_input[0].set_value("how are you?").run()
    assert not page.exception
    assert "longer than 60 seconds" in page.error[0].value


def test_lists_and_removes_documents(monkeypatch) -> None:
    page = start(monkeypatch, ScriptedLLM())
    thread_id = page.query_params["thread"]
    store = get_document_store()
    store.add(thread_id, "lease.txt", b"The rent is 100.")
    page.run()
    assert "lease.txt" in [caption.value for caption in page.sidebar.caption]
    page.button(key="delete-lease.txt").click().run()
    assert not page.exception
    assert "lease.txt" not in [caption.value for caption in page.sidebar.caption]
    assert store.documents(thread_id) == []


def test_reopens_a_past_conversation(monkeypatch) -> None:
    page = start(monkeypatch, ScriptedLLM(routes=[to("direct", "Reply one"), to("direct", "Reply two")]))
    assert "Conversations" not in [heading.value for heading in page.sidebar.subheader]
    page.chat_input[0].set_value("question one").run()
    first = page.query_params["thread"]
    assert page.button(key=f"open-{first}").label == "question one"  # listed straight away

    page.sidebar.button[0].click().run()  # New conversation
    assert not page.chat_message
    page.chat_input[0].set_value("question two").run()
    titles = [b.label for b in page.sidebar.button if b.key and b.key.startswith("open-")]
    assert titles == ["question two", "question one"]

    page.button(key=f"open-{first}").click().run()
    assert not page.exception
    assert [message.markdown[0].value for message in page.chat_message] == ["question one", "Reply one"]


def test_deletes_conversations(monkeypatch) -> None:
    page = start(monkeypatch, ScriptedLLM(routes=[to("direct", "Reply one"), to("direct", "Reply two")]))
    page.chat_input[0].set_value("question one").run()
    first = page.query_params["thread"]
    page.sidebar.button[0].click().run()  # New conversation
    page.chat_input[0].set_value("question two").run()
    second = page.query_params["thread"]

    page.button(key=f"delete-conversation-{first}").click().run()  # not the open one
    assert page.query_params["thread"] == second
    assert page.chat_message[0].markdown[0].value == "question two"
    assert f"open-{first}" not in [button.key for button in page.button]

    page.button(key=f"delete-conversation-{second}").click().run()  # the open one
    assert not page.exception
    assert not page.chat_message
    assert page.query_params["thread"] not in (first, second)
    assert "Conversations" not in [heading.value for heading in page.sidebar.subheader]


def test_renames_and_offers_a_download(monkeypatch) -> None:
    page = start(monkeypatch, ScriptedLLM(routes=[to("direct", "Hello!")]))
    page.chat_input[0].set_value("hi there").run()
    thread_id = page.query_params["thread"]
    assert page.text_input(key=f"title-{thread_id}").value == "hi there"

    page.text_input(key=f"title-{thread_id}").set_value("Greetings")
    page.button(key=f"FormSubmitter:rename-{thread_id}-Rename").click().run()
    assert not page.exception
    assert page.button(key=f"open-{thread_id}").label == "Greetings"

    page.text_input(key=f"title-{thread_id}").set_value("")
    page.button(key=f"FormSubmitter:rename-{thread_id}-Rename").click().run()
    assert page.button(key=f"open-{thread_id}").label == "hi there"
    assert page.text_input(key=f"title-{thread_id}").value == "hi there"  # the box shows it too

    download = page.get("download_button")
    assert len(download) == 1


def test_with_users_the_chat_needs_a_login(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("USERS_PATH", str(tmp_path / "users.json"))
    UserStore(tmp_path / "users.json").add("alice", "a long password")
    page = start(monkeypatch, ScriptedLLM(routes=[to("direct", "Hello alice")]))
    assert not page.chat_input  # nothing but the login form
    page.text_input(key="login-name").set_value("alice")
    page.text_input(key="login-password").set_value("a wrong password")
    page.button(key="FormSubmitter:login-Log in").click().run()
    assert page.error[0].value == "Wrong name or password."
    assert not page.chat_input

    page.text_input(key="login-password").set_value("a long password")
    page.button(key="FormSubmitter:login-Log in").click().run()
    assert not page.exception
    assert page.query_params["thread"].startswith("alice:")
    page.chat_input[0].set_value("hi there").run()
    assert "Logged in as **alice**" in [caption.value for caption in page.sidebar.caption]

    page.button(key="log-out").click().run()
    assert not page.chat_input
    assert "thread" not in page.query_params


def test_another_users_conversation_cannot_be_opened(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("USERS_PATH", str(tmp_path / "users.json"))
    UserStore(tmp_path / "users.json").add("alice", "a long password")
    page = start(monkeypatch, ScriptedLLM())
    page.query_params["thread"] = "bob:1a2b3c4d"
    page.session_state["user"] = "alice"
    page.run()
    assert not page.exception
    assert page.query_params["thread"].startswith("alice:")


def test_shows_the_tokens_a_reply_used(monkeypatch) -> None:
    usage = {"input_tokens": 1000, "output_tokens": 200, "total_tokens": 1200}
    page = start(monkeypatch, ScriptedLLM(routes=[to("writing")], replies=[AIMessage("Bonjour.")], usage=usage))
    page.chat_input[0].set_value("hello in French").run()
    for _ in range(2):  # live, then redrawn from memory
        assert not page.exception
        assert page.chat_message[1].caption[0].value.endswith(" · 2,400 tokens in 2 model calls")
        page.run()


def test_lists_and_forgets_remembered_facts(monkeypatch) -> None:
    from app.user_facts import get_fact_store

    page = start(
        monkeypatch, ScriptedLLM(routes=[to("direct", "Noted.").model_copy(update={"remember": ["Lives in Pune"]})])
    )
    page.chat_input[0].set_value("I live in Pune").run()
    assert not page.exception
    assert page.chat_message[1].caption[1].value == ":material/bookmark: Saved to memory: Lives in Pune"
    assert "Lives in Pune" in [caption.value for caption in page.sidebar.caption]
    fact = get_fact_store().facts("")[0]
    page.button(key=f"forget-{fact.id}").click().run()
    assert get_fact_store().facts("") == []
    assert "Lives in Pune" not in [caption.value for caption in page.sidebar.caption]


def test_with_logins_required_nothing_is_shown_until_a_user_exists(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("USERS_PATH", str(tmp_path / "users.json"))
    monkeypatch.setenv("REQUIRE_LOGIN", "true")
    page = start(monkeypatch, ScriptedLLM())
    assert "no user exists yet" in page.error[0].value
    assert not page.chat_input and not page.sidebar.button
    UserStore(tmp_path / "users.json").add("alice", "a long password")
    page.run()
    assert page.text_input(key="login-name")  # the login form
