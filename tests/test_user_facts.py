import pytest
from langchain_core.messages import AIMessage, SystemMessage

from app import user_facts, users
from app.chat import MemoryUpdated, load_turns, stream_reply
from app.config import get_settings
from app.graph import build_graph
from app.memory import get_checkpointer
from app.user_facts import MAX_FACTS, FactStore, get_fact_store, owner_of
from tests.conftest import ScriptedLLM, to

PASSWORD = "a long password"


def decide(agent: str = "writing", reply: str = "", remember=(), forget=()):
    decision = to(agent, reply)
    return decision.model_copy(update={"remember": list(remember), "forget": list(forget)})


def chat(llm: ScriptedLLM):
    return build_graph(llm, get_checkpointer(get_settings()))


def test_facts_are_kept_per_user_without_repeats() -> None:
    store = FactStore()
    first = store.add("alice", "Lives in  Pune")
    assert first.text == "Lives in Pune"
    assert store.add("alice", "lives in pune") is None  # already saved
    store.add("bob", "Likes tea")
    assert [f.text for f in store.facts("alice")] == ["Lives in Pune"]
    assert store.remove("bob", first.id) is None  # not Bob's to delete
    assert store.remove("alice", first.id) == first
    assert store.facts("alice") == []


def test_the_oldest_fact_makes_room() -> None:
    store = FactStore()
    for number in range(MAX_FACTS + 1):
        store.add("", f"Fact {number}")
    facts = store.facts("")
    assert len(facts) == MAX_FACTS and facts[0].text == "Fact 1"


@pytest.mark.parametrize(("thread_id", "owner"), [("alice:1a2b", "alice"), ("1a2b3c4d", ""), (None, "")])
def test_the_owner_comes_from_the_conversation_id(thread_id, owner: str) -> None:
    assert owner_of(thread_id) == owner
    assert user_facts.OWNER_SEPARATOR == users.OWNER_SEPARATOR


def test_a_fact_is_saved_shown_and_used_in_later_conversations() -> None:
    llm = ScriptedLLM(
        routes=[decide(remember=["Lives in Pune"]), decide("travel")],
        replies=[AIMessage("Noted."), AIMessage("Here is a weekend near Pune.")],
    )
    graph = chat(llm)
    events = list(stream_reply(graph, "I live in Pune. Say hello in French.", "first"))
    assert MemoryUpdated("Saved to memory: Lives in Pune") in events
    assert load_turns(graph, "first")[0].memory_note == "Saved to memory: Lives in Pune"

    list(stream_reply(graph, "Plan a weekend trip near me", "second"))  # a new conversation
    fact = get_fact_store().facts("")[0]
    assert f"[{fact.id}] Lives in Pune" in llm._router_inputs[1][0].text
    agent_prompt = llm._agent_inputs[1][0]
    assert isinstance(agent_prompt, SystemMessage) and f"[{fact.id}] Lives in Pune" in agent_prompt.text
    assert load_turns(graph, "second")[0].memory_note == ""  # nothing new this time


def test_the_router_can_forget_and_replace_a_fact() -> None:
    store = get_fact_store()
    old = store.add("", "Lives in Pune")
    llm = ScriptedLLM(routes=[decide("direct", "Got it.", remember=["Lives in Delhi"], forget=[old.id, 999])])
    events = list(stream_reply(chat(llm), "I moved to Delhi", "t"))
    assert MemoryUpdated("Saved to memory: Lives in Delhi. Forgotten: Lives in Pune") in events
    assert [f.text for f in store.facts("")] == ["Lives in Delhi"]


@pytest.mark.parametrize("secret", ["My password is hunter22", "Card 4111 1111 1111 1111", "PIN is 4321"])
def test_secrets_are_never_saved(secret: str) -> None:
    llm = ScriptedLLM(routes=[decide("direct", "Okay.", remember=[secret])])
    list(stream_reply(chat(llm), "remember this", "t"))
    assert get_fact_store().facts("") == []


def test_users_see_only_their_own_facts() -> None:
    get_fact_store().add("alice", "Lives in Pune")
    llm = ScriptedLLM(routes=[decide()], replies=[AIMessage("Hi.")])
    list(stream_reply(chat(llm), "where do I live?", "bob:1a2b"))
    assert "Lives in Pune" not in llm._router_inputs[0][0].text
    assert "No facts are saved yet." in llm._router_inputs[0][0].text


def test_memory_can_be_turned_off(monkeypatch) -> None:
    monkeypatch.setenv("REMEMBER_FACTS", "false")
    get_settings.cache_clear()
    get_fact_store.cache_clear()
    llm = ScriptedLLM(routes=[decide("direct", "Okay.", remember=["Lives in Pune"])])
    events = list(stream_reply(chat(llm), "I live in Pune", "t"))
    assert get_fact_store() is None
    assert not any(isinstance(e, MemoryUpdated) for e in events)
    assert "remember" not in llm._router_inputs[0][0].text.split("Uploaded files")[1]


def test_removing_a_user_removes_their_facts(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("USERS_PATH", str(tmp_path / "users.json"))
    users.UserStore(tmp_path / "users.json").add("alice", PASSWORD)
    get_fact_store().add("alice", "Lives in Pune")
    get_fact_store().add("bob", "Likes tea")
    assert users.main(["remove", "alice"]) == 0
    assert get_fact_store().facts("alice") == []
    assert [f.text for f in get_fact_store().facts("bob")] == ["Likes tea"]
