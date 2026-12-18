from typing import Annotated, List, TypedDict

import pytest
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, StateGraph

from app.agents import memory
from app.agents.state import MAX_HISTORY_MESSAGES, append_recent_messages


class State(TypedDict):
    messages: Annotated[List[dict], append_recent_messages]


def _agent():
    def planner(_state):
        return {}

    def responder(state):
        return {"messages": [{"role": "assistant", "content": str(len(state["messages"]))}]}

    graph = StateGraph(State)
    graph.add_node("planner", planner)
    graph.add_node("responder", responder)
    graph.set_entry_point("planner")
    graph.add_edge("planner", "responder")
    graph.add_edge("responder", END)
    checkpointer = MemorySaver()
    return graph.compile(checkpointer=checkpointer), checkpointer


def _turn(store, agent, thread_id, text="question"):
    with store.conversation(thread_id):
        agent.invoke(
            {"messages": [{"role": "user", "content": text}]},
            {"configurable": {"thread_id": thread_id}},
        )


def test_history_reducer_keeps_most_recent_messages():
    old = [{"content": i} for i in range(MAX_HISTORY_MESSAGES)]
    merged = append_recent_messages(old, [{"content": "new"}])
    assert len(merged) == MAX_HISTORY_MESSAGES
    assert merged[-1] == {"content": "new"}
    assert merged[0] == {"content": 1}


def test_conversation_is_compacted_to_one_checkpoint_and_keeps_working():
    agent, checkpointer = _agent()
    store = memory.ConversationStore(agent, checkpointer, max_threads=10, ttl_seconds=60)
    config = {"configurable": {"thread_id": "a"}}
    for i in range(5):
        _turn(store, agent, "a", f"q{i}")
    assert len(list(checkpointer.list(config))) == 1
    state = agent.get_state(config)
    assert state.next == ()
    assert [m["content"] for m in state.values["messages"] if m["role"] == "user"] == [
        f"q{i}" for i in range(5)
    ]
    assert store.has_history("a")


def test_least_recently_used_conversations_are_evicted():
    agent, checkpointer = _agent()
    store = memory.ConversationStore(agent, checkpointer, max_threads=2, ttl_seconds=60)
    for thread_id in ["a", "b", "a", "c"]:
        _turn(store, agent, thread_id)
    assert store.thread_count() == 2
    assert not store.has_history("b")
    assert store.has_history("a") and store.has_history("c")
    assert agent.get_state({"configurable": {"thread_id": "b"}}).values == {}


def test_idle_conversations_expire(monkeypatch):
    agent, checkpointer = _agent()
    store = memory.ConversationStore(agent, checkpointer, max_threads=10, ttl_seconds=30)
    clock = [1000.0]
    monkeypatch.setattr(memory.time, "monotonic", lambda: clock[0])
    _turn(store, agent, "old")
    clock[0] += 31
    _turn(store, agent, "new")
    assert not store.has_history("old")
    assert store.has_history("new")


def test_store_rejects_invalid_limits():
    with pytest.raises(ValueError):
        memory.ConversationStore(None, None, max_threads=0, ttl_seconds=10)
