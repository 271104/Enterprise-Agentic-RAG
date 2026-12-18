"""Bounded, process-local conversation memory for the LangGraph agent.

LangGraph's in-memory checkpointer keeps every checkpoint of every step for every thread and
never forgets a thread, so a long-running process grows without limit. ConversationStore
bounds that with public LangGraph APIs only:

* at most ``max_threads`` conversations are kept; the least recently used are deleted, as are
  conversations idle for longer than ``ttl_seconds``;
* after each turn a conversation is compacted to a single checkpoint holding its latest state
  (the message history itself is trimmed by the AgentState reducer).

Requests on the same conversation are serialized with a per-thread lock so compaction never
races with a graph run on that thread.
"""

import os
import threading
import time
from collections import OrderedDict
from contextlib import contextmanager

import logfire

# The node that runs last before END: re-seeding state "as" this node leaves the graph ready
# for the next turn instead of resuming mid-run.
_LAST_NODE = "responder"


class ConversationStore:
    def __init__(self, agent, checkpointer, max_threads: int, ttl_seconds: float):
        if max_threads < 1 or ttl_seconds <= 0:
            raise ValueError("max_threads and ttl_seconds must be positive")
        self.agent = agent
        self.checkpointer = checkpointer
        self.max_threads = max_threads
        self.ttl_seconds = ttl_seconds
        self._last_used: OrderedDict[str, float] = OrderedDict()
        self._locks: dict[str, threading.Lock] = {}
        self._guard = threading.Lock()

    @contextmanager
    def conversation(self, thread_id: str):
        """Hold the thread's lock for one request, then compact it and evict old threads."""
        with self._guard:
            lock = self._locks.setdefault(thread_id, threading.Lock())
        with lock:
            try:
                yield
            finally:
                self._compact(thread_id)
        self._touch_and_evict(thread_id)

    def has_history(self, thread_id: str) -> bool:
        """True when the conversation already holds messages."""
        with self._guard:
            if thread_id not in self._last_used:
                return False
        snapshot = self.agent.get_state(self._config(thread_id))
        return bool((snapshot.values or {}).get("messages"))

    def thread_count(self) -> int:
        with self._guard:
            return len(self._last_used)

    @staticmethod
    def _config(thread_id: str) -> dict:
        return {"configurable": {"thread_id": thread_id}}

    def _compact(self, thread_id: str) -> None:
        config = self._config(thread_id)
        values = dict(self.agent.get_state(config).values or {})
        if not values:
            return
        self.checkpointer.delete_thread(thread_id)
        self.agent.update_state(config, values, as_node=_LAST_NODE)

    def _touch_and_evict(self, thread_id: str) -> None:
        now = time.monotonic()
        with self._guard:
            self._last_used[thread_id] = now
            self._last_used.move_to_end(thread_id)
            expired = [t for t, used in self._last_used.items() if now - used > self.ttl_seconds]
            overflow = max(0, len(self._last_used) - len(expired) - self.max_threads)
            victims = expired + [t for t in self._last_used if t not in expired][:overflow]
            evicted = 0
            for victim in victims:
                lock = self._locks.get(victim)
                # Skip threads with a request in flight; they are reconsidered next time.
                if victim == thread_id or (lock is not None and lock.locked()):
                    continue
                self._last_used.pop(victim, None)
                self._locks.pop(victim, None)
                self.checkpointer.delete_thread(victim)
                evicted += 1
        if evicted:
            logfire.info("Evicted conversations", count=evicted)


def store_from_env(agent, checkpointer) -> ConversationStore:
    return ConversationStore(
        agent,
        checkpointer,
        max_threads=int(os.getenv("CONVERSATION_MAX_THREADS", "1000")),
        ttl_seconds=float(os.getenv("CONVERSATION_TTL_SECONDS", str(24 * 3600))),
    )
