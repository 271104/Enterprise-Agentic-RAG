import os
from typing import Annotated, List, TypedDict

# Messages kept per conversation. Older turns are dropped so checkpoints and prompts stay
# bounded however long a conversation runs.
MAX_HISTORY_MESSAGES = int(os.getenv("CONVERSATION_MAX_MESSAGES", "20"))


def append_recent_messages(existing: List[dict], new: List[dict]) -> List[dict]:
    """Append new messages to the history and keep only the most recent ones."""
    return (list(existing or []) + list(new or []))[-MAX_HISTORY_MESSAGES:]


class AgentState(TypedDict):
    # The reducer appends messages to the history (rather than replacing it) and trims it.
    messages: Annotated[List[dict], append_recent_messages]
    current_query: str
    documents: List[str]
    source_names: List[str]
    plan: List[str]
    status: str
    final_answer: str
