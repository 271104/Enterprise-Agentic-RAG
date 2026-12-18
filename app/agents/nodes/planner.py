import re

from app.agents.state import AgentState
from app.gateway import get_langchain_llm
from app.guardrails.colang_rules import OFF_TOPIC_RESPONSE
import logfire

# Portkey-backed LLM: fallback + cache + retry — same .invoke() interface as ChatGroq
_llm = None

CONVERSATIONAL = "CONVERSATIONAL"
OFF_TOPIC = "OFF_TOPIC"
MAX_SEARCH_QUERY_CHARS = 300
_REFUSAL_PREFIXES = (
    "i'm sorry",
    "i’m sorry",
    "i am sorry",
    "sorry,",
    "i can't",
    "i can’t",
    "i cannot",
)
_LABEL_PREFIX = re.compile(r"^(search\s+query|query|refined\s+query)\s*:\s*", re.IGNORECASE)


def normalize_decision(raw: str, user_message: str) -> str:
    """
    Turn the planner LLM output into CONVERSATIONAL, OFF_TOPIC or a usable search query.

    Models sometimes wrap the answer in quotes, add a label, repeat it twice, emit control
    characters or refuse. A refusal, empty or overlong output falls back to the user's own
    message as the search query, so retrieval never searches for the model's chatter.
    """
    text = re.sub(r"[\x00-\x1f\x7f]+", " ", raw or "")
    text = _LABEL_PREFIX.sub("", text.strip()).strip().strip("\"'`*").strip()
    text = re.sub(r"\s+", " ", text)

    if re.fullmatch(r"\W*conversational\W*", text, flags=re.IGNORECASE):
        return CONVERSATIONAL
    if re.fullmatch(r"\W*off[\s_-]?topic\W*", text, flags=re.IGNORECASE):
        return OFF_TOPIC

    if (
        not text
        or text.lower().startswith(_REFUSAL_PREFIXES)
        or len(text) > 2 * MAX_SEARCH_QUERY_CHARS
    ):
        return user_message.strip()[:MAX_SEARCH_QUERY_CHARS]

    # The same query emitted twice, back to back or separated by a space.
    for gap in (0, 1):
        half, odd = divmod(len(text) - gap, 2)
        if not odd and half >= 10 and text[:half] == text[half + gap :]:
            text = text[:half].strip()
            break

    if len(text) > MAX_SEARCH_QUERY_CHARS:
        return user_message.strip()[:MAX_SEARCH_QUERY_CHARS]
    return text


def planner_node(state: AgentState):
    """
    The Planner determines if a search is needed based on the ENTIRE conversation.
    """
    # Get the conversation history (excluding the latest message)
    history = ""
    for msg in state["messages"][:-1]:
        role = "User" if msg["role"] == "user" else "Assistant"
        history += f"{role}: {msg['content']}\n"

    user_message = state["messages"][-1]["content"] if state["messages"] else ""

    prompt = f"""
    You are an intelligent Assistant Planner. 
    Analyze the conversation history and the latest user message.
    
    CONVERSATION HISTORY:
    {history}
    
    LATEST MESSAGE:
    "{user_message}"
    
    Task:
    1. If the latest message is a greeting (hi, hello) or can be answered using ONLY the conversation history above (e.g., "what is my name", "put that in a table", "explain the second step"), respond with 'CONVERSATIONAL'.
    2. If it asks for something unrelated to Kubernetes, Intel hardware, networking or IT infrastructure, and is not about this conversation (e.g., recipes, poems, jokes, sports, travel, general knowledge), respond with 'OFF_TOPIC'.
    3. If it is a technical question about Kubernetes, Intel, or Networking that requires fresh documentation, output a refined search query.

    Output ONLY 'CONVERSATIONAL', 'OFF_TOPIC' or the search query.
    """

    global _llm
    if _llm is None:
        _llm = get_langchain_llm(feature="planner")

    with logfire.span("🧠 Planner Decision"):
        decision = normalize_decision(_llm.invoke(prompt).content, user_message)
        logfire.info(
            "Intent classified",
            conversational=decision == CONVERSATIONAL,
            off_topic=decision == OFF_TOPIC,
        )

    if decision == OFF_TOPIC:
        # Second line of defence behind the guardrails: refuse without retrieval or a second
        # LLM call. Matters most mid-conversation, where the guardrail threshold is looser.
        return {
            "current_query": OFF_TOPIC,
            "final_answer": OFF_TOPIC_RESPONSE,
            "status": "Declined: outside the assistant's scope.",
            "plan": ["Intent: Off-topic", "Retrieval: Skipped"],
            "messages": [{"role": "assistant", "content": OFF_TOPIC_RESPONSE}],
        }

    if decision == CONVERSATIONAL:
        return {
            "current_query": CONVERSATIONAL,
            "status": "Handling conversationally (using memory)...",
            "plan": ["Intent: Conversational/Memory", "Retrieval: Skipped"],
        }

    return {
        "current_query": decision,
        "status": f"Technical research needed. Searching for: {decision}",
        "plan": ["Intent: Technical", f"Search Term: {decision}"],
    }
