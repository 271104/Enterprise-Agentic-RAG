import logfire
from app.config import settings
from app.guardrails.colang_rules import (
    COLANG_CONTENT,
    PASS_MARKER,
    RAIL_RESPONSES,
    build_yaml_content,
)


# One rails instance per similarity threshold: first messages and follow-ups.
_rails = None
_followup_rails = None

# Returned when the guardrail cannot reach a decision. The gate fails closed: an error or an
# unexpected NeMo output blocks the request instead of letting it through unchecked.
GUARD_UNAVAILABLE_RESPONSE = (
    "The safety check could not be completed, so this request was not processed. "
    "Please try again later."
)


def _build_rails(threshold: float, llm):
    from nemoguardrails import LLMRails, RailsConfig

    from app.guardrails import exact_index

    # Without annoy (no prebuilt wheels; needs a C++ compiler) use an exact numpy index.
    provider = None if exact_index.annoy_available() else exact_index.PROVIDER_NAME
    config = RailsConfig.from_content(
        colang_content=COLANG_CONTENT,
        yaml_content=build_yaml_content(threshold, search_provider=provider),
    )
    rails = LLMRails(config, llm=llm)
    if provider:
        exact_index.register(rails)
    return rails


def initialize_rails() -> None:
    """
    Build the NeMo LLMRails instances at app startup.
    Intents are matched by local embedding similarity only and every flow has a canned reply,
    so the gate makes no LLM call. NeMo still requires an LLM object, which stays unused.
    """
    global _rails, _followup_rails

    from langchain_groq import ChatGroq

    guard_llm = ChatGroq(api_key=settings.groq_api_key, model=settings.guard_model, temperature=0)
    _rails = _build_rails(settings.guard_similarity_threshold, guard_llm)
    _followup_rails = _build_rails(settings.guard_followup_similarity_threshold, guard_llm)
    logfire.info(
        "NeMo Guardrails initialised (embedding intent matching)",
        threshold=settings.guard_similarity_threshold,
        followup_threshold=settings.guard_followup_similarity_threshold,
    )


def guard(message: str, follow_up: bool = False) -> tuple[bool, str | None]:
    """
    Run a user message through the NeMo rails gate.

    follow_up: True when the message continues a conversation that already has history; a
    stricter match is then required before a rail fires.

    Returns:
        (True,  rail_response) — a rail handled or blocked the message, or the check could not
                                 be completed; return this response and skip the RAG pipeline.
        (False, None)          — the message was classified as in scope; proceed to LangGraph.
    """
    rails = (_followup_rails or _rails) if follow_up else _rails
    if rails is None:
        logfire.warning("Guardrails not initialised — skipping gate.")
        return False, None

    with logfire.span("Guardrails Check", follow_up=follow_up):
        try:
            result = rails.generate(messages=[{"role": "user", "content": message}])
        except Exception as exc:
            logfire.error("Guardrails check failed", error_type=type(exc).__name__)
            return True, GUARD_UNAVAILABLE_RESPONSE

        # NeMo returns {'role': 'assistant', 'content': '...'} — extract text
        content = result.get("content", "") if isinstance(result, dict) else str(result)
        content = (content or "").strip()

        if content == PASS_MARKER:
            logfire.info("Guardrails passed.")
            return False, None

        if content in RAIL_RESPONSES:
            logfire.info("Guardrails fired", message_length=len(message))
            return True, content

        # NeMo reports internal errors as ordinary text; never treat that as a pass.
        logfire.error("Guardrails returned an unexpected response; failing closed.")
        return True, GUARD_UNAVAILABLE_RESPONSE
