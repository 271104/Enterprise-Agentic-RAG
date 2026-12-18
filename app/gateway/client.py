import logfire
from portkey_ai import Portkey, createHeaders, PORTKEY_GATEWAY_URL
from langchain_openai import ChatOpenAI

from app.config import settings


# Production gateway config:
#   - Fallback: primary @rag/<GROQ_PRIMARY_MODEL> → @brag/<GROQ_FALLBACK_MODEL> on failure
#   - Cache: semantic mode (requires Portkey Enterprise — silently falls back to simple on free/starter)
#   - Retry: 2 attempts on rate limit / server error before triggering the fallback target
GATEWAY_CONFIG = {
    "strategy": {"mode": "fallback"},
    "cache": {"mode": "simple"},
    "retry": {"attempts": 2, "on_status_codes": [429, 503]},
    "targets": [
        {"override_params": {"model": f"@{settings.groq_slug}/{settings.primary_model}"}},
        {"override_params": {"model": f"@{settings.groq_slug_2}/{settings.fallback_model}"}},
    ],
}

GROQ_BASE_URL = "https://api.groq.com/openai/v1"


class _GroqDirectCompletions:
    """chat.completions.create() against Groq directly, falling back like the Portkey config."""

    def __init__(self):
        self._client = None

    def create(self, **kwargs):
        if self._client is None:
            from openai import OpenAI

            self._client = OpenAI(api_key=settings.groq_api_key, base_url=GROQ_BASE_URL)
        models = (settings.primary_model, settings.fallback_model)
        for i, model in enumerate(models):
            try:
                return self._client.chat.completions.create(model=model, **kwargs)
            except Exception as exc:
                if i == len(models) - 1:
                    raise
                logfire.warning(
                    "Primary model failed; using fallback",
                    model=model,
                    fallback=models[i + 1],
                    error_type=type(exc).__name__,
                )


class GroqDirectClient:
    """Minimal stand-in for the Portkey client when LLM_GATEWAY=groq (no gateway cache)."""

    def __init__(self):
        self.chat = type("Chat", (), {"completions": _GroqDirectCompletions()})()


# Named for the production path; with LLM_GATEWAY=groq it talks to Groq directly.
portkey_client = (
    GroqDirectClient()
    if settings.llm_gateway == "groq"
    else Portkey(api_key=settings.portkey_api_key, config=GATEWAY_CONFIG)
)


def get_langchain_llm(feature: str = "rag") -> ChatOpenAI:
    """
    Returns a Portkey-backed ChatOpenAI — a drop-in for ChatGroq in LangChain nodes
    (or one pointed straight at Groq when LLM_GATEWAY=groq).

    Why ChatOpenAI and not ChatGroq:
      Portkey is a proxy. It exposes an OpenAI-compatible endpoint at PORTKEY_GATEWAY_URL.
      ChatGroq is hardwired to Groq's API and does not support routing through a proxy.
      ChatOpenAI supports base_url (points at Portkey) and default_headers (passes Portkey
      auth + config). The @rag/model-name format is Portkey-specific — Groq's own client
      does not understand it. You are still using Groq models; Portkey is just in the middle.
    """
    if settings.llm_gateway == "groq":
        return ChatOpenAI(
            api_key=settings.groq_api_key,
            base_url=GROQ_BASE_URL,
            model=settings.primary_model,
            temperature=0,
        )
    return ChatOpenAI(
        api_key=settings.portkey_api_key,
        base_url=PORTKEY_GATEWAY_URL,
        model=f"@{settings.groq_slug}/{settings.primary_model}",
        temperature=0,
        default_headers=createHeaders(
            api_key=settings.portkey_api_key,
            config=GATEWAY_CONFIG,
            metadata={"feature": feature, "_user": "rag-system", "environment": "production"},
        ),
    )


def extract_cache_status(response) -> str:
    """
    Pull x-portkey-cache-status from the Portkey native client response headers.
    Tries multiple attribute paths defensively — returns 'MISS' if not found.
    """
    for attr in ("_raw_response", "_response", "_http_response"):
        raw = getattr(response, attr, None)
        if raw is not None:
            status = getattr(raw, "headers", {}).get("x-portkey-cache-status", "")
            if status:
                return status.upper()
    return "MISS"
