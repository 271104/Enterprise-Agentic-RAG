"""Application configuration loaded from environment variables."""

import os
from importlib.util import find_spec
from dataclasses import dataclass

from dotenv import load_dotenv

load_dotenv()


@dataclass(frozen=True)
class Settings:
    gemini_api_key: str | None = os.getenv("GEMINI_API_KEY")
    embedding_provider: str = os.getenv("EMBEDDING_PROVIDER", "gemini").lower()
    qdrant_url: str | None = os.getenv("QDRANT_CLUSTER_ENDPOINT")
    qdrant_api_key: str | None = os.getenv("QDRANT_API_KEY")
    qdrant_collection: str = os.getenv("QDRANT_COLLECTION", "enterprise_rag")
    # Local mode: an on-disk Qdrant store used when no cluster endpoint is configured.
    # Only one process can open it at a time (run ingestion before starting the API).
    qdrant_local_path: str | None = os.getenv("QDRANT_LOCAL_PATH")
    groq_api_key: str | None = os.getenv("GROQ_API_KEY")
    portkey_api_key: str | None = os.getenv("PORTKEY_API_KEY")
    # "portkey" routes LLM calls through the Portkey gateway (fallback, cache, retries);
    # "groq" calls Groq's OpenAI-compatible API directly, for local runs without Portkey.
    llm_gateway: str = os.getenv("LLM_GATEWAY", "portkey").lower()
    groq_slug: str = os.getenv("GROQ_SLUG", "rag")
    groq_slug_2: str = os.getenv("GROQ_SLUG_2", "brag")
    # Groq model IDs. Groq retires models periodically; override these without a code change.
    primary_model: str = os.getenv("GROQ_PRIMARY_MODEL", "openai/gpt-oss-120b")
    fallback_model: str = os.getenv("GROQ_FALLBACK_MODEL", "openai/gpt-oss-20b")
    guard_model: str = os.getenv("GUARD_MODEL", "openai/gpt-oss-20b")
    # Minimum embedding similarity for a guardrail intent match; below it the message is treated
    # as in scope. The first message of a conversation uses a low value (nearest example wins);
    # follow-ups in a conversation with history use a higher one, because short context-dependent
    # requests ("put that in a table") otherwise land near unrelated block examples.
    guard_similarity_threshold: float = float(os.getenv("GUARD_SIMILARITY_THRESHOLD", "0.3"))
    guard_followup_similarity_threshold: float = float(
        os.getenv("GUARD_FOLLOWUP_SIMILARITY_THRESHOLD", "0.45")
    )
    logfire_token: str | None = os.getenv("LOGFIRE_TOKEN")
    # Record request arguments (the user's question) and LLM prompts, responses and token usage
    # in Logfire traces. Off by default because they contain user questions and document text.
    logfire_capture_content: bool = os.getenv("LOGFIRE_CAPTURE_CONTENT", "false").lower() == "true"
    langsmith_tracing: str = os.getenv("LANGSMITH_TRACING", "false")
    langsmith_api_key: str | None = os.getenv("LANGSMITH_API_KEY")
    langsmith_project: str = os.getenv("LANGSMITH_PROJECT", "enterprise-agentic-rag")
    langsmith_endpoint: str = os.getenv("LANGSMITH_ENDPOINT", "https://api.smith.langchain.com")

    def validate_runtime(self) -> None:
        """Raise a readable error when required runtime integrations are unconfigured."""
        required = {"GROQ_API_KEY": self.groq_api_key}
        if not self.qdrant_local_path:
            required["QDRANT_CLUSTER_ENDPOINT"] = self.qdrant_url
        if self.llm_gateway == "portkey":
            required["PORTKEY_API_KEY"] = self.portkey_api_key
        elif self.llm_gateway != "groq":
            raise RuntimeError("LLM_GATEWAY must be 'portkey' or 'groq'")
        if self.embedding_provider == "gemini":
            required["GEMINI_API_KEY"] = self.gemini_api_key
        elif self.embedding_provider != "local":
            raise RuntimeError("EMBEDDING_PROVIDER must be 'gemini' or 'local'")
        elif find_spec("sentence_transformers") is None:
            raise RuntimeError(
                "sentence-transformers must be installed when EMBEDDING_PROVIDER=local"
            )
        missing = [name for name, value in required.items() if not value]
        if missing:
            raise RuntimeError("Missing required configuration: " + ", ".join(missing))


settings = Settings()

# LangChain reads these variables directly for optional tracing.
os.environ["LANGCHAIN_TRACING_V2"] = settings.langsmith_tracing
os.environ["LANGCHAIN_API_KEY"] = settings.langsmith_api_key or ""
os.environ["LANGCHAIN_PROJECT"] = settings.langsmith_project
os.environ["LANGCHAIN_ENDPOINT"] = settings.langsmith_endpoint
