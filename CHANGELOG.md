# Changelog

## Unreleased

- Fixed the unsatisfiable `langsmith` pin in `requirements-prod.txt` and upgraded `pypdf`, `langchain`, `langgraph`, `langchain-nvidia-ai-endpoints` and `logfire` (plus `opentelemetry-api` and `soupsieve` pins) to versions without known advisories.
- Replaced the retired Groq models with configurable `GROQ_PRIMARY_MODEL`, `GROQ_FALLBACK_MODEL`, `GUARD_MODEL` and `JUDGE_MODEL` settings.
- Guardrails now classify intents by embedding similarity (no LLM call at the gate), allow a message only on an explicit in-scope result, and fail closed on errors; added a harmful-request rail and follow-up handling.
- Fixed the `evals` package failing to import (`os` not imported in `guardrails_eval.py`).
- Applied `ruff format` and resolved lint errors so the CI checks pass.
- Made ingestion idempotent with deterministic point IDs and cleanup of leftover chunks; added `--parse-only` and regenerated the tracked `processed_data/`.
- HTML, Office and PDF loaders now emit paragraph breaks (HTML keeps inline elements in their sentence and preserves `<pre>` lines); chunks overlap by 200 characters; PDF fallback text stays in page order.
- Bounded conversation memory (thread limit, idle expiry, per-turn compaction, trimmed history) and serialized requests per conversation.
- Normalized planner output so refusals, labels, duplicated or overlong output never become the search query.
- Responses include `source_documents` (file names), context passages carry their source, and the UIs show them; embedding calls retry rate limits for up to about a minute.
- Added a local mode for demos and development: `QDRANT_LOCAL_PATH` runs Qdrant embedded on disk, and `LLM_GATEWAY=groq` calls Groq directly (primary model, then fallback) without Portkey.
- Logfire: the API continues the UI's traces (`distributed_tracing`), traces HTTP requests and, with `LOGFIRE_CAPTURE_CONTENT=true`, LLM prompts and answers; retrieval logs selected sources and scores. Added `docs/DEMO.md` and `scripts/run_demo.ps1`.
- Guardrails fall back to an exact numpy similarity index when `annoy` is not installed (it needs a C++ compiler on Windows).
- The planner now also classifies off-topic requests (`OFF_TOPIC`) and declines them without retrieval or a second LLM call. This backs up the guardrails, whose looser follow-up threshold let requests such as a coffee recipe through mid-conversation.
- The UIs reveal answers in at most 60 updates instead of re-rendering once per character, which took tens of seconds for long answers.
- UI: honest Logfire status and a 120-second backend timeout.
- Added bounded typed API models, generated conversation IDs, request IDs, and liveness/configuration readiness endpoints.
- Made model/provider configuration explicit and stopped silently masking Qdrant failures.
- Enforced chunk size limits and added mocked tests, CI checks, security guidance, and operational documentation.
