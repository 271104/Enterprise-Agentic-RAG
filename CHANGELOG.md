# Changelog

## Unreleased

- Fixed the unsatisfiable `langsmith` pin in `requirements-prod.txt` and upgraded `pypdf`, `langchain`, `langgraph`, `langchain-nvidia-ai-endpoints` and `logfire` (plus `opentelemetry-api` and `soupsieve` pins) to versions without known advisories.
- Replaced the retired Groq models with configurable `GROQ_PRIMARY_MODEL`, `GROQ_FALLBACK_MODEL`, `GUARD_MODEL` and `JUDGE_MODEL` settings.
- Guardrails now classify intents by embedding similarity (no LLM call at the gate), allow a message only on an explicit in-scope result, and fail closed on errors; added a harmful-request rail and follow-up handling.
- Fixed the `evals` package failing to import (`os` not imported in `guardrails_eval.py`).
- Applied `ruff format` and resolved lint errors so the CI checks pass.
- Added bounded typed API models, generated conversation IDs, request IDs, and liveness/configuration readiness endpoints.
- Made model/provider configuration explicit and stopped silently masking Qdrant failures.
- Enforced chunk size limits and added mocked tests, CI checks, security guidance, and operational documentation.
