# Architecture

## Runtime components

```mermaid
flowchart LR
  UI[Streamlit] --> API[FastAPI]
  API --> GR[NeMo Guardrails]
  GR --> P[LangGraph planner]
  P -->|technical| E[Embedding provider]
  E --> Q[Qdrant]
  Q --> R[FlashRank]
  R --> S[Responder]
  P -->|conversational| S
  S --> PK[Portkey]
  PK --> G[Groq model routes]
  API -. optional .-> O[Logfire / LangSmith]
  ING[CLI ingestion] --> L[Local parsers and chunker]
  L --> E
```

## Query path

1. FastAPI validates the request, assigns a request ID, and creates a UUID conversation ID if `thread_id` was omitted.
2. NeMo Guardrails classifies the input by embedding similarity to the example utterances in `app/guardrails/colang_rules.py` (no LLM call at the gate). Greeting, capability, farewell, off-topic, jailbreak and harmful-request intents return a canned response without invoking the graph. Only an explicit in-scope classification proceeds; a guardrail error or unexpected output blocks the request (fail closed). Follow-ups in a conversation that already has history are checked with a stricter match threshold, because short context-dependent requests are otherwise misclassified.
3. LangGraph plans from the conversation checkpoint. Technical requests use the selected embedding provider, query Qdrant, rerank up to five passages, and call the responder. Conversational requests skip retrieval.
4. The responder calls Portkey, which is configured with a primary and fallback Groq route.
5. The API returns a typed JSON response. Exceptions produce a generic 502 response; the server log records the request ID and exception type.

## Ingestion path

`python -m app.ingestion.processor <directory>` scans files, parses supported formats, chunks text on paragraph boundaries with a character ceiling and a 200-character overlap, saves derived chunk JSON under `processed_data/`, embeds it, and upserts vectors to Qdrant. Point IDs are derived from the source type, file name and chunk index, so re-ingesting a file overwrites its points, and chunks left over from a longer earlier version are deleted. The configured embedding provider must match the collection dimension. `--wipe` deletes that collection before recreating it; `--parse-only` writes `processed_data/` without embedding or touching Qdrant.

## State and boundaries

- `MemorySaver` keeps conversation state in process memory, bounded by `app/agents/memory.py`: at most `CONVERSATION_MAX_THREADS` conversations (least recently used are dropped), conversations idle longer than `CONVERSATION_TTL_SECONDS` are dropped, each conversation is compacted to one checkpoint after every turn, and history is trimmed to the last `CONVERSATION_MAX_MESSAGES` messages. Requests on the same conversation are serialized. State is not shared across workers or replicas and is cleared on process restart.
- Qdrant and model gateways are external dependencies. The liveness endpoint checks process responsiveness; readiness checks required configuration only.
- The Streamlit frontend and evaluation UI are separate processes. The Docker image contains only the API runtime.
- No authentication, authorization, multi-tenancy, or distributed state is implemented.
- Optional tracing can export request and model data to configured observability services; enable it only after reviewing data handling.

## Key modules

| Module | Responsibility |
|---|---|
| `app/main.py` | FastAPI lifecycle, request validation, health and query routes |
| `app/agents/graph.py` | LangGraph nodes, routing, and in-memory checkpoint |
| `app/agents/nodes/` | Planner, retrieval, and response generation |
| `app/gateway/client.py` | Portkey client and model route configuration |
| `app/guardrails/` | NeMo rails, intent examples and canned responses |
| `app/ingestion/` | File parsing, chunking, and Qdrant ingestion |
| `app/services/retrieval/` | Embeddings, Qdrant queries, and reranking |
| `evals/` | Golden datasets, live API calls, and metric UI |
| `ui/` | Streamlit chat clients |
