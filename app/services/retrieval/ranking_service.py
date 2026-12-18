import time
import logfire

# Lazy initialization - Ranker is loaded on first use to ensure logfire.configure() has run
_ranker = None


def _get_ranker():
    """
    Initializes the FlashRank engine lazily.
    FlashRank uses a local ONNX model (ms-marco-MiniLM-L-6-v2) for ultra-fast reranking.
    """
    global _ranker
    if _ranker is None:
        logfire.info("🧠 Initializing FlashRank Model (TinyBERT) locally...")
        try:
            # We use a specific cache directory to avoid permission issues in production
            from flashrank import Ranker

            _ranker = Ranker(cache_dir="/tmp/flashrank")
        except Exception:
            from flashrank import Ranker

            _ranker = Ranker()
    return _ranker


def rerank_indices(query: str, documents: list[str], top_n: int = 5) -> list[int]:
    """
    Re-score documents against the query and return the indices of the ``top_n`` best,
    most relevant first, so callers can keep per-document metadata such as the source file.

    Why FlashRank?
    Standard vector search (Cosine Similarity) is fast but mathematically "fuzzy."
    FlashRank uses a Cross-Encoder approach which is much more precise but usually slow.
    FlashRank solves this by using highly optimized, quantized ONNX models locally.
    """
    if not documents:
        return []

    start_time = time.time()
    logfire.info(f"📡 [Reranker] Sending {len(documents)} docs to FlashRank Cross-Encoder...")

    try:
        ranker = _get_ranker()

        # FlashRank expects a list of dictionaries with 'id' and 'text'
        passages = [{"id": i, "text": doc} for i, doc in enumerate(documents)]

        from flashrank import RerankRequest

        results = ranker.rerank(RerankRequest(query=query, passages=passages))

        # Results are returned sorted by highest semantic score first
        indices = [int(res["id"]) for res in results[:top_n]]

        duration = time.time() - start_time
        top_score = results[0]["score"] if results else "N/A"
        logfire.info(f"✅ [Reranker] Done in {duration:.2f}s. Top semantic score: {top_score}")
        return indices

    except Exception as e:
        logfire.error(f"❌ [Reranker] Semantic Reranking Failed: {e}")
        # Fallback to the original Qdrant order to ensure the user still gets an answer
        return list(range(min(top_n, len(documents))))


def rerank_documents(query: str, documents: list[str], top_n: int = 5) -> list[str]:
    """Return the ``top_n`` documents most relevant to the query, best first."""
    return [documents[i] for i in rerank_indices(query, documents, top_n)]
