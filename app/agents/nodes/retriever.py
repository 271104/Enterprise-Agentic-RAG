import logfire
from app.agents.state import AgentState
from app.services.retrieval.qdrant_service import search_enterprise_knowledge
from app.services.retrieval.ranking_service import rerank_indices


def retrieve_node(state: AgentState):
    """
    Performs vector search and semantic reranking for technical queries.
    """
    query = state["current_query"]

    with logfire.span("🔍 Knowledge Retrieval"):
        logfire.info("Searching Qdrant")
        raw_results = search_enterprise_knowledge(query, limit=15)
        logfire.info(f"Retrieved {len(raw_results)} candidates from Vector DB")

        with logfire.span("⚖️ Semantic Reranking"):
            kept = [
                raw_results[i]
                for i in rerank_indices(query, [d["content"] for d in raw_results], top_n=5)
            ]
            logfire.info("Reranking complete.", kept=len(kept))

        # The source label lets the responder cite which document a passage came from.
        formatted_docs = [f"SOURCE: {doc['source']}\nCONTENT: {doc['content']}" for doc in kept]
        source_names = list(dict.fromkeys(doc["source"] for doc in kept))
        logfire.info(
            "Context selected",
            sources=source_names,
            vector_scores=[round(float(doc["score"]), 3) for doc in kept],
        )

    return {
        "documents": formatted_docs,
        "source_names": source_names,
        "status": "Found technical context.",
        "plan": state["plan"] + ["Context Retrieved"],
    }
