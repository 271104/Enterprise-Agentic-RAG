from app.agents.nodes import planner, responder, retriever


class FakeLLM:
    def __init__(self, content):
        self.content = content

    def invoke(self, _prompt):
        return type("Result", (), {"content": self.content})()


def test_planner_classifies_conversation(monkeypatch):
    monkeypatch.setattr(planner, "_llm", FakeLLM("CONVERSATIONAL"))
    result = planner.planner_node({"messages": [{"role": "user", "content": "hi"}]})
    assert result["current_query"] == "CONVERSATIONAL"


def test_planner_uses_search_query(monkeypatch):
    monkeypatch.setattr(planner, "_llm", FakeLLM("kubernetes autoscaling"))
    result = planner.planner_node({"messages": [{"role": "user", "content": "autoscale"}]})
    assert result["current_query"] == "kubernetes autoscaling"


def test_retriever_searches_and_reranks(monkeypatch):
    monkeypatch.setattr(
        retriever,
        "search_enterprise_knowledge",
        lambda _query, limit: [{"content": "chunk", "source": "doc", "score": 0.9}],
    )
    monkeypatch.setattr(
        retriever, "rerank_indices", lambda _q, docs, top_n: list(range(len(docs)))[:top_n]
    )
    result = retriever.retrieve_node(
        {"current_query": "q", "plan": [], "documents": [], "messages": []}
    )
    assert result["documents"] == ["SOURCE: doc\nCONTENT: chunk"]
    assert result["source_names"] == ["doc"]


def test_responder_returns_answer(monkeypatch):
    class FakeCompletions:
        def create(self, **_kwargs):
            message = type("Message", (), {"content": "answer"})()
            choice = type("Choice", (), {"message": message})()
            return type("Response", (), {"choices": [choice]})()

    fake_client = type(
        "Client", (), {"chat": type("Chat", (), {"completions": FakeCompletions()})()}
    )()
    monkeypatch.setattr(responder, "portkey_client", fake_client)
    monkeypatch.setattr(responder, "extract_cache_status", lambda _: "MISS")
    result = responder.generate_node(
        {
            "current_query": "CONVERSATIONAL",
            "messages": [{"role": "user", "content": "hi"}],
            "documents": [],
            "plan": [],
        }
    )
    assert result["final_answer"] == "answer"


def test_planner_normalizes_llm_output():
    normalize = planner.normalize_decision
    question = "How do I install the metrics server?"
    assert normalize(' "Conversational." ', question) == planner.CONVERSATIONAL
    assert normalize('Search query: "HPA vs VPA"', question) == "HPA vs VPA"
    assert (
        normalize("install metrics serverinstall metrics server", question)
        == "install metrics server"
    )
    assert normalize("kubectl job status\x00", question) == "kubectl job status"
    assert normalize("I’m sorry, but I can’t help with that.", question) == question
    assert normalize("", question) == question
    assert normalize("x" * 700, question) == question


def test_planner_does_not_search_for_a_refusal(monkeypatch):
    monkeypatch.setattr(planner, "_llm", FakeLLM("I'm sorry, but I can't help with that."))
    result = planner.planner_node({"messages": [{"role": "user", "content": "scale pods"}]})
    assert result["current_query"] == "scale pods"


def test_retriever_keeps_source_names_through_reranking(monkeypatch):
    monkeypatch.setattr(
        retriever,
        "search_enterprise_knowledge",
        lambda _query, limit: [
            {"content": "first", "source": "a.html", "score": 0.9},
            {"content": "second", "source": "b.docx", "score": 0.8},
            {"content": "third", "source": "a.html", "score": 0.7},
        ],
    )
    monkeypatch.setattr(retriever, "rerank_indices", lambda _q, _docs, top_n: [2, 1, 0])
    result = retriever.retrieve_node({"current_query": "q", "plan": [], "messages": []})
    assert result["documents"][0] == "SOURCE: a.html\nCONTENT: third"
    assert result["source_names"] == ["a.html", "b.docx"]
