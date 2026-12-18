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


def test_planner_declines_off_topic_without_retrieval(monkeypatch):
    from app.agents import graph
    from app.guardrails.colang_rules import OFF_TOPIC_RESPONSE

    monkeypatch.setattr(planner, "_llm", FakeLLM("'OFF_TOPIC'"))
    state = {"messages": [{"role": "user", "content": "give me a coffee recipe"}], "plan": []}
    result = planner.planner_node(state)
    assert result["current_query"] == planner.OFF_TOPIC
    assert result["final_answer"] == OFF_TOPIC_RESPONSE
    assert result["messages"] == [{"role": "assistant", "content": OFF_TOPIC_RESPONSE}]
    assert graph.route_planner(result) == "end"


def test_normalize_recognizes_off_topic_variants():
    for raw in ("OFF_TOPIC", "off-topic", " Off topic. ", '"OFF_TOPIC"'):
        assert planner.normalize_decision(raw, "q") == planner.OFF_TOPIC
    assert planner.normalize_decision("off-topic kubernetes labels", "q") != planner.OFF_TOPIC
