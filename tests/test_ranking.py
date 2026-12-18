from app.services.retrieval import ranking_service


def test_reranker_falls_back_to_original_order(monkeypatch):
    monkeypatch.setattr(
        ranking_service,
        "_get_ranker",
        lambda: (_ for _ in ()).throw(RuntimeError("model unavailable")),
    )
    assert ranking_service.rerank_documents("q", ["a", "b", "c"], top_n=2) == ["a", "b"]


def test_reranker_handles_empty_input():
    assert ranking_service.rerank_documents("q", [], top_n=2) == []


def test_rerank_indices_falls_back_to_original_order(monkeypatch):
    monkeypatch.setattr(
        ranking_service,
        "_get_ranker",
        lambda: (_ for _ in ()).throw(RuntimeError("model unavailable")),
    )
    assert ranking_service.rerank_indices("q", ["a", "b", "c"], top_n=5) == [0, 1, 2]


def test_rerank_indices_maps_ranker_ids(monkeypatch):
    class FakeRanker:
        def rerank(self, request):
            return [{"id": 2, "text": "c", "score": 0.9}, {"id": 0, "text": "a", "score": 0.5}]

    monkeypatch.setattr(ranking_service, "_get_ranker", lambda: FakeRanker())
    assert ranking_service.rerank_indices("q", ["a", "b", "c"], top_n=2) == [2, 0]
    assert ranking_service.rerank_documents("q", ["a", "b", "c"], top_n=2) == ["c", "a"]
