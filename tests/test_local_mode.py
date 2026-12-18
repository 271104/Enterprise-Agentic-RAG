import dataclasses

import pytest

from app import config, main
from app.gateway import client as gateway
from app.services.retrieval import qdrant_service


def _settings(**overrides):
    base = dict(
        groq_api_key="groq",
        gemini_api_key="gemini",
        embedding_provider="gemini",
        qdrant_url=None,
        qdrant_local_path=None,
        portkey_api_key=None,
        llm_gateway="portkey",
    )
    return dataclasses.replace(config.settings, **(base | overrides))


def test_local_mode_needs_neither_cluster_nor_portkey():
    _settings(qdrant_local_path=".qdrant_local", llm_gateway="groq").validate_runtime()


def test_default_mode_still_requires_cluster_and_portkey():
    with pytest.raises(
        RuntimeError, match="QDRANT_CLUSTER_ENDPOINT.*PORTKEY_API_KEY|PORTKEY_API_KEY.*QDRANT"
    ):
        _settings().validate_runtime()


def test_unknown_gateway_is_rejected():
    with pytest.raises(RuntimeError, match="LLM_GATEWAY"):
        _settings(qdrant_local_path="x", llm_gateway="other").validate_runtime()


def test_local_path_opens_an_on_disk_qdrant(monkeypatch, tmp_path):
    monkeypatch.setattr(
        qdrant_service, "settings", _settings(qdrant_local_path=str(tmp_path / "q"))
    )
    client = qdrant_service.create_qdrant_client(timeout=5)
    try:
        assert client.get_collections().collections == []
    finally:
        client.close()


def test_groq_direct_client_falls_back_to_second_model(monkeypatch):
    monkeypatch.setattr(gateway, "settings", _settings(primary_model="big", fallback_model="small"))
    monkeypatch.setattr(gateway.logfire, "warning", lambda *_a, **_k: None)
    used = []

    class FakeCompletions:
        def create(self, model, **_kwargs):
            used.append(model)
            if model == "big":
                raise RuntimeError("rate limited")
            return "ok"

    completions = gateway._GroqDirectCompletions()
    completions._client = type(
        "C", (), {"chat": type("Ch", (), {"completions": FakeCompletions()})()}
    )()
    assert completions.create(messages=[]) == "ok"
    assert used == ["big", "small"]


def test_request_content_is_kept_out_of_traces_unless_enabled(monkeypatch):
    attributes = {"values": {"request": {"q": "secret question"}}, "errors": []}
    monkeypatch.setattr(main, "settings", _settings(logfire_capture_content=False))
    assert main._request_attributes(None, attributes) is None
    assert main._request_attributes(None, {"values": {}, "errors": ["bad"]}) == {"errors": ["bad"]}
    monkeypatch.setattr(main, "settings", _settings(logfire_capture_content=True))
    assert main._request_attributes(None, attributes) is attributes


def test_exact_index_matches_nemo_score_convention():
    import asyncio

    pytest.importorskip("nemoguardrails")
    from nemoguardrails.embeddings.index import IndexItem

    from app.guardrails.exact_index import ExactEmbeddingsIndex

    vectors = {"a": [1.0, 0.0], "b": [0.0, 1.0], "c": [-1.0, 0.0], "q": [0.9, 0.1]}

    class FakeIndex(ExactEmbeddingsIndex):
        async def _get_embeddings(self, texts):
            return [vectors[t] for t in texts]

    index = FakeIndex("m", "e", search_threshold=0.5)
    asyncio.run(index.add_items([IndexItem(text=t, meta={}) for t in "abc"]))

    async def search(threshold=None):
        return [i.text for i in await index.search("q", max_results=3, threshold=threshold)]

    # Scores (1 - d/2): a ~0.97, b ~0.33, c ~0.03. Nearest first, filtered by threshold.
    assert asyncio.run(search()) == ["a"]
    assert asyncio.run(search(threshold=0.3)) == ["a", "b"]
    assert asyncio.run(search(threshold=0.99)) == []


def test_rails_yaml_names_search_provider_only_when_requested():
    from app.guardrails.colang_rules import build_yaml_content

    assert "embedding_search_provider" not in build_yaml_content(0.3)
    assert "name: exact" in build_yaml_content(0.3, search_provider="exact")
