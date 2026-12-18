import dataclasses

import pytest

from app.services.retrieval import embedding


def test_embedding_retries_rate_limits_then_succeeds(monkeypatch):
    sleeps = []
    monkeypatch.setattr(embedding.time, "sleep", sleeps.append)
    monkeypatch.setattr(embedding.logfire, "warning", lambda *_a, **_k: None)
    calls = iter([RuntimeError("429 RESOURCE_EXHAUSTED"), RuntimeError("quota"), [0.5]])

    def call():
        result = next(calls)
        if isinstance(result, Exception):
            raise result
        return result

    assert embedding._with_rate_limit_retry(call) == [0.5]
    assert sleeps == [2, 4]


def test_embedding_does_not_retry_other_errors(monkeypatch):
    monkeypatch.setattr(embedding.time, "sleep", lambda _s: pytest.fail("should not sleep"))

    def call():
        raise ValueError("bad request")

    with pytest.raises(ValueError):
        embedding._with_rate_limit_retry(call)


def test_query_embedding_uses_retry(monkeypatch):
    class FakeModel:
        attempts = 0

        def embed_query(self, _query):
            FakeModel.attempts += 1
            if FakeModel.attempts == 1:
                raise RuntimeError("429 rate limited")
            return [1.0]

    monkeypatch.setattr(embedding, "_init", lambda: FakeModel())
    monkeypatch.setattr(
        embedding, "settings", dataclasses.replace(embedding.settings, embedding_provider="gemini")
    )
    monkeypatch.setattr(embedding.time, "sleep", lambda _s: None)
    monkeypatch.setattr(embedding.logfire, "warning", lambda *_a, **_k: None)
    assert embedding.embed_query("q") == [1.0]
