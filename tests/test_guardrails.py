import pytest

from app.guardrails import colang_rules, rails


def _fake_rails(content=None, error=None):
    class FakeRails:
        def generate(self, **_kwargs):
            if error:
                raise error
            return {"role": "assistant", "content": content}

    return FakeRails()


def test_guardrails_returns_canned_block(monkeypatch):
    monkeypatch.setattr(rails, "_rails", _fake_rails(rails.RAIL_RESPONSES[0]))
    fired, response = rails.guard("off topic")
    assert fired is True
    assert response == rails.RAIL_RESPONSES[0]


def test_guardrails_passes_in_scope_message(monkeypatch):
    monkeypatch.setattr(rails, "_rails", _fake_rails(rails.PASS_MARKER))
    assert rails.guard("technical question") == (False, None)


@pytest.mark.parametrize(
    "content",
    ["I'm sorry, an internal error has occurred.", "normal LLM response", "", None],
)
def test_guardrails_fails_closed_on_unexpected_output(monkeypatch, content):
    monkeypatch.setattr(rails, "_rails", _fake_rails(content))
    assert rails.guard("anything") == (True, rails.GUARD_UNAVAILABLE_RESPONSE)


def test_guardrails_fails_closed_on_exception(monkeypatch):
    monkeypatch.setattr(rails.logfire, "error", lambda *_a, **_k: None)
    monkeypatch.setattr(rails, "_rails", _fake_rails(error=RuntimeError("provider down")))
    assert rails.guard("anything") == (True, rails.GUARD_UNAVAILABLE_RESPONSE)


def test_follow_up_uses_follow_up_rails(monkeypatch):
    monkeypatch.setattr(rails, "_rails", _fake_rails(rails.RAIL_RESPONSES[0]))
    monkeypatch.setattr(rails, "_followup_rails", _fake_rails(rails.PASS_MARKER))
    assert rails.guard("put that in a table", follow_up=True) == (False, None)
    assert rails.guard("put that in a table")[0] is True


def test_canned_responses_and_pass_marker_are_defined_in_colang():
    for response in colang_rules.RAIL_RESPONSES:
        assert f'"{response}"' in colang_rules.COLANG_CONTENT
    assert f'"{colang_rules.PASS_MARKER}"' in colang_rules.COLANG_CONTENT
    assert f"define user {colang_rules.FALLBACK_INTENT}" in colang_rules.COLANG_CONTENT


def test_rails_yaml_uses_embedding_only_intents():
    yaml_content = colang_rules.build_yaml_content(0.3)
    assert "embeddings_only: true" in yaml_content
    assert "embeddings_only_similarity_threshold: 0.3" in yaml_content
    assert colang_rules.FALLBACK_INTENT in yaml_content
    with pytest.raises(ValueError):
        colang_rules.build_yaml_content(1.5)
