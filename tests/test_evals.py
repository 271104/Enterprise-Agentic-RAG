import pytest


def test_guardrails_eval_module_imports():
    # evals/__init__.py imports every evals module, including RAGAS-based metrics.
    pytest.importorskip("ragas")
    from evals import guardrails_eval

    assert guardrails_eval.API_URL.endswith("/query")
