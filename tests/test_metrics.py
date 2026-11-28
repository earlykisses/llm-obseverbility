"""The metrics Grafana relies on are actually recorded (LLM tokens/cost/fallbacks, retrieval, abstentions)."""

from types import SimpleNamespace

import pytest
from prometheus_client import REGISTRY

from app.core.pricing import cost_usd
from app.rag import llm


def value(name, **labels):
    return REGISTRY.get_sample_value(name, labels) or 0.0


def fake_response(text="answer", prompt=1000, cached=200, completion=150, reasoning=100):
    usage = SimpleNamespace(
        prompt_tokens=prompt,
        completion_tokens=completion,
        prompt_tokens_details=SimpleNamespace(cached_tokens=cached),
        completion_tokens_details=SimpleNamespace(reasoning_tokens=reasoning),
    )
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=text), finish_reason="stop")], usage=usage
    )


class FakeClient:
    def __init__(self, outcomes):
        self.outcomes = outcomes
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

    def create(self, model, **_):
        outcome = self.outcomes[model]
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


@pytest.fixture
def groq(monkeypatch):
    def install(outcomes):
        monkeypatch.setattr(llm, "_client", lambda provider: FakeClient(outcomes))

    return install


def test_tokens_and_cost_are_recorded(groq):
    model = "openai/gpt-oss-120b"
    before = {k: value("llm_tokens_total", model=model, kind=k) for k in ("input", "cached", "output", "reasoning")}
    cost_before = value("llm_cost_usd_total", model=model)
    groq({model: fake_response()})
    llm.complete([{"role": "user", "content": "q"}], name="t", primary=("groq", model))
    deltas = {k: value("llm_tokens_total", model=model, kind=k) - before[k] for k in before}
    assert deltas == {"input": 800, "cached": 200, "output": 50, "reasoning": 100}
    expected = cost_usd(model, 800, 200, 150)  # reasoning billed as output
    assert value("llm_cost_usd_total", model=model) - cost_before == pytest.approx(expected)
    assert expected == pytest.approx((800 * 0.15 + 200 * 0.075 + 150 * 0.60) / 1e6)


def test_fallback_and_errors_are_counted(groq, monkeypatch):
    from app.core.config import get_settings

    s = get_settings()
    monkeypatch.setattr(s, "fallback_provider", "groq")
    big, small = s.generator_model, s.fallback_model
    errors_before = value("llm_requests_total", role="generator", model=big, outcome="error")
    fallbacks_before = value("llm_fallbacks_total", from_model=big, to_model=small)
    groq({big: RuntimeError("429 tokens per day"), small: fake_response()})
    resp = llm.complete([{"role": "user", "content": "q"}], name="t")
    assert resp.used_fallback and resp.model == small
    assert value("llm_requests_total", role="generator", model=big, outcome="error") - errors_before == 1
    assert value("llm_fallbacks_total", from_model=big, to_model=small) - fallbacks_before == 1


def test_known_series_start_at_zero_when_the_api_starts():
    from app.api.main import create_app
    from app.core.config import get_settings

    create_app()
    s = get_settings()
    # a series that exists at 0 before the first event lets rate()/increase() see that first event
    assert REGISTRY.get_sample_value("rag_cache_requests_total", {"result": "hit"}) is not None
    assert REGISTRY.get_sample_value("rag_answers_total", {"status": "llm_error"}) is not None
    assert (
        REGISTRY.get_sample_value(
            "llm_fallbacks_total", {"from_model": s.generator_model, "to_model": s.fallback_model}
        )
        is not None
    )
    assert REGISTRY.get_sample_value("rag_redis_errors_total", {"op": "cache_get"}) is not None


def test_unknown_model_costs_zero():
    assert cost_usd("some/unknown-model", 1000, 0, 1000) == 0.0
