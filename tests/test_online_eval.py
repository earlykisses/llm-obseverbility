"""Online evaluation (roadmap item 7): which answers get judged, the daily cap, failure handling, and that the API
judges after responding. The judge LLM is faked: no network, no Groq tokens."""

import contextvars

import pytest
from fastapi import BackgroundTasks
from fastapi.testclient import TestClient
from prometheus_client import REGISTRY

from app.api import routes
from app.api.main import create_app
from app.core.config import get_settings
from app.rag import online_eval
from app.rag.llm import LLMResponse, LLMUnavailableError
from app.rag.pipeline import RagResult
from app.rag.vectorstore import Hit

TRACE = "0123456789abcdef0123456789abcdef"
HIT = Hit(text="Capex was $1,577 million.", doc_name="3M_2018_10K", page=59, score=0.81, company="3M")
GOOD = '{"groundedness": 1, "relevance": 0.5, "reason": "Figure is on the page; FY2017 part not answered."}'


def _answer(**overrides) -> RagResult:
    base = {"answer": "$1,577 million [1].", "sources": [HIT], "trace_id": TRACE, "model": "groq/test"}
    return RagResult(**{**base, **overrides})


def _count(outcome: str) -> float:
    return REGISTRY.get_sample_value("rag_online_evals_total", {"outcome": outcome}) or 0.0


def _score_count(metric: str) -> float:
    return REGISTRY.get_sample_value("rag_online_eval_score_count", {"metric": metric}) or 0.0


@pytest.fixture
def settings(monkeypatch):
    s = get_settings()
    monkeypatch.setattr(s, "online_eval_enabled", True)
    monkeypatch.setattr(s, "online_eval_sample_rate", 1.0)
    monkeypatch.setattr(s, "online_eval_daily_cap", 30)
    return s


@pytest.fixture
def judge(monkeypatch):
    """Fake judge LLM: records prompts, replies with `judge.reply` (or raises `judge.error`)."""

    class Judge:
        reply, error, prompts = GOOD, None, []

    def fake_complete(messages, *, name, role="generator", **_):
        assert role == "judge" and name == "online-judge"
        Judge.prompts.append(messages[0]["content"])
        if Judge.error:
            raise Judge.error
        return LLMResponse(text=Judge.reply, provider="groq", model="judge", used_fallback=False)

    Judge.prompts = []
    monkeypatch.setattr(online_eval, "complete", fake_complete)
    return Judge


# --------------------------------------------------------------------------- which answers are judged


@pytest.mark.parametrize(
    "overrides",
    [
        {"cache_hit": True},  # judged when it was generated; nothing new
        {"status": "no_context"},
        {"status": "blocked"},
        {"status": "llm_error"},
        {"answer": "I don't know based on the provided documents."},
        {"trace_id": None},
        {"sources": []},
    ],
)
def test_only_fresh_answered_responses_are_eligible(overrides):
    assert online_eval.eligible(_answer())
    assert not online_eval.eligible(_answer(**overrides))


def test_schedule_respects_switch_and_sample_rate(settings, monkeypatch):
    tasks = BackgroundTasks()
    assert online_eval.schedule(tasks, "q", _answer(), rand=lambda: 0.5)  # rate 1.0: always sampled
    assert len(tasks.tasks) == 1

    monkeypatch.setattr(settings, "online_eval_sample_rate", 0.2)
    before = _count("skipped_sample")
    assert not online_eval.schedule(tasks, "q", _answer(), rand=lambda: 0.5)
    assert online_eval.schedule(tasks, "q", _answer(), rand=lambda: 0.1)
    assert _count("skipped_sample") == before + 1

    monkeypatch.setattr(settings, "online_eval_enabled", False)
    assert not online_eval.schedule(tasks, "q", _answer(), rand=lambda: 0.0)
    assert len(tasks.tasks) == 2


# --------------------------------------------------------------------------- judge reply parsing


def test_parse_verdict_extracts_json_and_clamps():
    v = online_eval.parse_verdict('Sure.\n{"groundedness": 1.4, "relevance": -1, "reason": "ok"} done')
    assert v == {"groundedness": 1.0, "relevance": 0.0, "reason": "ok"}


@pytest.mark.parametrize(
    "text",
    ["no json here", '{"groundedness": 1}', '{"groundedness": true, "relevance": 1}', '{"groundedness": "1"}'],
)
def test_parse_verdict_rejects_unusable_replies(text):
    with pytest.raises(ValueError):
        online_eval.parse_verdict(text)


# --------------------------------------------------------------------------- the background task


def test_run_judges_against_the_retrieved_passages(settings, judge):
    before_judged, before_scores = _count("judged"), _score_count("groundedness")
    verdict = online_eval.run("What was 3M's FY2018 capex?", "$1,577 million [1].", [HIT], TRACE, "groq/test")
    assert verdict["groundedness"] == 1.0 and verdict["relevance"] == 0.5
    assert _count("judged") == before_judged + 1
    assert _score_count("groundedness") == before_scores + 1
    prompt = judge.prompts[0]
    assert "Capex was $1,577 million." in prompt and "3M_2018_10K" in prompt  # the passages the answer came from
    assert "REFERENCE" not in prompt  # live traffic has no gold answer


def test_judge_runs_outside_the_request_context(settings, judge, monkeypatch):
    """The judge must start its own trace, not nest in the answer's (found live: judge tokens inflated the user's
    trace cost). Any context variable of the request, the tracing span included, must be invisible to it."""
    request_var = contextvars.ContextVar("request_var", default=None)
    request_var.set("request span")
    seen = []
    real_judge = online_eval._judge
    monkeypatch.setattr(online_eval, "_judge", lambda *a: seen.append(request_var.get()) or real_judge(*a))
    assert online_eval.run("q", "a", [HIT], TRACE, "m") is not None
    assert seen == [None]


def test_daily_cap_is_enforced_in_redis(settings, judge, fake_redis, monkeypatch):
    monkeypatch.setattr(settings, "online_eval_daily_cap", 2)
    before = _count("skipped_budget")
    results = [online_eval.run("q", "a", [HIT], TRACE, "m") for _ in range(3)]
    assert [r is not None for r in results] == [True, True, False]
    assert len(judge.prompts) == 2  # the third answer never reached the judge
    assert _count("skipped_budget") == before + 1
    (key,) = fake_redis.keys("online_eval:*")
    assert 0 < fake_redis.ttl(key) <= 2 * 24 * 3600  # the counter cleans itself up


def test_cap_zero_or_redis_down_judges_nothing(settings, judge, monkeypatch):
    monkeypatch.setattr(settings, "online_eval_daily_cap", 0)
    assert online_eval.run("q", "a", [HIT], TRACE, "m") is None

    monkeypatch.setattr(settings, "online_eval_daily_cap", 30)

    def down():
        raise online_eval.RedisUnavailable("redis down")

    monkeypatch.setattr(online_eval, "get_redis", down)
    assert online_eval.run("q", "a", [HIT], TRACE, "m") is None
    assert judge.prompts == []  # fails closed: the judge quota is shared with the offline evals


@pytest.mark.parametrize("error", [LLMUnavailableError("quota"), None])
def test_judge_failures_are_counted_not_raised(settings, judge, error):
    judge.error, judge.reply = error, "not json"
    before = _count("error")
    assert online_eval.run("q", "a", [HIT], TRACE, "m") is None
    assert _count("error") == before + 1


def test_a_second_judgment_while_one_runs_is_skipped(settings, judge):
    before = _count("skipped_busy")
    assert online_eval._busy.acquire(blocking=False)
    try:
        assert online_eval.run("q", "a", [HIT], TRACE, "m") is None
    finally:
        online_eval._busy.release()
    assert _count("skipped_busy") == before + 1 and judge.prompts == []


# --------------------------------------------------------------------------- through the API


@pytest.fixture
def client(monkeypatch, settings, judge):
    state = {"result": _answer()}
    monkeypatch.setattr(routes.pipeline, "answer", lambda question, history=None, **kw: state["result"])
    monkeypatch.setattr(routes, "trace_url", lambda tid: None)
    with TestClient(create_app(), raise_server_exceptions=False) as c:
        c.state = state
        yield c


def test_api_judges_after_answering(client, judge):
    r = client.post("/v1/chat", headers={"X-API-Key": "test-key"}, json={"question": "What was 3M's FY2018 capex?"})
    assert r.status_code == 200 and r.json()["answer"] == "$1,577 million [1]."
    assert len(judge.prompts) == 1  # TestClient runs background tasks before returning


def test_api_never_judges_cache_hits_and_survives_a_broken_judge(client, judge):
    client.state["result"] = _answer(cache_hit=True)
    assert client.post("/v1/chat", headers={"X-API-Key": "test-key"}, json={"question": "q"}).status_code == 200
    assert judge.prompts == []

    client.state["result"] = _answer()
    judge.error = RuntimeError("judge exploded")
    r = client.post("/v1/chat", headers={"X-API-Key": "test-key"}, json={"question": "q"})
    assert r.status_code == 200  # the user already has the answer; the failure is only counted
