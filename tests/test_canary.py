"""Golden-question canary (roadmap item 8): outcome rules, metrics, the Redis lock and the background loop.
The pipeline, Langfuse and the prompt are faked: no LLM, no network."""

import asyncio
import json
from pathlib import Path

import pytest
from prometheus_client import REGISTRY

from app.rag import canary
from app.rag.pipeline import RagResult
from app.rag.vectorstore import Hit

ROOT = Path(__file__).resolve().parents[1]
AMAZON = next(g for g in canary.GOLDEN if g.id == "amazon_growth")


def _result(answer="Revenue grew 30.8% [1].", doc="AMAZON_2017_10K", **kw) -> RagResult:
    hit = Hit(text="Total net sales 177,866 135,987", doc_name=doc, page=37, score=0.8)
    return RagResult(answer=answer, sources=[hit], trace_id="t", model="groq/openai/gpt-oss-120b", **kw)


@pytest.mark.parametrize(
    "result, outcome",
    [
        (_result(), "pass"),
        (_result("Revenue grew 30.79%, from $136.0 billion to $177.9 billion [1]."), "pass"),  # within 1%
        (_result("Revenue grew 31.4% [1]."), "wrong_answer"),
        (_result(doc="AMAZON_2019_10K"), "wrong_source"),  # right number, wrong filing: a broken index
        (_result("I don't know based on the provided documents."), "refused"),
        (_result(status="no_context"), "refused"),
        (_result(status="llm_error"), "outage"),
        (_result(used_fallback=True), "fallback"),
    ],
)
def test_classify(result, outcome):
    assert canary.classify(AMAZON, result) == outcome


def test_golden_questions_are_dev_items_never_test():
    split = json.loads((ROOT / "evals" / "datasets" / "financebench_split.json").read_text(encoding="utf-8"))
    ids = [g.source_id for g in canary.GOLDEN]
    assert set(ids) <= set(split["dev"]) and not set(ids) & set(split["test"])
    assert len(set(canary.QUESTION_IDS)) == len(canary.GOLDEN) == 4


class FakeLangfuse:
    def __init__(self):
        self.scores = []

    def create_score(self, **kw):
        self.scores.append(kw)

    def flush(self):
        pass


@pytest.fixture
def fakes(monkeypatch):
    answers: dict[str, RagResult] = {}
    calls = []

    def fake_answer(question, history=None, **kw):
        golden = next(g for g in canary.GOLDEN if g.question == question)
        calls.append(kw)
        return answers.get(golden.id) or _result(f"{golden.expected} [1]", doc=golden.doc)

    langfuse = FakeLangfuse()
    monkeypatch.setattr(canary.pipeline, "answer", fake_answer)
    monkeypatch.setattr(canary, "init_langfuse", lambda: langfuse)
    monkeypatch.setattr(canary, "get_rag_prompt", lambda: type("P", (), {"version": 3, "is_fallback": False})())
    monkeypatch.setattr(canary.get_settings(), "langfuse_public_key", "pk")
    monkeypatch.setattr(canary.get_settings(), "langfuse_secret_key", "sk")  # pragma: allowlist secret
    for g in canary.GOLDEN:
        canary.CANARY_FAILURE_STREAK.labels(g.id).set(0)
    return answers, calls, langfuse


def _metric(name, **labels):
    return REGISTRY.get_sample_value(name, labels)


def test_run_once_records_streaks_scores_and_the_prompt_version(fakes):
    answers, calls, langfuse = fakes
    answers["amazon_growth"] = _result("Revenue grew 25.0% [1].")
    before = _metric("rag_canary_checks_total", question="amazon_growth", outcome="wrong_answer") or 0

    rows = canary.run_once()
    assert [r["outcome"] for r in rows] == ["pass", "pass", "wrong_answer", "pass"]
    assert all(kw["use_cache"] is False and kw["user_id"] == "canary" for kw in calls)  # never a cached answer
    assert _metric("rag_canary_checks_total", question="amazon_growth", outcome="wrong_answer") == before + 1
    assert _metric("rag_canary_consecutive_failures", question="amazon_growth") == 1
    assert _metric("rag_canary_prompt_version") == 3 and _metric("rag_canary_last_run_timestamp_seconds") > 0
    assert {s["comment"] for s in langfuse.scores} == {"pass", "wrong_answer"}

    answers["amazon_growth"] = _result(status="llm_error")
    canary.run_once()  # an outage neither extends nor resets the streak
    assert _metric("rag_canary_consecutive_failures", question="amazon_growth") == 1
    answers["amazon_growth"] = _result(doc="AMAZON_2019_10K")
    canary.run_once()
    assert _metric("rag_canary_consecutive_failures", question="amazon_growth") == 2  # the alert fires at 2
    del answers["amazon_growth"]
    canary.run_once()
    assert _metric("rag_canary_consecutive_failures", question="amazon_growth") == 0


def test_the_lock_allows_one_run_per_interval(fake_redis, monkeypatch):
    assert canary.reserve_slot() is True
    assert canary.reserve_slot() is False  # a restart or a second replica within the interval: no second run
    ttl = fake_redis.ttl(canary.LOCK_KEY)
    assert canary.get_settings().canary_interval_s - canary.POLL_S - 5 <= ttl <= canary.get_settings().canary_interval_s

    def down():
        raise ConnectionError("redis down")

    from app.core import redis_client

    monkeypatch.setattr(redis_client, "_client", down)
    redis_client.reset()
    assert canary.reserve_slot() is False  # Redis down = no run (the "not running" alert covers it)


def test_loop_survives_a_failing_run_and_stops_on_cancel(monkeypatch):
    runs, sleeps = [], []

    async def fake_sleep(seconds):
        sleeps.append(seconds)
        if len(sleeps) == 3:  # startup delay, then two polls
            raise asyncio.CancelledError

    def failing_run():
        runs.append(1)
        raise RuntimeError("qdrant down")

    monkeypatch.setattr(canary.asyncio, "sleep", fake_sleep)
    monkeypatch.setattr(canary, "reserve_slot", lambda: True)
    monkeypatch.setattr(canary, "run_once", failing_run)
    with pytest.raises(asyncio.CancelledError):
        asyncio.run(canary.loop())
    assert len(runs) == 2 and sleeps == [canary.STARTUP_DELAY_S, canary.POLL_S, canary.POLL_S]


def test_canary_series_start_at_zero():
    from fastapi.testclient import TestClient

    from app.api.main import create_app

    with TestClient(create_app()) as client:
        text = client.get("/metrics").text
    for g in canary.GOLDEN:
        assert f'rag_canary_consecutive_failures{{question="{g.id}"}}' in text
        assert f'rag_canary_checks_total{{outcome="wrong_answer",question="{g.id}"}}' in text


def test_evaluators_and_canary_share_one_numeric_matcher():
    from app.rag import numeric
    from evals import evaluators

    assert evaluators.numbers_match is numeric.numbers_match and evaluators.parse_numbers is numeric.parse_numbers
