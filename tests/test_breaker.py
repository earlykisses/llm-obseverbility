"""Circuit breaker + Qdrant-down behaviour (Phase 10 failure drills)."""

import time

import pytest
from fastapi.testclient import TestClient
from qdrant_client.http.exceptions import ResponseHandlingException

from app.api import routes
from app.api.main import create_app
from app.core.breaker import Breaker, DependencyUnavailable
from app.rag import cache, retrieval, vectorstore
from app.rag import pipeline as rag
from app.rag.pipeline import RagResult

KEY = {"X-API-Key": "test-key"}


def wait_until(cond, timeout=2.0):
    deadline = time.monotonic() + timeout
    while not cond() and time.monotonic() < deadline:
        time.sleep(0.01)
    return cond()


def test_breaker_opens_on_failure_and_probe_closes_it():
    healthy = {"up": False}

    def probe():
        if not healthy["up"]:
            raise ConnectionError("still down")

    b = Breaker("test", probe=probe, every_s=0.01)
    b.check()  # closed: no exception
    b.trip("op", ConnectionError("refused"))
    with pytest.raises(DependencyUnavailable):
        b.check()
    assert b.status()["down"] and "refused" in b.status()["error"]
    assert wait_until(lambda: "still down" in b.status().get("error", ""))  # probe keeps trying
    healthy["up"] = True
    assert wait_until(lambda: not b.is_open)
    b.check()


def test_reset_stops_the_probe():
    calls = []
    b = Breaker("test2", probe=lambda: calls.append(1) or (_ for _ in ()).throw(ConnectionError()), every_s=0.01)
    b.trip("op", ConnectionError())
    assert wait_until(lambda: len(calls) >= 2)
    b.reset()
    time.sleep(0.05)
    n = len(calls)
    time.sleep(0.05)
    assert len(calls) <= n + 1 and not b.is_open


class DeadQdrant:
    def __init__(self):
        self.calls = 0

    def __getattr__(self, name):
        def fail(*a, **k):
            self.calls += 1
            raise ResponseHandlingException(OSError("[Errno -5] No address associated with hostname"))

        return fail


@pytest.fixture
def qdrant_down(monkeypatch):
    embeds = []
    client = DeadQdrant()
    monkeypatch.setattr(retrieval.embeddings, "embed_query", lambda q: embeds.append(q) or [0.0])
    monkeypatch.setattr(retrieval, "qdrant", lambda: client)
    monkeypatch.setattr(vectorstore, "qdrant", lambda: client)
    monkeypatch.setattr(vectorstore.breaker, "every_s", 60)  # keep it open for the test
    return client, embeds


def test_retrieval_fails_fast_once_qdrant_is_known_down(qdrant_down):
    client, embeds = qdrant_down
    with pytest.raises(DependencyUnavailable):
        retrieval.retrieve("What was 3M's FY2018 capex?")
    assert client.calls == 1 and vectorstore.breaker.is_open
    for _ in range(3):
        with pytest.raises(DependencyUnavailable):
            retrieval.retrieve("What was 3M's FY2018 capex?")
    assert client.calls == 1 and len(embeds) == 1  # no more Qdrant calls, no wasted GPU embeddings


def test_pipeline_reports_retrieval_error(qdrant_down, monkeypatch):
    class Prompt:
        version, is_fallback = 3, False

    monkeypatch.setattr(rag, "get_rag_prompt", lambda: Prompt())
    result = rag.answer("What was 3M's FY2018 capex?")
    assert result.status == "retrieval_error" and "temporarily unavailable" in result.answer


def test_api_maps_retrieval_error_to_503(monkeypatch):
    monkeypatch.setattr(
        routes.pipeline, "answer", lambda *a, **k: RagResult(answer="down", status="retrieval_error", trace_id=None)
    )
    with TestClient(create_app(), raise_server_exceptions=False) as client:
        r = client.post("/v1/chat", headers=KEY, json={"question": "q"})
    assert r.status_code == 503 and r.headers["Retry-After"] == "10" and r.json()["status"] == "retrieval_error"


def test_cache_version_survives_qdrant_outage(qdrant_down, monkeypatch):
    monkeypatch.setitem(cache._corpus, "value", "financebench_v1")
    monkeypatch.setitem(cache._corpus, "at", 0.0)  # expired: a refresh is due, but Qdrant is down
    assert cache.corpus_version() == "financebench_v1"  # cached answers keep their key
    monkeypatch.setitem(cache._corpus, "value", None)
    with pytest.raises(DependencyUnavailable):
        cache.corpus_version()  # never known: no key, the request just isn't cached
