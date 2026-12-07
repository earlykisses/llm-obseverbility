"""Startup warm-up and readiness checks.

Readiness never calls the LLM: a probe every few seconds would burn the Groq token quota. It checks that the
key is configured; real LLM failures show up as 503s from /v1/chat and in the rag_answers_total metric.
"""

import logging
import time

from app.core import injection
from app.core.config import get_settings
from app.rag import cache, embeddings
from app.rag.prompts import get_rag_prompt
from app.rag.vectorstore import guarded, qdrant

log = logging.getLogger(__name__)


def warmup() -> dict:
    """Load the embedding model onto the GPU and open Qdrant before the first request (avoids a ~20 s first call)."""
    timings = {}
    t = time.perf_counter()
    embeddings.embed_query("warm-up")
    timings["embedding_model_s"] = round(time.perf_counter() - t, 2)
    if model := get_settings().reranker_model:
        t = time.perf_counter()
        embeddings.rerank_scores(model, "warm-up", ["warm-up"])
        timings["reranker_s"] = round(time.perf_counter() - t, 2)
    if get_settings().injection_classifier:
        t = time.perf_counter()
        injection.warmup()
        timings["injection_classifier_s"] = round(time.perf_counter() - t, 2)
    t = time.perf_counter()
    qdrant().collection_exists(get_settings().collection)
    cache.corpus_version()  # known before Qdrant can fail: cached answers then survive a Qdrant outage
    timings["qdrant_s"] = round(time.perf_counter() - t, 2)
    t = time.perf_counter()
    get_rag_prompt()  # primes the Langfuse prompt cache
    timings["prompt_s"] = round(time.perf_counter() - t, 2)
    return timings


def _check(fn) -> dict:
    t = time.perf_counter()
    try:
        result = fn()
        return {"ok": True, **(result or {}), "ms": round((time.perf_counter() - t) * 1000, 1)}
    except Exception as exc:  # readiness must report, not raise
        return {
            "ok": False,
            "error": f"{type(exc).__name__}: {exc}"[:300],
            "ms": round((time.perf_counter() - t) * 1000, 1),
        }


def _qdrant() -> dict:
    s = get_settings()
    client = qdrant()
    # Behind the breaker: while Qdrant is known down this answers instantly, the background probe sees recovery.
    if not guarded("ready", lambda: client.collection_exists(s.collection)):
        raise RuntimeError(f"collection/alias {s.collection!r} not found")
    aliases = guarded("ready", client.get_aliases).aliases
    target = {a.alias_name: a.collection_name for a in aliases}.get(s.collection, s.collection)
    points = guarded("ready", lambda: client.count(s.collection, exact=False)).count
    if not points:
        raise RuntimeError("collection is empty")
    return {"collection": target, "points": points}


def _embeddings() -> dict:
    if embeddings.dense_model.cache_info().currsize == 0:
        raise RuntimeError("embedding model not loaded yet (warm-up pending)")
    info = {"model": get_settings().embedding_model, "device": embeddings.device()}
    if reranker := get_settings().reranker_model:
        if embeddings.reranker.cache_info().currsize == 0:
            raise RuntimeError(f"reranker {reranker} not loaded yet (warm-up pending)")
        info["reranker"] = reranker
    return info


def _llm() -> dict:
    s = get_settings()
    if s.generator_provider == "groq" and not s.groq_api_key:
        raise RuntimeError("GROQ_API_KEY not set")
    return {"generator": s.generator_model, "fallback": s.fallback_model if s.fallback_provider else None}


def _redis() -> dict:
    from app.core import redis_client

    if (state := redis_client.status())["down"]:  # the background probe owns recovery; no 4 s DNS stall here
        raise RuntimeError(f"down for {state['down_for_s']} s: {state['error']}")
    t = time.perf_counter()
    try:
        redis_client.get_redis().ping()
    except redis_client.RedisUnavailable:
        raise
    except Exception as exc:
        redis_client.mark_down("ready", exc)
        raise
    return {"ping_ms": round((time.perf_counter() - t) * 1000, 1)}


def _langfuse() -> dict:
    if not get_settings().tracing_enabled:
        raise RuntimeError("Langfuse keys not set: tracing disabled")
    return {}


CRITICAL = {"qdrant": _qdrant, "embeddings": _embeddings, "llm": _llm}
OPTIONAL = {"langfuse": _langfuse, "redis": _redis}  # the API still answers without tracing / cache / history


def readiness() -> dict:
    checks = {name: _check(fn) for name, fn in {**CRITICAL, **OPTIONAL}.items()}
    critical = set(CRITICAL)
    s = get_settings()
    if s.rate_limit_enabled and not s.rate_limit_fails_open:
        critical.add("redis")  # fail-closed rate limiting: no Redis -> every /v1 call would be 503 anyway
    for name, check in checks.items():
        if not check["ok"]:
            log.warning("readiness check %s failed: %s", name, check.get("error"))  # the detail always reaches the logs
    if s.app_env == "production":
        # /ready is unauthenticated: in production it says only what is up, never error text, hostnames, collection
        # names or model ids (security review 2026-12-04). Operators read the detail in the logs (Loki).
        checks = {name: {"ok": check["ok"]} for name, check in checks.items()}
    return {"ready": all(checks[n]["ok"] for n in critical), "checks": checks}
