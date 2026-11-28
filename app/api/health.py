"""Startup warm-up and readiness checks.

Readiness never calls the LLM: a probe every few seconds would burn the Groq token quota. It checks that the
key is configured; real LLM failures show up as 503s from /v1/chat and in the rag_answers_total metric.
"""

import logging
import time

from app.core.config import get_settings
from app.rag import embeddings
from app.rag.prompts import get_rag_prompt
from app.rag.vectorstore import qdrant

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
    t = time.perf_counter()
    qdrant().collection_exists(get_settings().collection)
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
    if not client.collection_exists(s.collection):
        raise RuntimeError(f"collection/alias {s.collection!r} not found")
    target = {a.alias_name: a.collection_name for a in client.get_aliases().aliases}.get(s.collection, s.collection)
    points = client.count(s.collection, exact=False).count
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


def _langfuse() -> dict:
    if not get_settings().tracing_enabled:
        raise RuntimeError("Langfuse keys not set: tracing disabled")
    return {}


CRITICAL = {"qdrant": _qdrant, "embeddings": _embeddings, "llm": _llm}
OPTIONAL = {"langfuse": _langfuse}  # the API still answers without tracing


def readiness() -> dict:
    checks = {name: _check(fn) for name, fn in {**CRITICAL, **OPTIONAL}.items()}
    return {"ready": all(checks[n]["ok"] for n in CRITICAL), "checks": checks}
