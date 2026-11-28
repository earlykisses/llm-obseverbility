"""Response cache in Redis: exact-match on the normalized question, versioned so it can't serve stale answers.

Key = hash(normalized question | corpus version | prompt version | generation config fingerprint).
Re-indexing (the `docs` alias moves to a new collection), promoting a prompt version in Langfuse, or changing the
model / retrieval settings all produce new keys; old entries simply expire (TTL). Only the hash of the question is
stored, never its text. Used only for first turns: follow-ups depend on chat history and are never cached.
"""

import hashlib
import json
import re
import time

from app.core.config import get_settings
from app.core.metrics import CACHE_REQUESTS
from app.core.redis_client import RedisUnavailable, get_redis, mark_down

_corpus = {"value": None, "at": 0.0}
CORPUS_TTL_S = 60  # re-resolve the alias at most once a minute


def normalize(question: str) -> str:
    q = re.sub(r"\s+", " ", question.strip().lower())
    return q.rstrip(" ?.!")


def corpus_version() -> str:
    """Physical collection behind the serving alias (changes when the corpus is re-indexed)."""
    now = time.monotonic()
    if _corpus["value"] is None or now - _corpus["at"] > CORPUS_TTL_S:
        from app.core.breaker import DependencyUnavailable
        from app.rag.vectorstore import guarded, qdrant

        s = get_settings()
        try:
            aliases = {a.alias_name: a.collection_name for a in guarded("corpus_version", qdrant().get_aliases).aliases}
        except DependencyUnavailable:
            if _corpus["value"] is None:
                raise
            # Qdrant down: keep serving cached answers under the last known version (the alias can't have moved
            # while nobody can reach Qdrant to move it).
            return _corpus["value"]
        _corpus["value"], _corpus["at"] = aliases.get(s.collection, s.collection), now
    return _corpus["value"]


def config_fingerprint() -> str:
    s = get_settings()
    parts = [
        s.generator_model,
        f"router={s.router_enabled}:{s.router_simple_model}",
        f"retrieval={s.retrieval_hybrid}:{s.retrieval_company_filter}:{s.retrieval_year_filter}:{s.reranker_model}",
        f"k={s.top_k}:{s.retrieval_candidates}:{s.min_relevance}",
        f"gen={s.temperature}:{s.max_tokens}",
        s.embedding_model,
    ]
    return hashlib.sha256("|".join(parts).encode()).hexdigest()[:12]


def cache_key(question: str, prompt_version: str) -> str:
    material = "|".join([normalize(question), corpus_version(), prompt_version, config_fingerprint()])
    return "cache:answer:" + hashlib.sha256(material.encode()).hexdigest()


def get(key: str) -> dict | None:
    try:
        raw = get_redis().get(key)
    except RedisUnavailable:
        CACHE_REQUESTS.labels("error").inc()
        return None
    except Exception as exc:
        mark_down("cache_get", exc)
        CACHE_REQUESTS.labels("error").inc()
        return None
    CACHE_REQUESTS.labels("hit" if raw else "miss").inc()
    return json.loads(raw) if raw else None


def put(key: str, value: dict) -> None:
    try:
        get_redis().set(key, json.dumps(value), ex=get_settings().cache_ttl_s)
    except RedisUnavailable:
        pass
    except Exception as exc:
        mark_down("cache_set", exc)
