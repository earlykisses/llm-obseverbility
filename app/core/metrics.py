"""Prometheus metrics recorded outside the HTTP layer (LLM, retrieval, cache, rate limits, Redis, Qdrant).

Same default registry as app/api/metrics.py, so /metrics exposes everything. Labels stay low-cardinality:
model ids, stages and outcomes only. Never ids, keys, user names or question text (that detail lives in Langfuse).
"""

from prometheus_client import Counter, Gauge, Histogram

# --- LLM calls (app/rag/llm.py) ----------------------------------------------------------------
LLM_REQUESTS = Counter("llm_requests_total", "LLM calls", ["role", "model", "outcome"])  # outcome: ok|error
LLM_LATENCY = Histogram(
    "llm_request_duration_seconds",
    "LLM call latency (including SDK retries)",
    ["role", "model"],
    buckets=(0.25, 0.5, 1, 2, 3, 5, 8, 13, 20, 30, 60),
)
LLM_TOKENS = Counter("llm_tokens_total", "LLM tokens", ["model", "kind"])  # kind: input|cached|output|reasoning
LLM_COST = Counter("llm_cost_usd_total", "LLM cost in USD at Groq list prices", ["model"])
LLM_FALLBACKS = Counter("llm_fallbacks_total", "Answers served by a fallback model", ["from_model", "to_model"])
LLM_INFLIGHT = Gauge("llm_inflight_requests", "Answer generations in flight (bounded by LLM_MAX_CONCURRENCY)")

# --- retrieval (app/rag/pipeline.py) -----------------------------------------------------------
RETRIEVAL_STAGE = Histogram(
    "rag_retrieval_stage_seconds",
    "Retrieval latency per stage",
    ["stage"],  # embed|search|rerank
    buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2, 5),
)
GATE_SCORE = Histogram(
    "rag_retrieval_gate_score",
    "Unfiltered dense top-1 cosine (relevance gate input; drift here = questions moving off-corpus)",
    buckets=(0.3, 0.4, 0.5, 0.55, 0.57, 0.6, 0.65, 0.7, 0.75, 0.8, 0.9, 1.0),
)

# --- cache / rate limits / Redis -------------------------------------------------------------------
CACHE_REQUESTS = Counter("rag_cache_requests_total", "Response cache lookups", ["result"])  # hit|miss|bypass|error
RATE_LIMITED = Counter("rate_limited_total", "Requests rejected by the rate limiter", ["scope"])  # key|ip
RATE_LIMIT_BYPASSED = Counter("rate_limit_bypassed_total", "Requests let through because Redis was down")
# Not "redis_errors_total": redis_exporter already publishes that name (Redis server error stats).
REDIS_ERRORS = Counter("rag_redis_errors_total", "Failed Redis operations in the API", ["op"])
QDRANT_ERRORS = Counter("rag_qdrant_errors_total", "Failed Qdrant calls in the API", ["op"])
GUARD_SECONDS = Histogram(
    "rag_guard_classifier_seconds",
    "Prompt-injection classifier latency",
    ["backend"],  # local|groq
    buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2, 5),
)
GUARD_ERRORS = Counter("rag_guard_errors_total", "Injection classifier failures (question served without it)")
BREAKER_OPEN = Gauge("rag_dependency_breaker_open", "1 while the API skips a dependency it saw fail", ["dependency"])


def init_series(models: list[str], judge_model: str) -> None:
    """Create every known label combination at 0 when the API starts.

    Prometheus computes rate()/increase() between two samples. A series that first appears already at 12 has no
    earlier 0 to compare with, so its first 12 events would never show on a dashboard or trigger an alert.
    """
    for result in ("hit", "miss", "bypass", "error"):
        CACHE_REQUESTS.labels(result)
    for scope in ("key", "ip"):
        RATE_LIMITED.labels(scope)
    for op in ("ratelimit", "cache_get", "cache_set", "history_load", "history_append", "ready"):
        REDIS_ERRORS.labels(op)
    for op in ("search", "ready", "corpus_version"):
        QDRANT_ERRORS.labels(op)
    for backend in ("local", "groq"):
        GUARD_SECONDS.labels(backend)
    for stage in ("embed", "search", "rerank"):
        RETRIEVAL_STAGE.labels(stage)
    for model in models:
        for outcome in ("ok", "error"):
            LLM_REQUESTS.labels("generator", model, outcome)
        LLM_LATENCY.labels("generator", model)
        LLM_COST.labels(model)
        for kind in ("input", "cached", "output", "reasoning"):
            LLM_TOKENS.labels(model, kind)
        for other in models:
            if other != model:
                LLM_FALLBACKS.labels(model, other)
    for outcome in ("ok", "error"):
        LLM_REQUESTS.labels("judge", judge_model, outcome)
