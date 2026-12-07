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
RATE_LIMITED = Counter("rate_limited_total", "Requests rejected by the rate limiter", ["scope"])  # key|ip|login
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

# --- online evaluation (app/rag/online_eval.py) ------------------------------------------------------
# outcome: judged | error | skipped_sample | skipped_budget (daily cap reached, or Redis down) | skipped_busy
ONLINE_EVALS = Counter("rag_online_evals_total", "Live answers considered for online evaluation", ["outcome"])
ONLINE_EVAL_OUTCOMES = ("judged", "error", "skipped_sample", "skipped_budget", "skipped_busy")
# The judge scores 0, 0.5 or 1: _sum / _count over a window = mean score (Grafana panel, groundedness alert).
ONLINE_SCORE = Histogram(
    "rag_online_eval_score",
    "Online judge score of a live answer (0, 0.5 or 1)",
    ["metric"],  # groundedness|relevance
    buckets=(0.25, 0.75, 1.0),
)
ONLINE_METRICS = ("groundedness", "relevance")

# --- golden-question canary (app/rag/canary.py) ----------------------------------------------------------
# question: one of 4 fixed ids. outcome: pass | wrong_answer | wrong_source | refused (quality: count toward the alert)
# | fallback | outage (availability: other alerts cover them, so they leave the failure streak unchanged)
CANARY_CHECKS = Counter("rag_canary_checks_total", "Golden-question canary checks", ["question", "outcome"])
CANARY_OUTCOMES = ("pass", "wrong_answer", "wrong_source", "refused", "fallback", "outage")
CANARY_FAILURE_STREAK = Gauge(
    "rag_canary_consecutive_failures", "Canary runs in a row whose answer to this question was wrong", ["question"]
)
# Set when the canary loop starts too: a canary that fails on every run then still shows as "not running" in time.
CANARY_LAST_RUN = Gauge(
    "rag_canary_last_run_timestamp_seconds", "Unix time of the last completed canary run (or of the canary's start)"
)
CANARY_PROMPT_VERSION = Gauge("rag_canary_prompt_version", "Langfuse version of the answer prompt (0 = code fallback)")


def init_series(models: list[str], judge_model: str, canary_questions: tuple[str, ...] = ()) -> None:
    """Create every known label combination at 0 when the API starts.

    Prometheus computes rate()/increase() between two samples. A series that first appears already at 12 has no
    earlier 0 to compare with, so its first 12 events would never show on a dashboard or trigger an alert.
    """
    for result in ("hit", "miss", "bypass", "error"):
        CACHE_REQUESTS.labels(result)
    for scope in ("key", "ip", "login"):
        RATE_LIMITED.labels(scope)
    for op in (
        "ratelimit",
        "cache_get",
        "cache_set",
        "history_load",
        "history_append",
        "ready",
        "online_eval",
        "canary",
        "trace_owner",
    ):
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
    LLM_LATENCY.labels("judge", judge_model)
    for kind in ("input", "cached", "output", "reasoning"):
        LLM_TOKENS.labels(judge_model, kind)  # online judge calls count toward the judge's daily quota
    LLM_COST.labels(judge_model)
    for outcome in ONLINE_EVAL_OUTCOMES:
        ONLINE_EVALS.labels(outcome)
    for metric in ONLINE_METRICS:
        ONLINE_SCORE.labels(metric)
    for question in canary_questions:
        CANARY_FAILURE_STREAK.labels(question)
        for outcome in CANARY_OUTCOMES:
            CANARY_CHECKS.labels(question, outcome)
