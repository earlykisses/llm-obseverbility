"""Prometheus metrics (system health). LLM quality, cost and per-user data live in Langfuse, not here.

Labels are low-cardinality on purpose: the route TEMPLATE (never the raw path), method, status class.
Never put user_id / session_id / question text in a Prometheus label.
"""

from prometheus_client import CONTENT_TYPE_LATEST, Counter, Gauge, Histogram, generate_latest

HTTP_REQUESTS = Counter("http_requests_total", "HTTP requests", ["method", "route", "status"])
HTTP_LATENCY = Histogram(
    "http_request_duration_seconds",
    "HTTP request latency",
    ["method", "route"],
    buckets=(0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2, 4, 8, 15, 30, 60),
)
HTTP_IN_PROGRESS = Gauge("http_requests_in_progress", "Requests being served")
# status: ok | no_context | blocked | llm_error | retrieval_error | overloaded
RAG_ANSWERS = Counter("rag_answers_total", "RAG answers by outcome", ["status"])
RAG_ROUTES = Counter("rag_route_total", "Router decisions (only when ROUTER_ENABLED)", ["tier", "model"])
RAG_ABSTENTIONS = Counter(
    "rag_abstentions_total", "Answers that are 'I don't know' (gate or model)", ["source"]
)  # gate = relevance gate (no LLM call), model = the LLM declined


def init_series() -> None:
    """Start every known series at 0 (see app.core.metrics.init_series for why)."""
    from app.core.config import get_settings
    from app.core.metrics import init_series as init_core

    s = get_settings()
    generator = f"{s.generator_model}"
    models = list(dict.fromkeys([generator, s.fallback_model, s.router_simple_model]))
    for status in ("ok", "no_context", "blocked", "llm_error", "retrieval_error", "overloaded"):
        RAG_ANSWERS.labels(status)
    for source in ("gate", "model"):
        RAG_ABSTENTIONS.labels(source)
    if s.router_enabled:
        for tier in ("simple", "complex"):
            for model in models:
                RAG_ROUTES.labels(tier, f"{s.generator_provider}/{model}")
    init_core(models, s.judge_model)


def render() -> tuple[bytes, str]:
    return generate_latest(), CONTENT_TYPE_LATEST
