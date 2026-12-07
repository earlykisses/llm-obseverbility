"""Prometheus metrics (system health). LLM quality, cost and per-user data live in Langfuse, not here.

Labels are low-cardinality on purpose: the route TEMPLATE (never the raw path), method, status class.
Never put user_id / session_id / question text in a Prometheus label.
"""

from prometheus_client import CONTENT_TYPE_LATEST, REGISTRY, Counter, Gauge, Histogram, generate_latest
from prometheus_client.exposition import choose_encoder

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
# 👍/👎 from POST /v1/feedback. The detail (which answer, the comment) is a Langfuse score; this only shows the trend.
# Thumbs-down answers become regression test cases after review (evals/feedback.py, roadmap item 9).
RAG_FEEDBACK = Counter("rag_feedback_total", "User feedback on answers", ["value"])  # up|down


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
    for value in ("up", "down"):
        RAG_FEEDBACK.labels(value)
    # The SLO burn rates use rate() over /v1/chat: without a 0 sample, the first requests after a restart are lost
    # (seen 2026-12-04: three requests, burn rate NaN). 200 = served (answers, "I don't know", blocked); 503 = outage.
    HTTP_LATENCY.labels("POST", "/v1/chat")
    for code in ("200", "503"):
        HTTP_REQUESTS.labels("POST", "/v1/chat", code)
    if s.router_enabled:
        for tier in ("simple", "complex"):
            for model in models:
                RAG_ROUTES.labels(tier, f"{s.generator_provider}/{model}")
    from app.rag.canary import QUESTION_IDS

    init_core(models, s.judge_model, QUESTION_IDS)


def render(accept: str | None = None) -> tuple[bytes, str]:
    """Text format by default; OpenMetrics when the scraper asks for it (Prometheus does). Only OpenMetrics carries
    exemplars: the Langfuse trace id on http_request_duration_seconds that Grafana turns into a trace link."""
    if accept and "application/openmetrics-text" in accept:
        encoder, content_type = choose_encoder(accept)
        return encoder(REGISTRY), content_type
    return generate_latest(), CONTENT_TYPE_LATEST
