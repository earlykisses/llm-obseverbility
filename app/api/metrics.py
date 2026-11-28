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
RAG_ANSWERS = Counter("rag_answers_total", "RAG answers by outcome", ["status"])  # ok|no_context|blocked|llm_error
RAG_ROUTES = Counter("rag_route_total", "Router decisions (only when ROUTER_ENABLED)", ["tier", "model"])


def render() -> tuple[bytes, str]:
    return generate_latest(), CONTENT_TYPE_LATEST
