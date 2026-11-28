"""Prometheus counters used outside the HTTP layer (cache, rate limits, Redis). Same default registry as
app/api/metrics.py, so /metrics exposes everything. Labels stay low-cardinality: no ids, no keys, no text."""

from prometheus_client import Counter

CACHE_REQUESTS = Counter("rag_cache_requests_total", "Response cache lookups", ["result"])  # hit|miss|bypass|error
RATE_LIMITED = Counter("rate_limited_total", "Requests rejected by the rate limiter", ["scope"])  # key|ip
RATE_LIMIT_BYPASSED = Counter("rate_limit_bypassed_total", "Requests let through because Redis was down")
REDIS_ERRORS = Counter("redis_errors_total", "Failed Redis operations", ["op"])
