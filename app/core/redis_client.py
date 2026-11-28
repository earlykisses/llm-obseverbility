"""Shared Redis client with fast failure (circuit breaker + background health probe, app/core/breaker.py).

Every caller treats Redis as optional-but-useful: the cache and chat history degrade to "no cache / no history",
the rate limiter follows RATE_LIMIT_FAIL_MODE. The first failed call opens the breaker; from then on requests skip
Redis entirely and a background thread pings it every second until it answers again.
"""

from functools import lru_cache

import redis
from redis.backoff import NoBackoff
from redis.retry import Retry

from app.core.breaker import Breaker, DependencyUnavailable
from app.core.config import get_settings
from app.core.metrics import REDIS_ERRORS

RedisUnavailable = DependencyUnavailable  # callers catch this to take their degraded path


@lru_cache
def _client() -> redis.Redis:
    s = get_settings()
    return redis.Redis.from_url(
        s.redis_url,
        password=s.redis_password or None,
        socket_timeout=s.redis_timeout_s,
        socket_connect_timeout=s.redis_timeout_s,
        retry=Retry(NoBackoff(), 0),  # redis-py 8 retries 10x by default: a cold ping to a dead host took 47 s
        decode_responses=True,
        health_check_interval=30,
    )


breaker = Breaker("redis", probe=lambda: _client().ping())  # lambda: tests swap _client


def get_redis() -> redis.Redis:
    """The client, or RedisUnavailable (instantly) while the breaker is open."""
    breaker.check()
    return _client()


def mark_down(op: str, exc: Exception) -> None:
    """A Redis call failed: count it and open the breaker."""
    REDIS_ERRORS.labels(op).inc()
    breaker.trip(op, exc)


def status() -> dict:
    return breaker.status()


def reset() -> None:
    """For tests: forget a previous outage and stop its probe."""
    breaker.reset()
    if clear := getattr(_client, "cache_clear", None):  # may be monkeypatched in tests
        clear()
