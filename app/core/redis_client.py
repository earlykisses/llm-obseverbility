"""Shared Redis client with fast failure.

Every caller treats Redis as optional-but-useful: the cache and chat history degrade to "no cache / no history",
the rate limiter follows RATE_LIMIT_FAIL_MODE. Short socket timeouts plus a 5 s "known down" window mean an
outage costs one ~250 ms timeout, not 250 ms on every request.
"""

import logging
import threading
import time
from functools import lru_cache

import redis

from app.core.config import get_settings
from app.core.metrics import REDIS_ERRORS

log = logging.getLogger(__name__)
DOWN_FOR_S = 5.0
_state = {"down_until": 0.0}
_lock = threading.Lock()


class RedisUnavailable(RuntimeError):
    pass


@lru_cache
def _client() -> redis.Redis:
    s = get_settings()
    return redis.Redis.from_url(
        s.redis_url,
        password=s.redis_password or None,
        socket_timeout=s.redis_timeout_s,
        socket_connect_timeout=s.redis_timeout_s,
        decode_responses=True,
        health_check_interval=30,
    )


def get_redis() -> redis.Redis:
    """The client, or RedisUnavailable while Redis is known to be down."""
    if time.monotonic() < _state["down_until"]:
        raise RedisUnavailable("redis marked down")
    return _client()


def mark_down(op: str, exc: Exception) -> None:
    REDIS_ERRORS.labels(op).inc()
    with _lock:
        if time.monotonic() >= _state["down_until"]:
            log.warning("redis unavailable during %s: %s (skipping it for %.0f s)", op, exc, DOWN_FOR_S)
        _state["down_until"] = time.monotonic() + DOWN_FOR_S


def reset() -> None:
    """For tests: forget a previous outage."""
    _state["down_until"] = 0.0
    if clear := getattr(_client, "cache_clear", None):  # may be monkeypatched in tests
        clear()
