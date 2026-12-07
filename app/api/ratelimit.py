"""Sliding-window rate limits in Redis: per API key on /v1/chat, per client IP on all /v1 routes and on UI logins.

One Lua script does trim + count + add atomically (correct with many API workers). Rejected requests are not
recorded, so a client that backs off recovers on time. 429 responses carry Retry-After. If Redis is down,
RATE_LIMIT_FAIL_MODE decides: open = serve (counted in rate_limit_bypassed_total), closed = 503.
"""

import time
import uuid
from dataclasses import dataclass

from fastapi import Depends, HTTPException, Request, Response, status
from fastapi.responses import JSONResponse
from starlette.concurrency import run_in_threadpool
from starlette.types import ASGIApp, Receive, Scope, Send

from app.api.errors import CODES
from app.api.security import require_api_key
from app.core.config import get_settings
from app.core.metrics import RATE_LIMIT_BYPASSED, RATE_LIMITED
from app.core.redis_client import RedisUnavailable, get_redis, mark_down

WINDOW_MS = 60_000
SLIDING_WINDOW = """
local key, now, window, limit, member = KEYS[1], tonumber(ARGV[1]), tonumber(ARGV[2]), tonumber(ARGV[3]), ARGV[4]
redis.call('ZREMRANGEBYSCORE', key, 0, now - window)
local count = redis.call('ZCARD', key)
if count < limit then
  redis.call('ZADD', key, now, member)
  redis.call('PEXPIRE', key, window)
  return {1, limit - count - 1, 0}
end
local oldest = redis.call('ZRANGE', key, 0, 0, 'WITHSCORES')
return {0, 0, math.max(0, tonumber(oldest[2]) + window - now)}
"""


@dataclass
class Decision:
    allowed: bool
    remaining: int
    retry_after_s: int
    limit: int


def check(scope: str, identity: str, limit: int) -> Decision | None:
    """None = Redis unavailable (caller applies the fail mode)."""
    try:
        r = get_redis()
        now = int(time.time() * 1000)
        allowed, remaining, retry_ms = r.eval(
            SLIDING_WINDOW, 1, f"rl:{scope}:{identity}", now, WINDOW_MS, limit, f"{now}-{uuid.uuid4().hex[:8]}"
        )
    except RedisUnavailable:
        return None
    except Exception as exc:  # connection refused, timeout, auth error...
        mark_down("ratelimit", exc)
        return None
    return Decision(bool(allowed), int(remaining), max(1, -(-int(retry_ms) // 1000)), limit)


def _enforce(scope: str, identity: str, limit: int, response: Response) -> None:
    s = get_settings()
    if not s.rate_limit_enabled:
        return
    decision = check(scope, identity, limit)
    if decision is None:
        if s.rate_limit_fails_open:
            RATE_LIMIT_BYPASSED.inc()
            return
        raise HTTPException(
            status.HTTP_503_SERVICE_UNAVAILABLE, "rate limiter unavailable", headers={"Retry-After": "5"}
        )
    response.headers[f"X-RateLimit-{scope.capitalize()}-Limit"] = str(decision.limit)
    response.headers[f"X-RateLimit-{scope.capitalize()}-Remaining"] = str(decision.remaining)
    if not decision.allowed:
        RATE_LIMITED.labels(scope).inc()
        raise HTTPException(
            status.HTTP_429_TOO_MANY_REQUESTS,
            f"rate limit exceeded ({decision.limit} requests/min per {scope}); retry in {decision.retry_after_s} s",
            headers={"Retry-After": str(decision.retry_after_s)},
        )


def limit_ip(request: Request, response: Response) -> None:
    """Runs BEFORE auth, so guessing API keys from one IP is throttled too."""
    client = request.client.host if request.client else "unknown"
    _enforce("ip", client, get_settings().rate_limit_ip_per_min, response)


def limit_key(response: Response, key_id: str = Depends(require_api_key)) -> str:
    """Auth + per-key limit for /v1/chat (the expensive route). Returns the key fingerprint."""
    _enforce("key", key_id, get_settings().rate_limit_key_per_min, response)
    return key_id


UI_LOGIN_PATH = "/ui/login"


def login_block(client: str) -> tuple[int, str, dict[str, str]] | None:
    """(status, message, headers) when a UI login attempt from this IP must be refused, else None. Every attempt
    counts, right or wrong: at 10 a minute a password can't be guessed by trying."""
    s = get_settings()
    if not s.rate_limit_enabled:
        return None
    decision = check("login", client, s.rate_limit_login_per_min)
    if decision is None:
        if s.rate_limit_fails_open:
            RATE_LIMIT_BYPASSED.inc()
            return None
        return 503, "rate limiter unavailable", {"Retry-After": "5"}
    if decision.allowed:
        return None
    RATE_LIMITED.labels("login").inc()
    return (
        429,
        f"too many login attempts ({decision.limit} per minute); retry in {decision.retry_after_s} s",
        {"Retry-After": str(decision.retry_after_s)},
    )


class LoginRateLimitMiddleware:
    """Per-IP limit on POST /ui/login, the mounted Gradio app's login form. Pure ASGI (like RequestContextMiddleware),
    so it never buffers Gradio's streaming responses; every other request passes straight through."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] == "http" and scope.get("method") == "POST" and scope.get("path") == UI_LOGIN_PATH:
            client = (scope.get("client") or ("unknown", 0))[0]
            if blocked := await run_in_threadpool(login_block, client):
                code, message, headers = blocked
                request_id = scope.get("state", {}).get("request_id")
                body = {"error": {"code": CODES.get(code, "error"), "message": message, "request_id": request_id}}
                await JSONResponse(body, status_code=code, headers=headers)(scope, receive, send)
                return
        await self.app(scope, receive, send)
