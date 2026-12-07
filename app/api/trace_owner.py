"""Which API key received which answer, so feedback can only rate the caller's own answers.

/v1/chat stores `owner:<trace_id>` = key fingerprint for FEEDBACK_WINDOW_S; /v1/feedback accepts a trace only from
that key. Before this (security review 2026-12-04), any key could score any trace id it learned or guessed, which
would also feed fake thumbs-down into the regression queue (evals/feedback.py).
"""

from app.core.redis_client import RedisUnavailable, get_redis, mark_down

FEEDBACK_WINDOW_S = 7 * 24 * 3600  # users rate an answer right after reading it; a week is generous


def _key(trace_id: str) -> str:
    return f"owner:{trace_id}"


def remember(trace_id: str, key_id: str) -> None:
    """Best effort: Redis down only means this answer can't be rated later."""
    try:
        get_redis().set(_key(trace_id), key_id, ex=FEEDBACK_WINDOW_S)
    except RedisUnavailable:
        pass
    except Exception as exc:
        mark_down("trace_owner", exc)


def owner(trace_id: str) -> str | None:
    """The key fingerprint that received this answer; None when unknown or expired. Raises RedisUnavailable."""
    try:
        return get_redis().get(_key(trace_id))
    except RedisUnavailable:
        raise
    except Exception as exc:
        mark_down("trace_owner", exc)
        raise RedisUnavailable(str(exc)) from exc
