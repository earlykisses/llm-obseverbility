"""Server-side chat history in Redis, so the API is stateless (any replica can serve the next turn).

Namespaced by API-key fingerprint AND session id: a client cannot read another client's conversation by
guessing a session id. Last 2 x HISTORY_TURNS messages kept, TTL renewed on every turn. Redis down -> no history
(the question is answered without context) rather than an error.
"""

import json

from app.core.config import get_settings
from app.core.redis_client import RedisUnavailable, get_redis, mark_down


def _key(namespace: str, session_id: str) -> str:
    return f"hist:{namespace}:{session_id}"


def _max_messages() -> int:
    return max(2, get_settings().history_turns * 2)


def load(namespace: str, session_id: str) -> list[dict]:
    try:
        raw = get_redis().lrange(_key(namespace, session_id), -_max_messages(), -1)
    except RedisUnavailable:
        return []
    except Exception as exc:
        mark_down("history_load", exc)
        return []
    return [json.loads(m) for m in raw]


def append(namespace: str, session_id: str, question: str, answer: str) -> None:
    key = _key(namespace, session_id)
    try:
        pipe = get_redis().pipeline(transaction=True)
        pipe.rpush(
            key, json.dumps({"role": "user", "content": question}), json.dumps({"role": "assistant", "content": answer})
        )
        pipe.ltrim(key, -_max_messages(), -1)
        pipe.expire(key, get_settings().history_ttl_s)
        pipe.execute()
    except RedisUnavailable:
        pass
    except Exception as exc:
        mark_down("history_append", exc)
