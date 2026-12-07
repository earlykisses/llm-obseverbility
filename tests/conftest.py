import os

import pytest

# Unit tests must never send traces or call real LLMs: blank the keys before `app` is imported.
for key in ("LANGFUSE_PUBLIC_KEY", "LANGFUSE_SECRET_KEY", "GROQ_API_KEY", "GEMINI_API_KEY"):
    os.environ[key] = ""

# API tests: a known key, no model/Qdrant warm-up at startup, plain-text logs.
os.environ["API_KEYS"] = "test-key,second-key"
os.environ["API_WARMUP"] = "false"
os.environ["LOG_JSON"] = "false"
os.environ["APP_ENV"] = "test"
# The chat UI is mounted only behind a login; tests log in with these (fake) credentials.
os.environ["UI_USERNAME"] = "tester"
os.environ["UI_PASSWORD"] = "ui-test-password"  # pragma: allowlist secret
# Online evaluation judges live answers in the background; tests that cover it switch it on themselves.
os.environ["ONLINE_EVAL_ENABLED"] = "false"
# The golden-question canary answers real questions on a timer; its tests call it directly.
os.environ["CANARY_ENABLED"] = "false"


@pytest.fixture(autouse=True)
def fake_redis(monkeypatch):
    """Every test gets its own empty in-memory Redis (with Lua): never the real one, no state between tests."""
    import fakeredis

    from app.core import redis_client
    from app.rag import vectorstore

    server = fakeredis.FakeServer()
    client = fakeredis.FakeRedis(server=server, decode_responses=True)
    redis_client.reset()
    vectorstore.breaker.reset()  # a Qdrant-down test must not leave the breaker open for the next one
    monkeypatch.setattr(redis_client, "_client", lambda: client)
    yield client
    redis_client.reset()
    vectorstore.breaker.reset()
