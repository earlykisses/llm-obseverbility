import os

# Unit tests must never send traces or call real LLMs: blank the keys before `app` is imported.
for key in ("LANGFUSE_PUBLIC_KEY", "LANGFUSE_SECRET_KEY", "GROQ_API_KEY", "GEMINI_API_KEY"):
    os.environ[key] = ""

# API tests: a known key, no model/Qdrant warm-up at startup, plain-text logs.
os.environ["API_KEYS"] = "test-key,second-key"
os.environ["API_WARMUP"] = "false"
os.environ["LOG_JSON"] = "false"
os.environ["APP_ENV"] = "test"
