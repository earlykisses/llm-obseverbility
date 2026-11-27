import os

# Unit tests must never send traces or call real LLMs: blank the keys before `app` is imported.
for key in ("LANGFUSE_PUBLIC_KEY", "LANGFUSE_SECRET_KEY", "GROQ_API_KEY", "GEMINI_API_KEY"):
    os.environ[key] = ""
