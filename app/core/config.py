"""Central settings, loaded from environment variables and `.env`."""

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT = Path(__file__).resolve().parents[2]  # repo root (app/core/config.py -> ../../)


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=ROOT / ".env", extra="ignore")

    # --- Langfuse -----------------------------------------------------------
    langfuse_public_key: str = ""
    langfuse_secret_key: str = ""
    langfuse_base_url: str = "https://cloud.langfuse.com"  # US: https://us.cloud.langfuse.com
    app_env: str = "development"  # shows up as the Langfuse "environment" filter
    app_release: str = "0.1.0"  # shows up as the Langfuse "release" filter

    # --- LLM providers (both speak the OpenAI API) --------------------------
    groq_api_key: str = ""
    gemini_api_key: str = ""
    generator_provider: str = "groq"
    generator_model: str = "openai/gpt-oss-120b"  # open-weight model hosted by Groq (not the OpenAI API)
    fallback_provider: str = "groq"
    fallback_model: str = "qwen/qwen3.8-27b"
    judge_provider: str = "groq"
    judge_model: str = "qwen/qwen3.8-27b"  # different family than the generator -> less self-grading bias
    temperature: float = 0.2
    max_tokens: int = 2048  # reasoning models spend part of this budget on thinking
    llm_timeout_s: float = 30.0

    # --- RAG ----------------------------------------------------------------
    docs_dir: Path = ROOT / "data" / "docs"
    qdrant_path: Path = ROOT / "data" / "qdrant"  # embedded Qdrant, used only when qdrant_url is empty
    # docker compose: http://127.0.0.1:6333 from the laptop, http://qdrant:6333 inside the compose network.
    # Use 127.0.0.1, not "localhost": on Windows localhost tries IPv6 first and each call waited ~2 s.
    qdrant_url: str = ""
    qdrant_api_key: str = ""
    collection: str = "docs"
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    chunk_size: int = 800
    chunk_overlap: int = 150
    top_k: int = 4
    # Below this top cosine score we answer "I don't know" without calling the LLM.
    # Calibrated on the sample docs (bge-small): answerable >= 0.57, off-topic ~0.38.
    min_relevance: float = 0.50
    history_turns: int = 4
    prompt_name: str = "rag-answer"
    prompt_label: str = "production"

    @property
    def tracing_enabled(self) -> bool:
        return bool(self.langfuse_public_key and self.langfuse_secret_key)


@lru_cache
def get_settings() -> Settings:
    return Settings()
