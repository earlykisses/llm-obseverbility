"""Central settings, loaded from environment variables and `.env`.

Process-wide environment defaults (cache locations, Hugging Face download mode) live in app/_env.py,
which app/__init__.py runs before anything else.
"""

from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

from app._env import CACHE_DIR  # noqa: F401  (re-exported: used by embeddings for the fastembed cache)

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
    # Each Groq model has its own quota pool (free tier: 8K tokens/min, 200K tokens/day). The fallback uses a
    # different pool from the judge, so a generator outage can't also starve the eval judge.
    fallback_provider: str = "groq"
    fallback_model: str = "openai/gpt-oss-20b"
    judge_provider: str = "groq"
    judge_model: str = "qwen/qwen3.8-27b"  # different family than the generator -> less self-grading bias
    # Offline judge rubric (app/rag/prompts.py JUDGE_PROMPTS). v1 = every published eval; v2 = the rubric fix from the
    # human audit (completeness, rounding). Switch only after evals/rejudge.py shows v2 agrees better with the labels.
    judge_prompt_version: str = "v1"
    temperature: float = 0.2
    # Measured: answers average 30 tokens + 86 reasoning (max seen 446 reasoning). 768 leaves headroom for the
    # hidden reasoning while stopping runaway generations (was 2048).
    max_tokens: int = 768
    llm_timeout_s: float = 30.0
    # SDK retries with exponential backoff (rate limits, connection errors). Serving keeps it low, so users get a fast
    # 503; eval runs raise it (LLM_MAX_RETRIES=8, ~40 s) because one network drop otherwise invalidates a day of quota.
    llm_max_retries: int = 2
    # Bulkhead: answer generations in flight at once (0 = unlimited). Groq's free tier serves ~4-5 answers/min,
    # so more concurrent calls only queue; extra requests wait up to llm_queue_timeout_s, then get 503 overloaded.
    llm_max_concurrency: int = 4
    llm_queue_timeout_s: float = 2.0
    # Model router (app/rag/router.py): plain lookups -> small model, reasoning -> generator_model.
    # On since the 2026-12-02 dev A/B (docs/results.md): accuracy 50.0% -> 49.0% (within the 2-point bar). The
    # small model matched the big one on its 12 questions (8.5 vs 8.0 correct). 23.5% of answers move to gpt-oss-20b,
    # p50 latency 14.5 s -> 2.1 s under free-tier throttling.
    router_enabled: bool = True
    router_simple_provider: str = "groq"
    router_simple_model: str = "openai/gpt-oss-20b"
    groq_daily_token_cap: int = 200_000  # per model, free plan; evals check it before starting

    # --- API ----------------------------------------------------------------
    api_keys: str = ""  # comma-separated; clients send one in the X-API-Key header. Empty = API refuses /v1 calls
    api_host: str = "127.0.0.1"
    api_port: int = 8000
    api_base_url: str = "http://127.0.0.1:8000"  # where the Gradio UI sends its requests
    api_warmup: bool = True  # load the embedding model + Qdrant client at startup (tests turn it off)
    cors_origins: str = ""  # comma-separated browser origins allowed to call the API; empty = none
    max_question_chars: int = 2000
    # Client-sent history (ChatRequest.history), all messages together. The prompt only uses the last 2 x HISTORY_TURNS
    # (8) messages: 4 questions (<= 2,000 chars) + 4 answers (avg 30 tokens, max_tokens 768) fit well within it. Without
    # a total cap, 20 x 8,000 chars = 160K reached retrieval and the guard (security review 2026-12-04).
    max_history_chars: int = 16_000
    # Chat UI login (/ui). The UI calls the API with the server's own key, so an open UI is an open API: it needs a
    # login, and without UI_PASSWORD it is not mounted at all (fails closed, like API_KEYS). Security review 2026-12-04.
    ui_username: str = "admin"
    ui_password: str = ""
    # Prompt-injection classifier behind the regex guard: "" (regex only) | "local:<HF model>" | "groq:<model>".
    # Chosen from the safety eval (docs/results.md, Phase 13); fails open (counted) if the classifier errors.
    injection_classifier: str = ""
    injection_threshold: float = 0.5
    log_json: bool = True
    log_file: str = ""  # also write JSON logs here, rotated (compose: /var/log/rag/api.log, tailed into Loki)

    # --- Redis: rate limits, response cache, chat history -------------------
    redis_url: str = "redis://127.0.0.1:6379/0"  # compose network: redis://redis:6379/0
    redis_password: str = ""
    redis_timeout_s: float = 0.25  # a slow/dead Redis must not slow down every request
    rate_limit_enabled: bool = True
    rate_limit_key_per_min: int = 20  # /v1/chat per API key (Groq free tier: 30 requests/min per model)
    rate_limit_ip_per_min: int = 60  # /v1/* per client IP, also counts failed auth (slows key guessing)
    rate_limit_login_per_min: int = 10  # UI login attempts per client IP (Gradio's login form has no limit of its own)
    rate_limit_fail_mode: str = ""  # open | closed; "" = closed in production, open elsewhere
    cache_enabled: bool = True
    cache_ttl_s: int = 24 * 3600
    history_ttl_s: int = 24 * 3600

    # --- Data ---------------------------------------------------------------
    # Read from RAG_DATA_DIR, not DATA_DIR: a machine-wide DATA_DIR (set by another app) silently
    # redirected all downloads/caches into that app's folder.
    data_dir: Path = Field(default=ROOT / "data", validation_alias="RAG_DATA_DIR")
    financebench_dataset: str = "PatronusAI/financebench"
    financebench_pdf_base_url: str = "https://raw.githubusercontent.com/patronus-ai/financebench/main/pdfs"
    # Chosen by scripts/compare_parsers.py on dev gold pages: same word recall as pdfplumber,
    # closer word order to the gold text (0.957 vs 0.948) and ~2.3x faster (97 vs 43 pages/s).
    pdf_parser: str = "pypdf"
    # Parallel parse processes. 15 workers on a 16 GB laptop (with Docker running) exhausted RAM and
    # killed a worker; 4 parses all 84 filings in about a minute.
    parse_workers: int = 4

    # --- Embeddings (same model + library on the ingestion and query side) --
    embedding_model: str = "BAAI/bge-base-en-v1.5"
    embed_device: str = "cuda:0"  # falls back to CPU automatically when CUDA is unavailable (e.g. CI)
    embed_batch_size: int = 64
    # bge-v1.5 retrieval instruction: prepended to queries only, never to passages
    query_instruction: str = "Represent this sentence for searching relevant passages: "
    chunk_tokens: int = 400  # bge max sequence is 512 tokens; leave room for special tokens + header
    chunk_overlap_tokens: int = 50
    chunk_header: bool = False  # prepend "company | doc | page" to embedded text (a Phase 5 experiment)

    # --- Vector store -------------------------------------------------------
    qdrant_path: Path = ROOT / "data" / "qdrant"  # embedded Qdrant, used only when qdrant_url is empty
    # docker compose: http://127.0.0.1:6333 from the laptop, http://qdrant:6333 inside the compose network.
    # Use 127.0.0.1, not "localhost": on Windows localhost tries IPv6 first and each call waited ~2 s.
    qdrant_url: str = ""
    qdrant_api_key: str = ""
    qdrant_timeout_s: int = 60  # ingestion upserts big batches; the API container sets 5 (a hung Qdrant holds threads)
    collection: str = "docs"  # an ALIAS; ingestion builds versioned collections and switches it atomically
    collection_version: str = "v1"

    # --- Retrieval (switches measured by evals/run_retrieval.py on the dev split) ---------
    # Gold page among the 4 chunks the LLM sees (dev, 51 q): dense 29.4% -> +company+year filter 49.0%
    # -> +bge-reranker-v2-m3 56.9% (retrieval p50 60 ms -> 638 ms). Hybrid BM25 and bge-reranker-base
    # lowered it, so they stay off. Full table: docs/results.md.
    retrieval_hybrid: bool = False
    retrieval_company_filter: bool = True
    retrieval_year_filter: bool = True
    reranker_model: str = "BAAI/bge-reranker-v2-m3"  # "" = off (saves ~1.1 GB VRAM, ~2 GB RAM, ~580 ms)
    retrieval_candidates: int = 30

    # --- RAG ----------------------------------------------------------------
    top_k: int = 4
    # Below this top cosine score we answer "I don't know" without calling the LLM.
    # Provisional (bge-base, dev split): answerable top-1 scores 0.610-0.695, off-topic <= 0.526.
    # Phase 3 re-calibrates it with a proper unanswerable question set.
    min_relevance: float = 0.57
    history_turns: int = 4
    prompt_name: str = "rag-answer"
    prompt_label: str = "production"

    # --- Online evaluation (app/rag/online_eval.py, roadmap item 7) ------------
    # The judge scores a sample of live answers after they are served. Its model pool (200K tokens/day) is shared
    # with the offline evals, which plan against 90% of it (evals/budget.py counts online judge calls too).
    # A judgment costs ~2.4K tokens (offline judge average), so 30/day ~ 75K leaves ~105K: a dev eval's judge needs
    # ~62K. Before a test-split eval (~121K judge tokens), set ONLINE_EVAL_DAILY_CAP=0 for that day.
    online_eval_enabled: bool = True
    online_eval_sample_rate: float = 0.2  # share of eligible answers judged (fresh, answered, not a cache hit)
    online_eval_daily_cap: int = 30  # judged answers per UTC day, counted in Redis (Redis down = judge nothing)

    # --- Golden-question canary (app/rag/canary.py, roadmap item 8) ----------------------------------
    # 4 dev questions with known numeric answers, answered through the real pipeline (no cache) every interval.
    # ~1.7K generator tokens each: 4 runs/day ~ 27K tokens/day (~14% of a model's daily pool), no judge tokens.
    # Set CANARY_ENABLED=false before a test-split eval, like ONLINE_EVAL_DAILY_CAP=0.
    canary_enabled: bool = True
    canary_interval_s: int = 6 * 3600

    @property
    def rate_limit_fails_open(self) -> bool:
        """Redis down: open = serve without limits (availability), closed = 503 (protects the LLM quota)."""
        mode = self.rate_limit_fail_mode or ("closed" if self.app_env == "production" else "open")
        return mode == "open"

    @property
    def api_key_list(self) -> list[str]:
        return [k.strip() for k in self.api_keys.split(",") if k.strip()]

    @property
    def cors_origin_list(self) -> list[str]:
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]

    @property
    def tracing_enabled(self) -> bool:
        return bool(self.langfuse_public_key and self.langfuse_secret_key)

    @property
    def collection_name(self) -> str:
        """Physical collection for this model + version, e.g. financebench_bge-base-en-v1.5_v1."""
        model = self.embedding_model.split("/")[-1].lower()
        return f"financebench_{model}_{self.collection_version}"


@lru_cache
def get_settings() -> Settings:
    return Settings()
