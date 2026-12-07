# Architecture

How the system is built and why. Requirements: [prd.md](prd.md). Stack and versions: [tech_stack.md](tech_stack.md).
Stored data: [database_schema.md](database_schema.md). The full design with diagrams is in
[report/PROJECT_REPORT.md](report/PROJECT_REPORT.md).

## 1. System context

```
                      DOCKER COMPOSE on one laptop (every port bound to 127.0.0.1)

 analyst ─► Gradio UI (/ui) ─┐
 program ─► HTTP client ─────┴─► api :8000  FastAPI, 1 uvicorn worker, GPU 0
                                  │
                                  ├─► qdrant :6333   28,560 chunks behind the alias "docs"   (circuit breaker)
                                  ├─► redis  :6379   rate limits, answer cache, chat history  (circuit breaker)
                                  ├─► Groq API       gpt-oss-120b, gpt-oss-20b, judge qwen3.8-27b
                                  └─► Langfuse Cloud traces, scores, prompts, datasets, experiments

 prometheus :9090 ─ scrapes api, qdrant, redis-exporter ─► grafana :3000  (2 dashboards, 19 alert rules)
 api log file ─ alloy (read-only) ─► loki :3100 ─► grafana       (logs; trace_id links to Langfuse)

 LAPTOP (offline):  ingestion CLI   PDF → pages → chunks → GPU embeddings → new collection version → alias switch
 LAPTOP / CI:       evals           datasets → pipeline → evaluators + LLM judge → results JSON + Langfuse experiment
 GITHUB ACTIONS:    lint + tests on every push; retrieval gate on PRs from a Qdrant snapshot; manual LLM eval
```

## 2. Request path: `POST /v1/chat`

```
request
 └─ RequestContextMiddleware      X-Request-ID, latency histogram (trace id as exemplar), JSON access log
    └─ limit_ip                   Redis sliding window per client IP (runs before auth: slows key guessing)
       └─ require_api_key         constant-time compare; no keys configured = 503 (fails closed)
          └─ limit_key            Redis sliding window per API key
             └─ routes.chat       history from the request, or from Redis by session_id
                └─ pipeline.answer        one Langfuse trace "rag-chat"
                   ├─ guardrail           question + client-sent history: regex, then DeBERTa → "blocked" (200)
                   ├─ cache-lookup        first turns only; versioned key → HIT returns here
                   ├─ retrieve            contextualize → embed → gate probe → filtered search (30) → rerank → top 4
                   ├─ relevance gate      top-1 cosine < 0.57 → "I don't know" without an LLM call
                   ├─ route               rules: simple → gpt-oss-20b, complex → gpt-oss-120b
                   ├─ generate-answer     bulkhead (4 slots, else 503 overloaded) → Groq → fallback model
                   └─ cache store         fresh, non-fallback answers only
             └─ response          answer, status, sources (1-based pages), trace link; 503 + Retry-After on outages
 └─ background task (after the response is sent)
    └─ online_eval        20% of eligible answers, ≤ 30/day: judge groundedness + relevance in its own trace

background loop in the API (app/rag/canary.py)
 └─ every 6 h (Redis lock canary:lock): 4 golden dev questions → pipeline.answer (no cache)
    → numeric check (1%), gold filing in sources, no refusal, no fallback → rag_canary_* metrics, canary_pass score
```

## 3. Retrieval

1. **Contextualize:** a follow-up that names no company inherits the previous turn's company and years.
2. **Query understanding** (rules, no LLM): which company (from the corpus's company list) and which fiscal years.
3. **Embed** the question with bge-base (query instruction prefix), on GPU 0.
4. **Gate probe:** unfiltered dense top-1 cosine. Below 0.57 the pipeline stops and answers "I don't know".
5. **Filtered dense search:** 30 candidates from that company's filing for that year (falls back to company only).
6. **Rerank** with bge-reranker-v2-m3 and keep the top 4 for the prompt.

Each switch (`RETRIEVAL_COMPANY_FILTER`, `RETRIEVAL_YEAR_FILTER`, `RETRIEVAL_HYBRID`, `RERANKER_MODEL`, `TOP_K`) was
chosen on the dev split with `evals/run_retrieval.py`, which costs no LLM tokens.

## 4. Ingestion (offline, laptop GPU)

```
financebench.py   questions (Hugging Face) + 84 PDFs (GitHub), sha256 manifest, dev/test split (seed 42)
pdf_parse.py      pypdf page by page, cached on disk, 4 worker processes
chunking.py       400 tokens, 50 overlap, line-aware, never across pages (every chunk cites one page)
pipeline.py       embed dense (bge-base) + sparse (BM25) → upsert into financebench_<model>_<version>
                  → unchanged documents skipped by checksum → alias "docs" switched atomically
```

A full re-index raises `COLLECTION_VERSION`, builds the new collection, then moves the alias: zero downtime, and
rollback is pointing the alias back. With the same version, ingestion updates the current collection incrementally. The cache key contains the physical collection name, so old cached answers can never be served.

## 5. Evaluation (offline)

```
eval_data.py      dev (51 + 10 unanswerable), test (99 + 20), regression (reviewed 👎 cases) → Langfuse datasets
run_experiment.py budget pre-flight → each item through pipeline.answer (no cache, no fallback)
evaluators.py     retrieval recall, numeric match, abstention, citation, LLM judge (correctness, faithfulness)
results/*.json    config snapshot + per-item scores; mixed-model or errored runs saved as *_INVALID.json
compare.py        confidence intervals; paired bootstrap + exact McNemar between two runs
audit.py          blind human labels → judge kappa + error taxonomy
rejudge.py        re-grade the labelled answers with another judge rubric, compare agreement
feedback.py       👎 in Langfuse → review sheet → regression.jsonl
```

## 6. Cross-cutting concerns

| Concern | How |
|---|---|
| **Resilience** | Circuit breakers on Redis and Qdrant with a background probe (`app/core/breaker.py`); LLM bulkhead of 4; fallback model; outages return 503 + `Retry-After`; Redis down degrades features instead of failing requests |
| **Observability** | The three pillars, each leading to the same trace. Langfuse: one trace per question, scores, cost, prompt version. Prometheus: low-cardinality RED and dependency metrics; latency exemplars open the Langfuse trace. Loki: JSON log lines via Alloy; `trace_id` opens the Langfuse trace. Grafana: SLO burn-rate alerts, quota forecast, online groundedness, golden-question canary |
| **Security** | API keys only in `.env`, compared in constant time, logged as an 8-character fingerprint; per-IP and per-key limits; chat UI behind a login (disabled without `UI_PASSWORD`, attempts rate-limited); client-sent history checked by the injection guard and capped at 16,000 characters; feedback only on the caller's own answers; client `user_id`s namespaced under the key; `/ready` terse in production; unused secrets kept out of the api container; Prometheus lifecycle API off; no service gets the Docker socket; ports on `127.0.0.1`; non-root container; secret scan in pre-commit and CI |
| **Privacy** | No question text in logs or metrics; PII masked (Luhn/Verhoeff checks) before traces leave the machine; the cache stores only a hash of the question |
| **Configuration** | One `Settings` class (`app/core/config.py`); every default carries the measurement that chose it |
| **Statelessness** | Chat history and cache live in Redis, so any API replica could serve the next turn |

## 7. Code organisation

```
app/api/      HTTP layer only: routes, schemas, auth, rate limits, errors, middleware, HTTP metrics, readiness
app/core/     shared services: settings, logging, Langfuse, PII + injection guards, Redis client, breaker, metrics
app/rag/      the RAG domain: pipeline, query understanding, retrieval, embeddings, vector store, router,
              LLM clients, prompts, cache, history, online evaluation
app/ingest/   offline corpus building: download, parse, chunk, index
app/ui/       Gradio client of the API
evals/        offline evaluation and audits (never imported by the service)
loadtest/     Locust load test, cache pre-warm, failure-drill probe
scripts/      one-off operations: snapshots, prompts, prices, CI lock, secret scan, benchmarks
tests/        286 unit tests (fakeredis; no network, no keys)
```

Dependencies point one way: `api` → `rag` → `core`. `ingest` and `evals` use `rag` and `core`, and nothing in `app/`
imports `evals/`. Most modules are under 150 lines and say their single job in the first line of their docstring.

## 8. Key decisions

| Decision | Reason |
|---|---|
| Company/year filters + reranker, no hybrid search | gold page in context 29.4% → 56.9% on dev; BM25 hybrid and a smaller reranker lowered it |
| Relevance gate at 0.57 | below it, answers can only hallucinate; a coverage sweep kept it there |
| Rule-based router | 23.5% of answers to the small model, accuracy within noise, p50 14.5 s → 2.1 s |
| Judge from another model family | avoids a model grading its own answers; validated at kappa 0.72 against human labels |
| One uvicorn worker | one copy of the models in 6 GB of VRAM; blocking work runs in FastAPI's thread pool |
| Versioned collections behind an alias | re-index with zero downtime and instant rollback |
| Fail closed on auth; rate limits fail closed in production | an unconfigured or unprotected API must not burn the LLM quota |
| Online evaluation after the response | quality monitoring without adding latency; daily cap protects the judge's quota |
