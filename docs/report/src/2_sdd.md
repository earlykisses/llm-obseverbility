# Part II: Software Design Document (SDD)

This part follows the structure of IEEE 1016 (software design descriptions), adapted to the size of this project.

## 1. Introduction

### 1.1 Purpose

This section describes the design of the RAG service:
- its requirements, architecture, components and data structures;
- its interfaces, and the design for reliability, security and observability.

It is written for engineers who will maintain or extend the system.

### 1.2 Scope

In scope:
- the HTTP API and its chat pipeline;
- the ingestion pipeline;
- the evaluation tooling;
- the deployment (docker compose on one machine with one GPU);
- the monitoring stack and the CI workflows.

### 1.3 Definitions

| Term | Meaning |
|---|---|
| RAG | Retrieval-augmented generation: retrieve relevant text, then let an LLM answer from it |
| Chunk | A ≤400-token piece of one PDF page, the unit of retrieval |
| Gold page | The evidence page FinanceBench labels for a question |
| In-context recall (ctx_recall@4) | Share of questions whose gold page is among the 4 chunks sent to the LLM |
| Gate | The relevance check: unfiltered top-1 cosine similarity ≥ 0.57 |
| Alias | A Qdrant name (`docs`) pointing at one physical collection version |
| Breaker | A circuit breaker that stops calls to a dependency known to be down |
| Fail-open / fail-closed | Rate-limit behaviour when Redis is down: serve without limits, or refuse with 503 |
| Trace | A Langfuse record of one question with nested spans and scores |

## 2. System overview

The system answers natural-language questions about 84 SEC filings:
1. A client calls `POST /v1/chat` with an API key.
2. The API applies rate limits and a prompt-injection guard.
3. It serves repeated questions from a versioned cache.
4. Otherwise it retrieves the four most relevant chunks (filtered dense search plus a cross-encoder reranker).
5. It asks an LLM on Groq to answer only from those chunks, with citations.

Every step is traced in Langfuse and measured in Prometheus.

![System context](diagrams/png/01_context.png)

## 3. Requirements specification

### 3.1 Functional requirements

| ID | Requirement | Implementation | Verified by |
|---|---|---|---|
| FR-1 | Answer a question about the filings with cited sources (document, 1-based page) | `pipeline.answer`, `ChatResponse.sources` | tests, evals |
| FR-2 | Answer "I don't know" when the filings do not support an answer | relevance gate + prompt instruction | hallucination rate |
| FR-3 | Refuse prompt-injection attempts | `safety.detect_injection`: regex, then a DeBERTa-v3 classifier (`core/injection.py`) | safety eval (recall 36.7%, 0/180 real questions blocked) |
| FR-4 | Support follow-up questions within a session | Redis history + `contextualize()` | tests, live check |
| FR-5 | Record user feedback on an answer | `POST /v1/feedback` → Langfuse score | tests |
| FR-6 | Authenticate clients by API key | `security.require_api_key` | tests |
| FR-7 | Rate-limit per key and per IP | Redis Lua sliding window | tests, load test |
| FR-8 | Serve repeated first-turn questions from a cache | `rag/cache.py` | tests, live |
| FR-9 | Re-index the corpus without downtime | versioned collections + alias switch | ingestion runs |
| FR-10 | Evaluate retrieval and answers on fixed splits | `evals/*` | results files |
| FR-11 | Expose health, readiness and metrics endpoints | `/health`, `/ready`, `/metrics` | tests, drills |
| FR-12 | Provide a chat UI | Gradio at `/ui` | manual |

### 3.2 Non-functional requirements

| ID | Quality | Target | Measured |
|---|---|---|---|
| NFR-1 | Cost | No paid API; free tiers only | Groq + Langfuse free tiers; local GPU |
| NFR-2 | Latency (cache hit) | < 100 ms p95 at 20 users | 36 ms |
| NFR-3 | Latency (uncached answer) | < 8 s p95 (alert threshold) | 2–3 s single request on the free tier |
| NFR-4 | Throughput | No failures at 50 concurrent users (non-LLM paths) | 0 / 9,856; 93 req/s |
| NFR-5 | Availability under dependency failure | Degrade, don't crash; 503 + Retry-After for outages | Drills pass; recovery 0.6 s |
| NFR-6 | Observability | Every request traced; RED metrics; alerts with runbooks | 19 alerts (SLO burn rates, online groundedness, golden-question canary); trace links from metrics |
| NFR-7 | Privacy | No question text in logs or metrics; PII masked in traces | Masker 0.07% false positives, 100% recall |
| NFR-8 | Security | Keys only in `.env`; ports on localhost; non-root container | Secret scan in CI; history audited |
| NFR-9 | Reproducibility | Locked dependencies; versioned index; snapshot for CI | uv locks; sha256-checked snapshot |
| NFR-10 | Maintainability | Tests, lint, CI; documented decisions | 286 tests; 3 workflows; this document |
| NFR-11 | Resource fit | Run on 6 GB VRAM / 16 GB RAM | 1 worker, fp16; API container capped at 6 GB |

## 4. Architecture

### 4.1 Architectural style

The system is a single service, a **modular monolith**, backed by managed infrastructure containers:
- **Request path:** a pipeline of stages (guard → cache → retrieve → gate → route → generate). Each stage has its
  own Langfuse span and Prometheus metric.
- **Two observability planes:** Langfuse for LLM quality, Prometheus/Grafana for system health.
- **Batch jobs** (ingestion, evals) share the same modules as the API, so evaluation measures exactly the serving
  code.

### 4.2 Deployment view

![Deployment](diagrams/png/02_deployment.png)

| Service | Image | Port (host) | Purpose | Health |
|---|---|---|---|---|
| api | built from `docker/api/Dockerfile` | 127.0.0.1:8000 | FastAPI, UI, GPU models | `GET /ready` |
| qdrant | qdrant/qdrant:v1.20.2 | 127.0.0.1:6333 | vectors + payload | readyz |
| redis | redis:8.12.0-alpine | 127.0.0.1:6379 | limits, cache, history | `PING` |
| redis-exporter | oliver006/redis_exporter:v1.99.0 | 127.0.0.1:9121 | Redis metrics | — |
| prometheus | prom/prometheus:v3.16.0 | 127.0.0.1:9090 | metrics TSDB | `/-/ready` |
| grafana | grafana/grafana:13.3.2 | 127.0.0.1:3000 | dashboards, alerting | `/api/health` |

### 4.3 Component view

![Components](diagrams/png/03_components.png)

## 5. Component design

### 5.1 `app/api`: HTTP layer

| Module | Responsibility |
|---|---|
| `main.py` | `create_app()`: middleware, error handlers, routes, Gradio mount at `/ui`, lifespan warm-up, `init_series()` |
| `routes.py` | `/v1/chat`, `/v1/feedback`, `/health`, `/ready`, `/metrics`; maps outage statuses to 503 + `Retry-After` |
| `security.py` | API-key check (constant-time compare; fail-closed if no keys); key fingerprint for logs and namespaces |
| `ratelimit.py` | Lua sliding window; `limit_ip` (before auth) and `limit_key`; fail-open/closed; `X-RateLimit-*` headers |
| `schemas.py` | Pydantic request/response and error models |
| `errors.py` | One error shape; validation errors without values; 500s without internals |
| `middleware.py` | Request ID (accepts safe client IDs), timing, HTTP metrics by route template |
| `health.py` | Warm-up (embedding model, reranker, Qdrant, corpus version, prompt); readiness checks |
| `metrics.py` | HTTP and answer metrics, `/metrics` rendering |

### 5.2 `app/rag`: question answering

| Module | Responsibility |
|---|---|
| `pipeline.py` | `answer()`: guard → prompt → cache lookup → retrieve → gate → route → LLM → cache store; one trace per call; `RagResult` |
| `retrieval.py` | `RetrievalConfig` (hybrid, filters, reranker, candidates, top_k, collection, skip_below_gate); `retrieve()` |
| `query_understanding.py` | `analyze()` (companies from the manifest plus aliases; fiscal years); `contextualize()` for follow-ups |
| `embeddings.py` | Device selection with CPU fallback; bge-base query embedding (instruction prefix); reranker scoring; BM25 sparse |
| `vectorstore.py` | Qdrant client, collection creation and payload indexes, alias switching, Qdrant breaker, `guarded()` |
| `llm.py` | Provider targets (primary → fallback), Langfuse-wrapped OpenAI client, metrics and cost per call; `llm_slot()` bulkhead |
| `router.py` | Rule signals (calculation, comparison, judgment, multi-year/company, length) → simple or complex tier |
| `prompts.py` | Langfuse prompt fetch by label with a code fallback; prompt v1/v2; judge prompt |
| `cache.py` | Normalisation, corpus version (cached, kept during outages), config fingerprint, key, get/put |
| `history.py` | Load/append per key fingerprint and session; trimmed; TTL |

### 5.3 `app/core`: shared services

| Module | Responsibility |
|---|---|
| `config.py` | `Settings` (pydantic-settings, `.env`); every tunable in one place |
| `_env.py` | Process environment defaults set before any library import (caches on D:, HF Xet off) |
| `observability.py` | Langfuse client (masking, environment, release), trace URLs |
| `pii.py` | PII masker for traces (email, phone, cards with Luhn, Aadhaar with Verhoeff, PAN, keys) |
| `injection.py` | Injection guard: regex, then the classifier (`local:<HF model>` on GPU fp16, or `groq:<model>`); question and client-sent history; latency metric; warm-up |
| `breaker.py` | `Breaker`: trip, check, background probe, status, reset; `DependencyUnavailable` |
| `redis_client.py` | Redis client (short timeouts, 0 retries) behind the Redis breaker |
| `metrics.py` | LLM, retrieval, cache, rate-limit, Redis, Qdrant and breaker metrics; `init_series()` |
| `pricing.py` | Groq list prices; `cost_usd()` including cached-input and reasoning tokens |
| `logging_setup.py` | JSON logs with the request ID from a context variable |

### 5.4 `app/ingest`: corpus pipeline

| Module | Responsibility |
|---|---|
| `financebench.py` | Download the questions (HF `datasets`) and PDFs; manifest with sha256; dev/test split (never reshuffled) |
| `pdf_parse.py` | pypdf page extraction in worker processes |
| `chunking.py` | Token chunking per page (400 tokens / 50 overlap) |
| `pipeline.py` | Incremental ingestion; new collection version; payload; alias switch (`--no-alias` for experiments) |

### 5.5 `evals`, `loadtest`, `scripts`

| Module | Responsibility |
|---|---|
| `evals/run_experiment.py` | Langfuse experiment: generate, judge, score; budget pre-flight; circuit breaker; shards; gates; invalid marking |
| `evals/run_retrieval.py` | LLM-free retrieval eval of named configs; per-item rows; shard + merge; gates |
| `evals/run_router.py`, `run_safety.py` | Router coverage and cost; injection and PII evaluation |
| `evals/evaluators.py`, `budget.py`, `merge_results.py`, `eval_data.py` | Metrics; token budget; shard merge; dataset sync |
| `evals/audit.py` + `audit_langfuse.py`, `label_sheet.py`, `audit_stats.py` | Judge audit CLI and join; reading a run back from Langfuse; the blind labelling sheet (CSV/XLSX); kappa, taxonomy, corrected accuracy |
| `loadtest/` | Locust user mix, cache pre-warm, drill probe |
| `scripts/` | Prompt seeding, model prices, Qdrant snapshot/restore, CI lock, secret scanner, benchmarks |

## 6. Data design

### 6.1 Qdrant collection

- **Physical collection:** `financebench_bge-base-en-v1.5_v1`.
- **Alias:** `docs`.
- **Vectors:** `dense` (768-dim, cosine) and `bm25` (sparse, kept for experiments).
- **Point ID:** `uuid5(doc_name#page#chunk_index)`, so re-ingesting a document overwrites its points.

| Payload field | Type | Indexed | Use |
|---|---|---|---|
| text | string | no | chunk text sent to the LLM |
| doc_name | keyword | yes | citation, evaluation, per-document delete |
| page | integer (0-based) | yes | citation (shown 1-based) |
| chunk_index | integer | no | stable IDs |
| company | keyword | yes | retrieval filter |
| doc_type | keyword | yes | 10-K / 10-Q / 8-K / earnings |
| fiscal_year | integer | yes | retrieval filter |
| gics_sector | string | no | analysis |
| sha256 | keyword | yes | incremental re-ingestion |

### 6.2 Redis keys

| Key | Type | TTL | Content |
|---|---|---|---|
| `rl:{ip\|key}:{identity}` | sorted set | 60 s window | request timestamps (sliding window, Lua) |
| `cache:answer:{sha256}` | string (JSON) | 24 h | answer, status, sources, model, route, source_trace_id, cached_at |
| `hist:{key_fingerprint}:{session_id}` | list | 24 h | last 2 × `HISTORY_TURNS` messages |

Cache key material: the normalised question, the physical collection behind `docs`, the Langfuse prompt version
(or "fallback"), and a fingerprint of the generator model and retrieval settings. Only the hash is stored.

### 6.3 Langfuse trace model

- **Trace:** `rag-chat`, with metadata: user_id (`key:<fingerprint>`), session_id, tags, request_id, generator and
  embedding models, environment, release.
- **Spans:**
  1. `guardrail` (type guardrail)
  2. `cache-lookup`
  3. `retrieve` (type retriever): hits, gate score, filter, timings
  4. `route`
  5. `generate-answer` (generation): model, usage, cost, linked prompt version
- **Scores:**
  - Per request: `prompt_injection`, `cache_hit`, `retrieval_top_score`, `routed_small`, `user_feedback`.
  - Eval runs: answer accuracy, faithfulness, numeric match, recall@k.

### 6.4 Files

| Path | Content |
|---|---|
| `data/manifest.json` (tracked) | 84 documents: company, type, period, sector, URL, sha256, pages, questions |
| `evals/datasets/financebench_split.json` | fixed dev/test question IDs |
| `evals/datasets/unanswerable.jsonl` | 30 hand-written unanswerable questions |
| `evals/datasets/qdrant_snapshot.json` | snapshot file, size, sha256, points, Qdrant version, release tag |
| `evals/results/*.json` | every run: metrics, per-item rows, config snapshot |

### 6.5 Configuration

All settings live in `app/core/config.py` and are overridable through `.env` or environment variables. The full
list is in Appendix A.

## 7. Interface design

### 7.1 REST API

| Method and path | Auth | Request | Responses |
|---|---|---|---|
| `POST /v1/chat` | `X-API-Key` | `{question (≤2000 chars), session_id?, user_id?, history?}` | 200 `ChatResponse`; 401; 422; 429; 503 |
| `POST /v1/feedback` | `X-API-Key` | `{trace_id, value: 0\|1, comment?}` | 204; 401; 422; 429 |
| `GET /health` | none | — | 200 (process alive; no dependency calls) |
| `GET /ready` | none | — | 200 / 503 with per-check `{ok, ms, error?}` |
| `GET /metrics` | none (localhost) | — | Prometheus text format |
| `GET /ui` | browser | — | Gradio app |

`ChatResponse` fields:
- `answer` and `status`, which is one of `ok`, `no_context`, `blocked`, `llm_error`, `retrieval_error`, `overloaded`;
- `sources[]` (`doc_name`, `page`, `company`, `score`, `snippet`);
- `model`, `cached`, `trace_id`, `trace_url`, `request_id`, `latency_ms`.

Headers:
- `X-Request-ID`, `X-Trace-Id`, `X-Cache` (HIT / MISS / BYPASS);
- `X-RateLimit-Limit`, `X-RateLimit-Remaining`;
- `Retry-After` on 429 and 503.

Error body: `{"error": {"code", "message", "request_id", "details?"}}`.

### 7.2 External interfaces

| Interface | Protocol | Notes |
|---|---|---|
| Groq | HTTPS, OpenAI chat completions | 30 s timeout; SDK retries; primary → fallback |
| Langfuse | HTTPS (OTel-based SDK) | async export; PII masked; sampling rate configurable |
| Qdrant | HTTP REST with API key | 5 s timeout in the container; behind a breaker |
| Redis | RESP with password | 250 ms timeouts, 0 retries; behind a breaker |
| Hugging Face / GitHub | HTTPS | ingestion and CI only; the API container runs offline |

## 8. Process and workflow design

### 8.1 Request workflow

![Request workflow](diagrams/png/04_request_flow.png)

### 8.2 Ingestion workflow

![Ingestion workflow](diagrams/png/05_ingestion_flow.png)

### 8.3 CI and evaluation workflow

![CI and evaluation](diagrams/png/06_ci_eval_flow.png)

## 9. Reliability design

| Failure | Detection | Behaviour | Recovery |
|---|---|---|---|
| Primary LLM error / quota / timeout | exception from the SDK | fallback model answers (not cached); metric and span warning | automatic per request |
| All LLMs fail | both targets fail | 503 `llm_error`, `Retry-After: 30`; alert after 5 min | automatic when Groq recovers |
| Qdrant down | first transport error (~4 s DNS) | breaker opens: cached answers still served; others get 503 `retrieval_error` in ~10 ms; `/ready` 503 | probe every 1 s closes the breaker |
| Redis down | first error | breaker opens; no cache/history; rate limits open (dev) or 503 (prod); `/ready` reflects it | probe every 1 s |
| Slow or hung Qdrant | 5 s client timeout | as above | as above |
| Model not loaded | warm-up incomplete | `/ready` 503; container unhealthy | finishes warm-up |
| Quota exhaustion during evals | budget pre-flight; circuit breaker | refuse to start (exit 3) or stop and mark invalid (exit 2) | next quota window |
| Too many concurrent generations | all `LLM_MAX_CONCURRENCY` (4) slots busy for 2 s | 503 `overloaded`, `Retry-After: 5`; no LLM call | automatic as slots free up |
| Injection classifier error | exception in the classifier | question served with only the regex guard; `rag_guard_errors_total` counts it | automatic |

Design rules:
- An outage is a 503, never a 200 or an unhandled 500.
- "I don't know" is a successful answer.
- No retries inside the request path beyond the SDK's own; failing fast protects the thread pool.

## 10. Security design

| Concern | Control |
|---|---|
| Secrets | Only in `.env` (git-ignored); `.env.example` placeholders; pre-commit and CI secret scan; git history audited before publishing |
| Network exposure | All ports bound to 127.0.0.1; services talk on the compose network |
| Authentication | API keys, constant-time comparison, fail-closed when unconfigured |
| Abuse | Per-IP limit before auth (slows key guessing), per-key limit, question length limit |
| Prompt injection | Regex guard, then a local DeBERTa-v3 classifier (threshold 0.5, fails open and counted); refusals are 200 `blocked`, never cached |
| Privacy | No question text in logs or metrics; PII masked before traces leave the machine; history namespaced per key |
| Container | Non-root user, offline model loading, no `.env` baked into the image, memory limit |
| Supply chain | Locked dependencies, pinned image tags, CI lock derived from the dev lock |
| Infrastructure credentials | Qdrant API key, Redis password, Grafana admin password from `.env`; Prometheus reads the Qdrant key from a compose secret |

## 11. Observability design

| Layer | Tool | What |
|---|---|---|
| LLM quality | Langfuse | traces with spans, token usage and cost, prompt versions, scores, datasets, experiments, sessions, users |
| System metrics | Prometheus | RED metrics per route; LLM calls, tokens and cost; retrieval stages; gate score; cache; limits; Redis/Qdrant errors; breaker state |
| Dashboards | Grafana | "RAG service" (28 panels), "Infrastructure: Qdrant & Redis" |
| Alerting | Grafana unified alerting | 19 rules (Appendix C), each linked to `docs/runbook.md` |
| Logs | JSON lines | request ID, key fingerprint, status; no question text |

The full metric catalogue is in Appendix B.

## 12. Deployment design

- **Image:** a multi-stage Dockerfile:
  1. dependencies installed with uv (CUDA 13.2 wheels);
  2. models fetched with `snapshot_download`, skipping `.bin` and ONNX files;
  3. a runtime stage with the non-root user, `HF_HUB_OFFLINE=1`, and only `app/` plus `data/manifest.json`.
- **compose:** health-based `depends_on` (Qdrant and Redis healthy before the API); a GPU device request for
  `device_ids ["0"]`; the API's 6 GB memory limit; `QDRANT_TIMEOUT_S=5`.
- **Configuration overlays:** `compose.loadtest.yaml` raises the limits, samples 1% of traces and uses gpt-oss-20b.
- **Re-index:** a new collection version, then an alias switch. **Rollback:** point the alias back.

## 13. Testing and quality design

| Level | What | Where |
|---|---|---|
| Unit | 286 tests: API, security, rate limits, cache, history, retrieval, router, evaluators, guards, breakers, eval statistics, online evaluation, feedback-to-regression, canary, multi-turn eval, logs, metrics, config, containers, CI consistency | `tests/` (no network, fakeredis) |
| Retrieval eval | 9 configs; serving-config gate in CI | `evals/run_retrieval.py`, `eval.yml` |
| Answer eval | judge + numeric + abstention; dev/test; experiments in Langfuse | `evals/run_experiment.py` |
| Safety eval | injection recall, PII recall, false positives on real text | `evals/run_safety.py` |
| Load | Locust 5/20/50 users | `loadtest/` |
| Resilience | failure drills with the probe | `loadtest/probe.py`, results |
| Static | ruff, YAML/JSON checks, actionlint, promtool, compose config | pre-commit, `ci.yml` |
