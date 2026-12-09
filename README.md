# LLM Observability: a measured, production-style RAG service

[![CI](https://github.com/earlykisses/llm-obseverbility/actions/workflows/ci.yml/badge.svg)](https://github.com/earlykisses/llm-obseverbility/actions/workflows/ci.yml)

A question-answering service over 84 SEC filings ([FinanceBench](https://github.com/patronus-ai/financebench)),
built to show how you **evaluate and operate** an LLM system, not just demo one. Every number below comes from a
saved run, with its sample size and a 95% confidence interval.

## Why this exists

Most RAG demos report one accuracy number on a handful of questions. This project treats the RAG pipeline as the
subject of an experiment, and the service around it as something you would have to run in production:

- **Evaluation you can trust:** a held-out test split that was never tuned on, an LLM judge checked against blind
  human labels, confidence intervals, and paired significance tests that say when a change did *not* help.
- **Observability you can act on:** one Langfuse trace per question, an LLM judge that scores a sample of live
  answers for groundedness, Prometheus metrics, SLO burn-rate alerts with a runbook entry each, and Grafana latency
  dots that open the exact Langfuse trace.
- **Reliability you have tested:** rate limits, a response cache, circuit breakers, a concurrency limit, and failure
  drills that turn outages into fast `503 + Retry-After` responses.

It runs on **free model APIs** (Groq, no OpenAI key) and a 6 GB laptop GPU (RTX 4050) for embeddings and reranking.

## Results: held-out test split (2026-12-04)

Production setup: retrieval with company and year filters plus a reranker, prompt v2, and the model router.
Run: `evals/results/2026-12-04_test_v2-final.json`.

| Metric | Result | 95% CI | n |
|---|---|---|---|
| Answer accuracy (LLM judge: 1 / 0.5 / 0) | **54.5%** | 45.5–63.6% | 99 answerable questions |
| Hallucination (answered an unanswerable question) | **0%** | 0–16.1% | 20 unanswerable questions |
| Faithfulness (every figure is in the retrieved context) | **97.4%** | 91.0–99.3% | 77 graded answers |
| False refusals | 21.4% | 14.5–30.5% | 98 |
| Latency p50 / p95 | 2.0 s / 14.7 s | | Groq free tier |
| Cost per correct answer | $0.000795 | | at Groq list prices; actual spend is $0 on the free tier |

What the numbers say:

- **Retrieval is the bottleneck, not the LLM.** 38 of the 53 answers that were not fully correct (72%) happened when
  the gold evidence page never reached the model. When it did reach the model, 78% of graded answers were fully
  correct; when it didn't, 27% were.
- **The judge is validated.** On 76 answers labelled blind by the project owner, Cohen's kappa is 0.72
  (95% CI 0.55–0.87), and its errors cancel: the human-corrected accuracy is the same 54.5%. This is one rater, so
  read it as a self-audit, not inter-rater agreement.
- **Only one change is statistically significant:** the retrieval fix (dev accuracy 22.6% → 50.0%; gold page in
  context 29.4% → 56.9%). The router and prompt v2 are within noise, and this README says so.

Full method, every run and the bugs each test found: [docs/results.md](docs/results.md).

## Engineering results

| Area | Result |
|---|---|
| Retrieval (dev, 51 questions, no LLM calls) | gold page in the LLM's context **29.4% → 56.9%** with company/fiscal-year filters and bge-reranker-v2-m3; hybrid BM25 and a smaller reranker were measured and rejected |
| Model router (dev A/B) | 23.5% of answers go to gpt-oss-20b (−11.8% generator cost); accuracy 50.0% → 49.0%, within noise; p50 latency **14.5 s → 2.1 s** on the free tier |
| Cost and coverage | cost per correct answer tracked per run; the router cuts it 11%; a relevance-gate sweep kept the gate at 0.57 |
| Cache | repeat question 2,335 ms → **20 ms**, 0 LLM tokens |
| Off-topic questions | skip search and rerank below the relevance gate: p50 630 → **88 ms** |
| Load (Locust, laptop) | **0 failures in 9,856 requests**, ~93 req/s at 50 users. The mix (cached, off-topic and injection questions) never calls the LLM, so this measures the service, not Groq |
| Failure drills | Qdrant down: was a 500 after 8.1 s; now cached answers keep serving and the rest get 503 + `Retry-After` in ~10 ms; recovery **0.6 s** |
| Concurrency limit | beyond 4 in-flight generations, a fast 503 `overloaded` instead of a queue |
| Online evaluation | a judge scores 20% of fresh live answers for groundedness and relevance *after* the response is sent (≤ 30/day, ~2.35K judge tokens each); scores on the answer's Langfuse trace, a Grafana row and an alert below 0.85 |
| Monitoring | 19 alert rules as code, each with a runbook entry: SLO burn rates (availability 99%, latency 95% < 8 s), Groq quota forecast, online groundedness, a golden-question canary, dependency and quality signals |
| Golden-question canary | every 6 h the API answers 4 dev questions with known numeric answers (no cache, both router models); 2 wrong runs in a row alert. Catches a model changed behind the same id, a wrong prompt label, a broken re-index. ~27K tokens/day, no judge |
| Multi-turn and robustness | 18 conversations (28 turns): follow-up carry-over 10/10 and topic switches 6/6 understood; found that the small model refuses short questions, two missing aliases, and guesses on questions that name no company |
| Logs | JSON logs → Grafana Alloy (a read-only file, no Docker socket) → Loki; every `trace_id` in a log line links to its Langfuse trace. ~330 MiB RAM |
| PII masking | real filing chunks wrongly altered **4.8% → 0.07%** (Luhn/Verhoeff checksums); 100% recall on the synthetic PII set |
| Prompt-injection guard | regex + local DeBERTa classifier: recall **0% → 36.7%**, precision 100%, 0 of 180 real questions blocked. A partial layer: the LLM has no tools and no secrets in its prompt, which limits what a missed injection can do |
| API image | **14.5 → 11.8 GB** (Triton and unlinked CUDA libraries removed, fp16 weights), outputs unchanged |
| GPU | embedding 211 vs 4.9 chunks/s on CPU (**43x**); CPU and GPU retrieval give identical eval results, so CI runs on CPU |
| CI | lint, secret scan and 290 tests on every push; a retrieval quality gate on a Qdrant snapshot (no LLM calls) |

## Limits

- **Small samples.** 99 answerable and 20 unanswerable test questions: one run's accuracy is ±9 points, so only
  large changes can show up as significant.
- **Runs on one laptop.** There is no public deployment, and the SLOs were measured on local and synthetic traffic.
- **Rule-based query understanding and routing.** Company and year detection use the corpus's company list and
  rules, and the router is rules too. There is no agent loop or LLM tool calling: it is a single-shot RAG pipeline.
- **Licence.** FinanceBench is CC-BY-NC-4.0 (non-commercial; attribution: Patronus AI).

## Quick start (Windows)

- **`start.bat`**: starts Docker if needed, starts all services, waits until healthy, and opens the chat UI,
  Grafana, the API docs and Langfuse (~1 min).
- **`demo.bat`**: live demo in the terminal (add `--drill` for a live outage and recovery).
- **`stop.bat`**: stops everything; data is kept.

First time on a new machine: [Setup](#setup-windows--powershell) below, or the step-by-step
[handover guide](docs/HANDOVER.md).

## Documentation

| Read this | When you want to |
|---|---|
| [Navigator](NAVIGATOR.md) | find which file to open for any task |
| [Measured results](docs/results.md) | see every run, its config and what it decided |
| [Evaluation and observability roadmap](docs/EVAL_OBSERVABILITY_ROADMAP.md) | see the 13 planned improvements; 12 are done |
| [Runbook](docs/runbook.md) | handle a firing alert (one section per alert) |
| [Product requirements](docs/prd.md) | see the users, goals, requirements and success metrics |
| [Tech stack](docs/tech_stack.md) | see every technology, its version and why it was chosen |
| [Architecture](docs/architecture.md) | see how the parts fit: request path, retrieval, ingestion, evaluation |
| [Data stores and schemas](docs/database_schema.md) | see what is stored in Qdrant, Redis, Langfuse, Prometheus and files |
| [API documentation](docs/api_documentation.md) | call the API: endpoints, fields, statuses, errors, examples |
| [User flows](docs/user_flow.md) | follow what each kind of user does, step by step |
| [Tasks](docs/task.md) | see what is done, in progress and still open |
| [Handover guide](docs/HANDOVER.md) | set the project up on a new laptop |
| [Prompt versions](docs/PROMPTS.md) | see every prompt version, what changed, results and rollback |
| [RAG architecture options](docs/RAG_ARCHITECTURE_OPTIONS.md) | compare this design with production financial RAG and vectorless retrieval |
| [Project report, SDD and SSD](docs/report/PROJECT_REPORT.md) ([Word](docs/report/LLM_Observability_Project_Report.docx), [PDF](docs/report/LLM_Observability_Project_Report.pdf)) | read the full design and the reasoning behind it |
| [Presentation script](docs/PRESENTATION_SCRIPT.md) | give the demo talk |
| [CLAUDE.md](CLAUDE.md) | work on the repo with an AI coding agent |

## Architecture

```
                         DOCKER COMPOSE (all ports bound to 127.0.0.1)
client / Gradio UI ──► api :8000 (FastAPI, GPU 0) ── /v1/chat /v1/feedback /health /ready /metrics
                         │  guardrail → cache? → embed (bge-base) → Qdrant search → rerank (bge-m3) → gate → LLM
                         ├──► qdrant :6333   28,560 chunks behind the `docs` alias  (circuit breaker)
                         ├──► redis  :6379   rate limits · response cache · chat history  (circuit breaker)
                         ├──► Groq           gpt-oss-120b → fallback gpt-oss-20b   (judge: qwen3.8-27b)
                         └──► Langfuse Cloud traces · scores · cost · prompt versions · eval experiments
                       prometheus :9090 ── scrapes api, qdrant, redis-exporter ──► grafana :3000 (dashboards, 19 alerts)
                       api log file ── alloy ──► loki :3100 ──► grafana (logs; trace_id → Langfuse)
LAPTOP: ingestion CLI (PDF → chunks → GPU embeddings → new collection version → alias switch)
GITHUB ACTIONS: lint/tests/config · retrieval gate on a Qdrant snapshot · manual LLM eval with token budget
```

Per question, one Langfuse trace: `guardrail → cache-lookup → retrieve → route → generate-answer`. PII is masked
before export. Each trace carries scores for injection, cache hit, retrieval relevance and user feedback.

## Layout

| Path | What |
|---|---|
| `app/api/` | FastAPI service: routes, schemas, API-key auth, rate limits, error format, middleware, metrics, readiness |
| `app/core/` | settings (`.env`), JSON logging, Langfuse + PII masking, guardrails, Redis client, circuit breaker, metrics |
| `app/rag/` | pipeline, query understanding, retrieval + reranker, router, cache, history, LLM clients + fallback, prompts |
| `app/ingest/` | FinanceBench download, page-aware PDF parsing, token chunking, versioned ingestion CLI |
| `app/ui/` | Gradio chat UI (calls the API over HTTP) with 👍/👎 feedback |
| `evals/` | eval datasets, evaluators, experiment runner (budget/shard/circuit-breaker guards), retrieval/router/safety evals, results |
| `loadtest/` | Locust load test, cache pre-warm, failure-drill probe |
| `scripts/` | prompts, model prices, Qdrant snapshot/restore, CI lock, secret scanner, benchmarks |
| `compose.yaml`, `docker/` | services, API image, Prometheus config, Grafana provisioning (datasource, dashboards, alerts) |
| `.github/` | CI, retrieval-eval and LLM-eval workflows + shared setup/restore actions |
| `docs/` | `results.md` (every measured result), `runbook.md` (one section per alert), `HANDOVER.md/.docx/.pdf` (step-by-step setup for a new owner), `report/` (project report + SDD + SSD as Markdown, Word and PDF; rebuilt by `report/build/build.ps1`) |
| `requirements/` | `*.in` = direct deps; `dev.txt` = cross-platform lock (CUDA torch), `ci.txt` = same pins for Linux CPU |

## Setup (Windows / PowerShell)

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install uv
$env:UV_CACHE_DIR = "$PWD\.cache\uv"         # keep the ~3 GB download cache off a full C: drive
.\.venv\Scripts\python.exe -m uv pip install -r requirements/dev.txt --torch-backend cu132
.\.venv\Scripts\pre-commit.exe install      # ruff + secret scanner on every commit
copy .env.example .env                       # fill in keys; generate random infra passwords
```

`--torch-backend cu132` installs PyTorch built for CUDA 13.2 (the driver supports up to 13.3). Without a GPU,
use `--torch-backend cpu`: everything still runs, embeddings just run on the CPU.
Hugging Face and fastembed caches live in `.cache/` inside the project (set in `app/core/config.py`).

Free keys: Langfuse Cloud (Settings → API Keys, needs the models permission for cost tracking) and Groq.
Gemini is optional.

## Infrastructure

```powershell
docker compose up -d          # api (GPU) + qdrant, redis, redis-exporter, prometheus, grafana, loki, alloy
docker compose ps             # all should be healthy; the api needs ~1-2 min to load its models
```

### The API container (`docker/api/Dockerfile`)
- **Two stages on `python:3.11-slim`.** The cu132 PyTorch wheels bring the CUDA libraries; the host driver (≤ CUDA 13.3
  here) reaches the container through Docker's GPU support. Compose reserves GPU `0` and caps memory at 6 GB.
- **Models are baked in.** bge-base-en-v1.5 and bge-reranker-v2-m3 are downloaded at build time, and Hugging Face
  runs **offline** at runtime, so a restart never depends on the internet or the Hub.
- **Non-root** user `app`. The health check uses `/ready`, so "healthy" means models are loaded and Qdrant is
  reachable.
- **Minimal contents:** only `app/`, `data/manifest.json` (company names for query understanding) and the serving
  lock file (`requirements/base.txt`). `.env`, data and tests never enter the build context (`.dockerignore`), and
  `tests/test_container.py` guards all of this.
- **Configuration:** the same `.env` as the laptop, with in-network addresses overriding it: `http://qdrant:6333`,
  `redis://redis:6379/0`. Prometheus scrapes `api:8000` inside the compose network.
- **Ingestion stays on the laptop GPU** (`python -m app.ingest.pipeline` with `QDRANT_URL=http://127.0.0.1:6333`);
  the container only serves.

To run the API on the laptop instead (e.g. while developing): `docker compose stop api`, then `python -m app.api`.
Point the Prometheus `api` target at `host.docker.internal:8000` if you want it scraped.

| UI | URL | Login |
|---|---|---|
| Grafana | http://127.0.0.1:3000 | `GRAFANA_ADMIN_USER` / `GRAFANA_ADMIN_PASSWORD` from `.env` |
| Prometheus | http://127.0.0.1:9090 | none (local only) |
| Loki | http://127.0.0.1:3100 (query it in Grafana → Explore, datasource Loki) | none (local only) |
| Qdrant dashboard | http://127.0.0.1:6333/dashboard | `QDRANT_API_KEY` |

Grafana content is code: edit `docker/grafana/dashboards/*.json` or `docker/grafana/provisioning/alerting/*.yaml`.
Dashboards reload on their own. For alert rules, call Grafana's reload API (no container restart needed):

```powershell
curl.exe -X POST -u admin:<GRAFANA_ADMIN_PASSWORD> http://127.0.0.1:3000/api/admin/provisioning/alerting/reload
docker compose kill -s SIGHUP prometheus             # Prometheus, after editing docker/prometheus/prometheus.yml
```

### Monitoring: who answers what

| Question | Where |
|---|---|
| Is the system healthy right now? Errors, latency, SLO error budgets, which model, cost per hour, Groq quota, cache, rate limits | Grafana → **RAG service** (28 panels) |
| Is the infrastructure healthy? Qdrant, Redis | Grafana → **Infrastructure: Qdrant & Redis** |
| Why was *this* answer wrong or slow? | Langfuse trace: guardrail → cache → retrieve (filters, scores) → route → generation |
| What exactly happened (exception, retry, failed check)? | Grafana → Explore → Loki: `{service="rag-api"} \| json \| request_id="<X-Request-ID>"`; RAG service → "Logs" row |
| Did a change make answers better? | Langfuse experiments + `evals/results/` |
| Are live answers getting worse? | Grafana → **RAG service** → "Answer quality in production" row (online judge, 👍/👎 trend); Langfuse scores `online_groundedness` / `online_relevance` / `user_feedback` |

App metrics (`GET /metrics`, scraped every 10 s), all low-cardinality:

| Area | Metrics |
|---|---|
| HTTP | `http_requests_total`, `http_request_duration_seconds`, `http_requests_in_progress` (by route template, method, status) |
| Answers | `rag_answers_total{status}`, `rag_abstentions_total{source}`, `rag_route_total` |
| LLM | `llm_requests_total`, `llm_request_duration_seconds`, `llm_tokens_total{kind}`, `llm_cost_usd_total`, `llm_fallbacks_total` |
| Retrieval | `rag_retrieval_stage_seconds{stage}`, `rag_retrieval_gate_score` |
| Cache, limits, Redis | `rag_cache_requests_total`, `rate_limited_total`, `rate_limit_bypassed_total`, `rag_redis_errors_total` |

Cost uses the same price table as Langfuse (`app/core/pricing.py`), so the two cannot disagree.

**Alert rules (19)**, each with a section in [docs/runbook.md](docs/runbook.md):

| Group | Rules |
|---|---|
| Infrastructure | scrape target down, Redis down, Redis memory > 90% |
| SLOs (30 days) | availability 99% and latency 95% within 8 s, each with a fast (14.4x over 1 h) and a slow (6x over 6 h) burn-rate alert |
| Availability | every LLM unavailable, API can't reach Redis, dependency circuit breaker open |
| LLM & cost | fallback share > 20%, Groq daily quota > 80%, quota runs out within 2 h (forecast), spend > $0.50/h |
| Quality signals | online groundedness of live answers < 0.85 (6 h), golden-question canary answer wrong 2 runs in a row, canary not running (13 h), cache hit ratio < 5% under traffic, questions drifting off the corpus |

Rules that need traffic report "no data → OK" when idle, so a quiet laptop never alerts.

Use `127.0.0.1`, not `localhost`, in `QDRANT_URL`: on Windows `localhost` tries IPv6 first and every Qdrant call
waited ~2 s (measured 2,064 ms vs 14 ms per request).

GPU in Docker works (checked with `nvidia/cuda:13.3.1-base-ubuntu24.04`). The current driver (610.74) supports
**CUDA ≤ 13.3**, so CUDA images and PyTorch builds must not target anything newer.

## Data: FinanceBench

```powershell
python -m app.ingest.financebench         # 150 questions (HF datasets) + the 84 PDFs they cite (GitHub)
python -m app.ingest.pipeline             # parse -> chunk -> embed on cuda:0 -> Qdrant, switch the `docs` alias
python -m scripts.qdrant_snapshot         # data/snapshots/*.snapshot, restored by CI in Phase 11
```

FinanceBench is CC-BY-NC-4.0 (non-commercial; attribution: Patronus AI). PDFs and questions are git-ignored;
`data/manifest.json` (checksums, metadata) and `evals/datasets/financebench_split.json` (51 dev / 99 test,
stratified by question type) are tracked. Tune on dev, report on test.

How it works:
- **Download:** checksummed and incremental. A re-run skips unchanged files.
- **Parsing:** pypdf, page by page. pypdf was chosen over pdfplumber with `scripts/compare_parsers.py` on the dev
  gold pages: same word recall, closer word order (0.957 vs 0.948), 2.3x faster.
- **Chunking:** 400 model tokens, line-aware, never across pages (so every chunk cites one page).
- **Vectors:** bge-base (768 dims) on the GPU in fp16, plus BM25 sparse vectors.
- **Collections:** versioned (`financebench_bge-base-en-v1.5_v1`) behind the alias `docs`, so a re-index switches
  over atomically.

| Measured (2026-11-28, RTX 4050 Laptop, 6 GB) | |
|---|---|
| Corpus | 84 filings, 32 companies, 166 MB PDF, **12,013 pages → 28,560 chunks** |
| Full ingestion | 211 s (incremental re-run: 21 s, 84/84 skipped) |
| Embedding throughput | GPU fp16 **211 chunks/s** vs CPU fp32 4.9 → **43x**; 693 MB peak VRAM |
| Query embedding | 10.6 ms GPU vs 25.2 ms CPU (p50) |
| GPU vs CPU vectors | min cosine 0.99954 (CPU queries work against the GPU-built index) |
| Qdrant | 219 MB on disk, snapshot 216 MB |
| Dense-only retrieval, dev split (51 q) | gold page recall @5 **35.3%**, @10 49.0%, @20 62.7%; gold document @5 82.4% |

These dense-only numbers were the baseline for Phase 5. Company/year filters and the reranker raised gold page
recall to 56.9% in the LLM's context (see [Retrieval](#retrieval)).

`DATA_DIR` is deliberately **not** read: another app on this machine sets it globally. Use `RAG_DATA_DIR` to move the
data folder.

## Retrieval

`question → company + fiscal-year detection → dense search (bge-base, cuda:0) filtered to that company's filing for
that year (falls back to company-only) → top 30 → bge-reranker-v2-m3 cross-encoder (cuda:0, fp16) → top 4 to the LLM`

Every switch lives in `.env` / `app/core/config.py` (`RETRIEVAL_COMPANY_FILTER`, `RETRIEVAL_YEAR_FILTER`,
`RETRIEVAL_HYBRID`, `RERANKER_MODEL`, `RETRIEVAL_CANDIDATES`, `TOP_K`), and each was chosen by measurement:

```powershell
python -m evals.run_retrieval --split dev     # retrieval-only experiments: no LLM calls, no Groq tokens
```

On dev, the gold page reaches the LLM's context for **56.9%** of questions, up from 29.4% with plain dense search
(table and reasoning in [docs/results.md](docs/results.md)). Hybrid BM25 and bge-reranker-base were tested and made
it worse, so they are off. The reranker costs ~580 ms and ~1.1 GB VRAM; set `RERANKER_MODEL=` to turn it off.

### Redis: rate limits, response cache, chat history

| Feature | Behaviour | Redis down |
|---|---|---|
| Rate limits | Sliding window via a Lua script (atomic). Per API key on `/v1/chat` (`RATE_LIMIT_KEY_PER_MIN`, 20), per IP on `/v1/*` *before* auth (`RATE_LIMIT_IP_PER_MIN`, 60), so key guessing is throttled. 429 + `Retry-After`; `X-RateLimit-*` headers. | `RATE_LIMIT_FAIL_MODE`: `open` (default outside production) serves and counts `rate_limit_bypassed_total`; `closed` (production default) returns 503 and makes Redis a `/ready` dependency. |
| Response cache | First turns only. Key = hash of (normalized question, collection behind the `docs` alias, Langfuse prompt version, model/retrieval fingerprint), so re-indexing, a prompt promotion or a config change can never serve a stale answer. Stores the question hash only, never the text. Fallback answers and blocked questions are not cached; evals never use the cache. `X-Cache: HIT/MISS/BYPASS`; a `cache-lookup` step and `cache_hit` score in the trace. | miss: answered normally |
| Chat history | Per (API-key fingerprint, session_id), last `2 x HISTORY_TURNS` messages, 24 h TTL. Clients send only `session_id`; the API is stateless. Follow-ups that name no company inherit the previous turn's company and years for retrieval ("And how did that compare to FY2018?"). | answered without history |

Redis and Qdrant sit behind a circuit breaker (`app/core/breaker.py`). After the first failed call, requests skip the
dependency instantly, and a background probe closes the breaker within about 1 s of recovery. This matters because
a stopped compose service makes every DNS lookup take ~4 s to fail (`rag_dependency_breaker_open`, `/ready`).
With Qdrant down, cached answers still work and uncached questions get 503 + `Retry-After: 10`.

### Model router (`ROUTER_ENABLED`, on by default)

Plain lookups go to `ROUTER_SIMPLE_MODEL` (gpt-oss-20b, half the price per token and a separate daily quota pool).
Questions with calculation, comparison or judgment signals, several years or companies, or more than 40 words go to
`GENERATOR_MODEL`. Rules only: instant, free and explainable. Each decision is a `route` step in the trace (tier,
model, reasons) with a `routed_small` score, and is counted in `rag_route_total{tier,model}`. A routed request falls
back to the other model. On dev it would route 23.5% of questions to the small model, saving ~12% of generator cost
(`python -m evals.run_router`). The dev A/B (2026-12-02) kept accuracy within the 2-point bar (49.0% vs 50.0%), so it is on.

## Run

```powershell
python -m scripts.seed_prompts            # RAG prompt -> Langfuse Prompt Management (once)
python -m scripts.register_model_prices   # Groq prices -> Langfuse cost tracking (once)
python -m app.api                         # API on http://127.0.0.1:8000 · UI /ui · docs /docs
```

### API

| Endpoint | Auth | Purpose |
|---|---|---|
| `POST /v1/chat` | `X-API-Key` | `{question, session_id?, user_id?, history?}` → answer, status, sources (1-based pages), trace link |
| `POST /v1/feedback` | `X-API-Key` | `{trace_id, value: 0/1, comment?}` → 204, scores the trace in Langfuse |
| `GET /health` | none | liveness: process is up (never touches dependencies) |
| `GET /ready` | none | readiness: Qdrant has points, model loaded on its device, LLM key set; 503 otherwise |
| `GET /metrics` | none | Prometheus: requests, latency histogram and in-flight requests by route template, plus answers by status |

```powershell
$key = (Select-String .env -Pattern '^API_KEYS=([^,]+)').Matches[0].Groups[1].Value
Invoke-RestMethod http://127.0.0.1:8000/v1/chat -Method Post -Headers @{"X-API-Key"=$key} -ContentType application/json -Body '{"question":"What was Nike''s total current assets at the end of FY2019?"}'
```

Behaviour worth knowing:
- **Request IDs:** every response carries `X-Request-ID`. A client-supplied one is accepted if it is safe. The same id
  is in the JSON logs and in the Langfuse trace metadata; `/v1/chat` also returns `X-Trace-Id`.
- **Errors:** they share one shape: `{"error": {"code", "message", "request_id", "details"}}`. Validation errors never
  echo submitted values, and 500s never leak internals.
- **Outages:** when every LLM provider fails (`llm_error`, `Retry-After: 30`) or Qdrant is down (`retrieval_error`,
  `Retry-After: 10`), `/v1/chat` returns **503**, not a 200. "I don't know" and blocked injections are normal 200s.
- **Auth:** it fails closed. With no `API_KEYS` configured, `/v1/*` answers 503. Keys are compared in constant time,
  and logs show only an 8-character fingerprint.
- **Chat UI login:** `/ui` calls the API with the server's key, so it needs `UI_USERNAME` / `UI_PASSWORD` from `.env`.
  Without a password the UI is disabled (503). Login attempts are limited to 10 a minute per IP.
- **Feedback and user ids:** `/v1/feedback` only accepts the caller's own answers (404 otherwise), and a client's
  `user_id` is stored under its key (`key:<fingerprint>:<user_id>`), so it can't pose as an internal user.
- **`/ready`:** with `APP_ENV=production` it reports only which checks pass; the error detail goes to the logs.
- **Client-sent history:** every message (user and assistant) goes through the injection guard, and the total is
  capped at 16,000 characters (`MAX_HISTORY_CHARS`). History kept by the server per `session_id` was checked when
  each question was asked.
- **Warm-up:** the embedding model is loaded onto the GPU at startup (~23 s), not on the first request.
  `/ready` stays 503 until it is done.
- **Logs:** JSON lines with metadata only. Question text is never logged.
- **Threading:** one uvicorn worker, so one model copy in VRAM. Blocking work runs in FastAPI's thread pool.

## Evaluate

```powershell
python -m evals.eval_data --upload                                    # sync financebench-dev / -test to Langfuse
python -m evals.run_experiment --split dev  --label <version>         # tune on dev
python -m evals.run_experiment --split test --label <version>         # report on test (held out)
python -m evals.run_experiment --split dev --limit 5 --no-judge       # quick smoke run
python -m evals.run_safety --label <version>                          # injection + PII masking, no LLM calls
python -m evals.run_conversations --mode retrieval --label <version>  # multi-turn set, no LLM calls (--mode full: answers)
python -m evals.feedback queue                                        # 👎 answers -> review sheet (no LLM calls)
python -m evals.feedback add evals\feedback\<date>_review.csv         # reviewed cases -> regression set
python -m evals.run_experiment --split regression --label <version>   # run the regression set (next to dev)
```

| Dataset | dev | test |
|---|---|---|
| FinanceBench (answerable, gold page + reference answer) | 51 | 99 |
| Unanswerable (`evals/datasets/unanswerable.jsonl`): company not in corpus, year before any filing, info no filing has | 10 | 20 |

A third split, `regression`, grows from users' thumbs-down answers after a person reviews each one and writes its
gold answer (`evals/feedback.py`, `evals/datasets/regression.jsonl`). It is reported apart from dev so that dev
numbers stay comparable over time, and held-out test questions can never enter it.

| Metric | Meaning |
|---|---|
| `answer_accuracy` | LLM judge vs reference answer: 1 / 0.5 / 0, abstentions count as 0 |
| `numeric_accuracy` | reference is a number: answer contains it within 1% (unit/scale aware, ignores years and `[n]`) |
| `faithfulness` | LLM judge: every figure in the answer is in the retrieved context |
| `hallucination_rate` | unanswerable questions that got an answer instead of "I don't know" |
| `false_refusal_rate` | answerable questions the bot refused |
| `page_recall@k`, `doc_recall@5`, `mrr@10` | gold evidence page / document in the top-k retrieved chunks |
| `latency_p50_s`, `latency_p95_s` | end-to-end answer time |

Each run is a Langfuse experiment (compare versions side by side) and a JSON file in `evals/results/` with the
config snapshot. `--fail-under metric=value` / `--fail-over metric=value` turn it into a CI gate (Phase 11).
The judge is `qwen/qwen3.8-27b`, a different model family from the generator, to avoid self-grading.
Results so far: [docs/results.md](docs/results.md).

**Groq free tier: 200K tokens/day per model.** A full test run (~208K generator tokens) does not fit in one day,
so run it in shards and merge:

```powershell
python -m evals.run_experiment --split test --label v0-baseline --shard 1/2   # day 1 (~105K tokens)
python -m evals.run_experiment --split test --label v0-baseline --shard 2/2   # next quota window
python -m evals.merge_results (Get-ChildItem evals\results\*_test_v0-baseline_shard*of2.json)
```

Safeguards (all in `evals/run_experiment.py`):
- **Pre-flight budget check:** a run that would exceed the daily token budget refuses to start (exit 3).
- **No fallback during evals:** a quota error fails loudly instead of letting another model answer.
- **Circuit breaker:** after 3 consecutive LLM failures the remaining items are skipped.
- **Invalid runs are marked:** a run with errors or mixed models is saved as `*_INVALID.json` (exit 2).
- **Per-item scores** are stored in every results file, so shards merge exactly.

## Load and failure tests

```powershell
docker compose -f compose.yaml -f compose.loadtest.yaml up -d api   # high rate limits, 1% tracing, gpt-oss-20b
python -m loadtest.prewarm                                          # cache the popular questions (8 LLM calls)
locust -f loadtest/locustfile.py --headless -u 20 -r 20 -t 60s --host http://127.0.0.1:8000
python -m loadtest.probe                                            # one request per path: use during a drill
docker compose up -d api                                            # back to the normal config
```

The Locust mix is cached questions, off-topic questions and injection attempts. None of them call the LLM, so
the numbers measure this service, not Groq's free tier. On the laptop: **0 failures in 9,856 requests, ~93 req/s
at 50 users, p95 36 ms for cache hits at 20 users.** The drills (Redis, Qdrant, invalid Groq key) and what they
fixed are in [docs/results.md](docs/results.md#load-and-failure-tests-phase-10-loadtest-evalsresults2026-11-28_loadtestjson).

## Quality checks

```powershell
pytest -q                                  # no network, no keys needed
.\.venv\Scripts\pre-commit.exe run --all-files
```

Updating dependencies: edit `requirements/*.in` (`base` → `ingest` → `dev`), then for each:
`python -m uv pip compile requirements/dev.in --universal --python-version 3.11 --torch-backend cu132 -o requirements/dev.txt`,
and finally `python -m scripts.lock_ci`. That writes `requirements/ci.txt` with the same pins for the Linux runner
and CPU torch; `tests/test_ci.py` fails if the two drift apart.

## CI (GitHub Actions)

| Workflow | Trigger | What it checks | Cost |
|---|---|---|---|
| `ci.yml` | every push to `main`, every PR | pre-commit (ruff, secret scan, YAML/JSON), unit tests on CPU torch, `docker compose config`, `promtool check config` | free, ~5 min |
| `eval.yml` | PRs touching retrieval, ingestion, evals, deps; manual | **retrieval gate** on the dev split with the serving config (incl. the m3 reranker, on CPU): gold page in the LLM's context, top-10, right filing; 6 parallel shards + a merge job | free: no LLM calls, no secrets |
| `llm-eval.yml` | manual only | end-to-end answers + LLM judge, with `--fail-under/--fail-over` gates | Groq tokens; the budget pre-flight refuses runs that don't fit the daily quota |

The index is never rebuilt in CI:
- `python -m scripts.qdrant_snapshot` exports the serving collection (216 MB, 28,560 points) and records its
  sha256 in `evals/datasets/qdrant_snapshot.json`. The file is published as a GitHub Release asset named in that
  JSON.
- The workflows download it (cached by sha256) and restore it into a Qdrant service container of the same version
  (`scripts/qdrant_restore.py` verifies the size, hash and point count).
- Only the 51 dev questions are embedded and reranked, on CPU.

The GPU image is not built in CI: at 11.8 GB it doesn't fit a hosted runner's disk, and runners have no GPU.

After a re-index, re-run `scripts.qdrant_snapshot`, publish the new file under the new tag, and commit the
JSON. `tests/test_ci.py` checks that the JSON matches the serving collection and that the Qdrant versions in
compose and in the workflows agree.

## What to look at in Langfuse

- **Tracing / Sessions / Users**: per-question steps, whole conversations, cost per user.
- **Scores**: `user_feedback`, `online_groundedness` / `online_relevance` (the online judge's verdict, with its
  reason), `retrieval_top_score`, `prompt_injection`, eval metrics. Filter user `online-eval` for the judge's own traces.
- **Prompts**: edit `rag-answer`, move the `production` label, compare versions by score.
- **Datasets → Runs**: experiment runs side by side.
- **Settings → Models**: Groq prices incl. output-rate reasoning tokens and 50%-off cached input.

## Roadmap

| Phase | Scope | Status |
|---|---|---|
| 0 | repo hygiene, layout, locked deps, ruff, pre-commit, secret scanning | done |
| 1 | compose: Qdrant, Redis, Prometheus, Grafana (dashboards + alerts as code) | done |
| 2 | FinanceBench download (HF `datasets` + GitHub PDFs), page-aware parsing, GPU embeddings | done |
| 3 | unanswerable set, retrieval + numeric evaluators, safety eval, v0 baseline | done |
| 4 | FastAPI service (`/v1/chat`, `/v1/feedback`, `/health`, `/ready`, `/metrics`) | done |
| 5 | company/year filters + m3 reranker shipped (hybrid, base reranker measured and rejected); prompt v2 promoted (fixes the out-of-corpus case, accuracy within noise) | done |
| 6 | rule-based model router + per-route metrics and eval support; switched on after the dev A/B | done |
| 7 | Redis: sliding-window rate limits (fail open/closed), versioned response cache, server-side history | done |
| 8 | app metrics (LLM tokens/cost/fallbacks, retrieval, cache, limits), RAG service dashboard, 9 app alert rules, runbook; alerts drilled live | done |
| 9 | API container: CUDA PyTorch, baked models, offline Hub, non-root, GPU 0 in compose, in-network scraping | done |
| 10 | Locust load test (0 failures, ~93 req/s), Redis/Qdrant/LLM-key failure drills, circuit breakers, Qdrant outage = 503 | done |
| 11 | GitHub Actions: lint/tests/config on every push and PR, retrieval gate from a Qdrant snapshot (no LLM), manual LLM eval with budget pre-flight | done |
| 12 | results write-up, then the held-out test run (2026-12-04): 54.5% answer accuracy, 0% hallucination | done |
| 13 | DeBERTa injection classifier (vs Prompt Guard 2, measured), LLM concurrency limit (503 overloaded), image 14.5 → 11.8 GB | done |
| 14 | evaluation and observability roadmap: confidence intervals and significance tests, cost per correct answer, judge audit and error taxonomy, quota forecast, SLO burn-rate alerts, metric-to-trace links, online evaluation of live answers, thumbs-down feedback becomes regression tests, golden-question canary, multi-turn and robustness set, logs in Loki, noise floor ([all 13 items](docs/EVAL_OBSERVABILITY_ROADMAP.md)) | done |
| next | the remaining roadmap items (the judge rubric fix was tried on 2026-12-07 and kept at v1: no gain; item 8 done the same day); accuracy round 2 (12 costed improvements, report §11.1) is optional | planned |
