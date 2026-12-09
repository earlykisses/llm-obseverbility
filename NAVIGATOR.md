# Project navigator

Use this page to find which file to open. Start from section 1, "I want to…". The other sections map every folder
and every file in the project.

## 1. I want to…

### Run it or show it (one click)

| I want to… | Open |
|---|---|
| Start the whole project and open everything | double-click [start.bat](start.bat) (logic in [scripts/start.ps1](scripts/start.ps1)) |
| Show a live demo in a terminal | double-click [demo.bat](demo.bat); `demo.bat --drill` adds an outage and recovery ([scripts/demo.py](scripts/demo.py)) |
| Know what to say while presenting | [docs/PRESENTATION_SCRIPT.md](docs/PRESENTATION_SCRIPT.md) (also `.docx` / `.pdf`) |
| Stop everything (data kept) | double-click [stop.bat](stop.bat) (`stop.bat -Down` also removes the containers) |

### Understand the project

| I want to… | Open |
|---|---|
| Get the overview and the headline numbers | [README.md](README.md) |
| Read the full story: decisions, problems, fixes, design | [docs/report/PROJECT_REPORT.md](docs/report/PROJECT_REPORT.md) (also `.docx` / `.pdf`) |
| See every measured result, and why each choice was made | [docs/results.md](docs/results.md) |
| Run the project on a new laptop, step by step | [docs/HANDOVER.md](docs/HANDOVER.md) (also `.docx` / `.pdf`) |
| Know the rules before changing anything (secrets, quotas, quirks) | [CLAUDE.md](CLAUDE.md) |
| Know what to do when an alert fires | [docs/runbook.md](docs/runbook.md) |
| Know what the product must do: users, goals, requirements, success metrics | [docs/prd.md](docs/prd.md) |
| See every technology, its version and why it was chosen | [docs/tech_stack.md](docs/tech_stack.md) |
| See how the system fits together: request path, retrieval, ingestion, evals | [docs/architecture.md](docs/architecture.md) |
| See what is stored where: Qdrant, Redis keys, Langfuse, metrics, data files | [docs/database_schema.md](docs/database_schema.md) |
| Call the API: endpoints, fields, statuses, errors, examples | [docs/api_documentation.md](docs/api_documentation.md) |
| Follow what each kind of user does, step by step | [docs/user_flow.md](docs/user_flow.md) |
| See what is done, in progress and still open | [docs/task.md](docs/task.md) |

### Configure and run

| I want to… | Open |
|---|---|
| Set API keys and passwords | `.env` (copy of [.env.example](.env.example); never commit `.env`) |
| Change any setting (models, top_k, thresholds, limits, TTLs) | [app/core/config.py](app/core/config.py) (defaults); override in `.env` |
| Start or stop the services, ports, GPU, memory limits | [compose.yaml](compose.yaml) |
| Run with load-test settings | [compose.loadtest.yaml](compose.loadtest.yaml) |
| Change how the API image is built | [docker/api/Dockerfile](docker/api/Dockerfile) |
| Start the API on the laptop instead of Docker | [app/api/\_\_main\_\_.py](app/api/__main__.py) (`python -m app.api`) |

### Change how answers are produced

| I want to… | Open |
|---|---|
| Follow one question end to end | [app/rag/pipeline.py](app/rag/pipeline.py) (`answer()`) |
| Change retrieval (filters, reranker, gate, top_k) | [app/rag/retrieval.py](app/rag/retrieval.py) |
| Change how company and year are detected, or how follow-ups work | [app/rag/query_understanding.py](app/rag/query_understanding.py) |
| Change the embedding or reranker model, or the GPU/CPU choice | [app/rag/embeddings.py](app/rag/embeddings.py) + `EMBEDDING_MODEL` / `RERANKER_MODEL` |
| Change the LLM, the fallback or timeouts | [app/rag/llm.py](app/rag/llm.py) + `GENERATOR_MODEL` / `FALLBACK_MODEL` |
| Edit the answer prompt | Langfuse → Prompts → `rag-answer`; code fallback in [app/rag/prompts.py](app/rag/prompts.py); seeding and promotion in [scripts/seed_prompts.py](scripts/seed_prompts.py); history and process in [docs/PROMPTS.md](docs/PROMPTS.md) |
| Change the model router rules | [app/rag/router.py](app/rag/router.py) |
| Turn thumbs-down answers into regression tests | [evals/feedback.py](evals/feedback.py) (`queue`, `add`, `upload`); cases in [evals/datasets/regression.jsonl](evals/datasets/) |
| Change online evaluation (sample rate, daily cap, judge prompt) | [app/rag/online_eval.py](app/rag/online_eval.py) + `ONLINE_EVAL_*`; prompt `ONLINE_JUDGE_PROMPT` in [app/rag/prompts.py](app/rag/prompts.py) |
| Change the golden-question canary (questions, interval, on/off) or run it by hand | [app/rag/canary.py](app/rag/canary.py) (`GOLDEN`) + `CANARY_*`; `python -m app.rag.canary` |
| Change the response cache (key, TTL) | [app/rag/cache.py](app/rag/cache.py) |
| Change chat history | [app/rag/history.py](app/rag/history.py) |
| Change the injection guard or PII masking | [app/core/injection.py](app/core/injection.py) (regex, then classifier backends) + `INJECTION_CLASSIFIER`; [app/core/pii.py](app/core/pii.py) (PII masking) |
| Change the LLM concurrency limit | `llm_slot()` in [app/rag/llm.py](app/rag/llm.py) + `LLM_MAX_CONCURRENCY` / `LLM_QUEUE_TIMEOUT_S` |

### Change the API

| I want to… | Open |
|---|---|
| Add or change an endpoint | [app/api/routes.py](app/api/routes.py) + [app/api/schemas.py](app/api/schemas.py) |
| Change API-key auth | [app/api/security.py](app/api/security.py) |
| Change rate limits | [app/api/ratelimit.py](app/api/ratelimit.py) + `RATE_LIMIT_*` settings |
| Change the error format | [app/api/errors.py](app/api/errors.py) |
| Change readiness checks or startup warm-up | [app/api/health.py](app/api/health.py) |
| Change request IDs and request logging | [app/api/middleware.py](app/api/middleware.py), [app/core/logging_setup.py](app/core/logging_setup.py) |
| Change the chat UI | [app/ui/gradio_app.py](app/ui/gradio_app.py) |
| Change what happens when Redis or Qdrant is down | [app/core/breaker.py](app/core/breaker.py), [app/core/redis_client.py](app/core/redis_client.py), [app/rag/vectorstore.py](app/rag/vectorstore.py) |

### Data and index

| I want to… | Open |
|---|---|
| Download FinanceBench, or change the dev/test split | [app/ingest/financebench.py](app/ingest/financebench.py) |
| Change PDF parsing | [app/ingest/pdf_parse.py](app/ingest/pdf_parse.py) |
| Change chunk size or overlap | [app/ingest/chunking.py](app/ingest/chunking.py) + `CHUNK_TOKENS` |
| Re-index (new collection version + alias switch) | [app/ingest/pipeline.py](app/ingest/pipeline.py) |
| Change the Qdrant collection, payload indexes or alias logic | [app/rag/vectorstore.py](app/rag/vectorstore.py) |
| See which filings are indexed (with checksums) | [data/manifest.json](data/manifest.json) |
| Export or restore the index (CI, a new machine) | [scripts/qdrant_snapshot.py](scripts/qdrant_snapshot.py), [scripts/qdrant_restore.py](scripts/qdrant_restore.py), [evals/datasets/qdrant_snapshot.json](evals/datasets/qdrant_snapshot.json) |

### Evaluate and test

| I want to… | Open |
|---|---|
| Run a full answer-quality eval | [evals/run_experiment.py](evals/run_experiment.py) |
| Compare retrieval configs (no LLM calls) | [evals/run_retrieval.py](evals/run_retrieval.py) (add configs to `CONFIGS`) |
| Measure the router, or safety | [evals/run_router.py](evals/run_router.py), [evals/run_safety.py](evals/run_safety.py) |
| Change a metric (accuracy, numeric match, recall) | [evals/evaluators.py](evals/evaluators.py) |
| Check the Groq token budget logic | [evals/budget.py](evals/budget.py) |
| Merge test-split shards | [evals/merge_results.py](evals/merge_results.py) |
| Is a difference between two runs real? 95% CIs and significance | [evals/compare.py](evals/compare.py) (method in [evals/stats.py](evals/stats.py)) |
| Cost per correct answer; relevance-gate sweep | [evals/coverage.py](evals/coverage.py) |
| Check the LLM judge against human labels; why answers fail | [evals/audit.py](evals/audit.py), labelling guide [evals/audits/README.md](evals/audits/README.md) |
| Try another judge rubric on the labelled answers | [evals/rejudge.py](evals/rejudge.py); rubrics in [app/rag/prompts.py](app/rag/prompts.py) (`JUDGE_PROMPTS`) |
| How much does a score move with nothing changed? (judge noise) | [evals/judge_noise.py](evals/judge_noise.py); answer noise: rerun with `evals/run_experiment.py`, then `evals/compare.py` |
| Sync eval datasets to Langfuse | [evals/eval_data.py](evals/eval_data.py) |
| Add an unanswerable question | [evals/datasets/unanswerable.jsonl](evals/datasets/unanswerable.jsonl) |
| See past eval results | [evals/results/](evals/results/) |
| Run or add unit tests | [tests/](tests/) (shared fixtures in [tests/conftest.py](tests/conftest.py)) |
| Load-test, or run a failure drill | [loadtest/locustfile.py](loadtest/locustfile.py), [loadtest/prewarm.py](loadtest/prewarm.py), [loadtest/probe.py](loadtest/probe.py) |

### Monitoring

| I want to… | Open |
|---|---|
| Add or change an app metric | [app/core/metrics.py](app/core/metrics.py) (LLM, retrieval, cache, Redis, Qdrant), [app/api/metrics.py](app/api/metrics.py) (HTTP, answers) |
| Change what Prometheus scrapes | [docker/prometheus/prometheus.yml](docker/prometheus/prometheus.yml) |
| Edit a Grafana dashboard | [docker/grafana/dashboards/](docker/grafana/dashboards/) (`rag-service.json`, `infrastructure.json`) |
| Add or change an alert | [docker/grafana/provisioning/alerting/](docker/grafana/provisioning/alerting/), plus a section in [docs/runbook.md](docs/runbook.md) |
| Search the logs, or change how they are collected | Grafana → Explore → Loki; [docker/alloy/config.alloy](docker/alloy/config.alloy), [docker/loki/config.yaml](docker/loki/config.yaml), `LOG_FILE` in [app/core/logging_setup.py](app/core/logging_setup.py) |
| Test follow-ups, aliases, typos, ambiguous questions | [evals/run_conversations.py](evals/run_conversations.py), set [evals/datasets/conversations.jsonl](evals/datasets/conversations.jsonl) |
| Change Langfuse setup (masking, environment) | [app/core/observability.py](app/core/observability.py) |
| Change LLM prices used for cost | [app/core/pricing.py](app/core/pricing.py), [scripts/register_model_prices.py](scripts/register_model_prices.py) |

### CI, dependencies, code quality

| I want to… | Open |
|---|---|
| Change CI (lint, tests, config checks) | [.github/workflows/ci.yml](.github/workflows/ci.yml) |
| Change the retrieval quality gate | [.github/workflows/eval.yml](.github/workflows/eval.yml) |
| Run the LLM eval from GitHub | [.github/workflows/llm-eval.yml](.github/workflows/llm-eval.yml) |
| Change shared CI steps (install, restore index) | [.github/actions/](.github/actions/) |
| Add or upgrade a dependency | [requirements/](requirements/) `*.in`, then re-lock; CPU lock via [scripts/lock_ci.py](scripts/lock_ci.py) |
| Change lint/format rules | [pyproject.toml](pyproject.toml) |
| Change the commit hooks (secret scan, large files) | [.pre-commit-config.yaml](.pre-commit-config.yaml), [scripts/check_secrets.py](scripts/check_secrets.py) |
| Rebuild the report and its diagrams | [docs/report/build/build.ps1](docs/report/build/build.ps1), [docs/report/diagrams/build_diagrams.py](docs/report/diagrams/build_diagrams.py) |

## 2. Folder map

```
llm-observability/
├── app/                  the service (imported by API, ingestion, evals)
│   ├── api/              FastAPI: routes, auth, rate limits, errors, health, metrics
│   ├── core/             settings, logging, Langfuse, safety, metrics, Redis client, circuit breaker
│   ├── rag/              pipeline, retrieval, query understanding, embeddings, LLM, router, cache, history, Qdrant
│   ├── ingest/           FinanceBench download, PDF parsing, chunking, indexing
│   └── ui/               Gradio chat UI
├── evals/                eval runners, evaluators, datasets, results
├── loadtest/             Locust load test, cache pre-warm, failure-drill probe
├── scripts/              snapshot/restore, prompts, prices, CI lock, secret scanner, benchmarks
├── tests/                290 unit tests (no network)
├── docker/               API Dockerfile, Prometheus config, Grafana dashboards and alerts
├── .github/              CI workflows and shared actions
├── docs/                 results, runbook, handover guide, report (Markdown, Word, PDF)
├── requirements/         dependency inputs (*.in) and locks (dev.txt = CUDA, ci.txt = CPU)
├── data/                 manifest.json tracked; PDFs, parsed text and Qdrant data are git-ignored
├── compose.yaml          all services; compose.loadtest.yaml = load-test overlay
├── start.bat / stop.bat  one-click start (opens UI, Grafana, docs, Langfuse) and stop
├── demo.bat              live terminal demo (scripts/demo.py)
├── README.md             start here
├── NAVIGATOR.md          this file
└── CLAUDE.md             rules for AI coding agents
```

## 3. Every file, one line each

### app/

| File | What it does |
|---|---|
| `app/__init__.py` | imports `_env` first, so cache paths are set before any library loads |
| `app/_env.py` | environment defaults: HF/fastembed caches in `.cache/`, HF Xet off |
| `app/api/__main__.py` | `python -m app.api`: runs uvicorn (1 worker) |
| `app/api/main.py` | builds the FastAPI app: middleware, routes, Gradio at `/ui`, warm-up |
| `app/api/routes.py` | `/v1/chat`, `/v1/feedback`, `/health`, `/ready`, `/metrics` |
| `app/api/schemas.py` | request and response models |
| `app/api/security.py` | API-key check and key fingerprint |
| `app/api/ratelimit.py` | Redis Lua sliding-window limits per IP and per key, and on UI logins |
| `app/api/trace_owner.py` | which API key received which answer, so feedback only rates the caller's own answers |
| `app/api/errors.py` | the single error format |
| `app/api/middleware.py` | request IDs, timing, HTTP metrics |
| `app/api/health.py` | warm-up and readiness checks |
| `app/api/metrics.py` | HTTP and answer metrics, `/metrics` output |
| `app/core/config.py` | every setting, read from `.env` |
| `app/core/logging_setup.py` | JSON logs with request IDs |
| `app/core/observability.py` | Langfuse client with PII masking |
| `app/core/injection.py` | prompt-injection guard: regex, then the classifier (local DeBERTa or Groq); question and client history |
| `app/core/pii.py` | PII masking before traces leave the process (Luhn/Verhoeff checks keep financial tables intact) |
| `app/core/metrics.py` | LLM, retrieval, cache, Redis, Qdrant and breaker metrics |
| `app/core/pricing.py` | Groq prices and cost calculation |
| `app/core/breaker.py` | circuit breaker with a background health probe |
| `app/core/redis_client.py` | Redis client behind the breaker |
| `app/rag/pipeline.py` | the chat pipeline, one Langfuse trace per question |
| `app/rag/retrieval.py` | retrieval config, filters, gate, reranking |
| `app/rag/query_understanding.py` | company and year detection, follow-up carry-over |
| `app/rag/embeddings.py` | embedding and reranker models, GPU/CPU |
| `app/rag/vectorstore.py` | Qdrant access, aliases, Qdrant breaker |
| `app/rag/llm.py` | LLM calls with fallback and metrics |
| `app/rag/router.py` | rule-based model router |
| `app/rag/online_eval.py` | online evaluation: judges a sample of live answers after the response |
| `app/rag/canary.py` | golden-question canary: 4 known questions every 6 h, alerts when a known answer changes |
| `app/rag/numeric.py` | numbers in answers: parsing and 1% matching, shared by `numeric_match` and the canary |
| `app/rag/prompts.py` | prompt from Langfuse, with code fallbacks |
| `app/rag/cache.py` | versioned response cache |
| `app/rag/history.py` | chat history per key and session |
| `app/ingest/financebench.py` | download questions and PDFs, manifest, split |
| `app/ingest/pdf_parse.py` | PDF to page text |
| `app/ingest/chunking.py` | page text to 400-token chunks |
| `app/ingest/pipeline.py` | full ingestion into a new collection version |
| `app/ui/gradio_app.py` | the chat UI |

### evals/, loadtest/, scripts/

| File | What it does |
|---|---|
| `evals/run_experiment.py` | full eval: generate, judge, score; budget, shards, gates |
| `evals/run_retrieval.py` | retrieval-only eval; shards and merge; CI gate |
| `evals/run_router.py` | router coverage and cost |
| `evals/run_safety.py` | injection and PII evaluation |
| `evals/evaluators.py` | all metrics |
| `evals/budget.py` | Groq token budget from Langfuse usage |
| `evals/merge_results.py` | merge eval shards |
| `evals/stats.py`, `evals/compare.py` | confidence intervals, paired bootstrap, exact McNemar; compare two runs |
| `evals/coverage.py` | cost per correct answer; accuracy vs coverage at the relevance gate; backfill of older runs |
| `evals/audit.py`, `evals/audits/` | judge validation (Cohen's kappa) and error taxonomy from a blind labelling sheet; the 2026-12-04 labels |
| `evals/audit_langfuse.py`, `evals/label_sheet.py`, `evals/audit_stats.py` | the audit's parts: reading a run back from Langfuse; the labelling sheet (CSV/XLSX, also used by feedback review); kappa, taxonomy, corrected accuracy |
| `evals/rejudge.py` | re-grades the labelled answers with another judge prompt and compares agreement (rubric v2: no gain, 2026-12-07) |
| `evals/judge_noise.py` | re-grades a run's answers with the same judge and measures how much the grades move (2026-12-09: 38/38 correctness grades unchanged) |
| `evals/run_conversations.py`, `evals/datasets/conversations.jsonl` | multi-turn and robustness eval: 18 conversations, retrieval or full mode |
| `evals/feedback.py` | thumbs-down → review sheet (`evals/feedback/`, git-ignored) → `evals/datasets/regression.jsonl` → regression split |
| `evals/eval_data.py` | eval items; Langfuse dataset upload |
| `evals/datasets/financebench_split.json` | fixed dev/test split |
| `evals/datasets/unanswerable.jsonl` | 30 questions the bot must refuse |
| `evals/datasets/qdrant_snapshot.json` | snapshot metadata for CI |
| `evals/results/*.json` | saved results of every run |
| `loadtest/locustfile.py` | Locust traffic mix |
| `loadtest/prewarm.py` | fills the cache before a load test |
| `loadtest/probe.py` | one request per path, for failure drills |
| `scripts/seed_prompts.py` | create, stage and promote prompts in Langfuse |
| `scripts/register_model_prices.py` | register Groq prices in Langfuse |
| `scripts/qdrant_snapshot.py` | export the index plus metadata |
| `scripts/qdrant_restore.py` | restore the index (verifies sha256) |
| `scripts/lock_ci.py` | write `requirements/ci.txt` from `dev.txt` |
| `scripts/check_secrets.py` | pre-commit secret scanner |
| `scripts/start.ps1`, `scripts/stop.ps1` | the logic behind `start.bat` / `stop.bat` |
| `scripts/demo.py` | the live demo behind `demo.bat` (7 scenes, optional outage drill) |
| `scripts/bench_embeddings.py` | GPU vs CPU embedding benchmark |
| `scripts/compare_parsers.py` | pypdf vs pdfplumber comparison |

### tests/

| File | Covers |
|---|---|
| `tests/conftest.py` | blank keys, test API keys, fresh fakeredis per test |
| `tests/test_api.py` | endpoints, auth, errors, readiness, request IDs |
| `tests/test_redis_features.py` | rate limits, cache, history, Redis down |
| `tests/test_breaker.py` | circuit breaker, Qdrant down → 503 |
| `tests/test_guard_bulkhead.py` | injection classifier (threshold, fail-open), LLM concurrency limit → 503 overloaded |
| `tests/test_rag.py` | pipeline statuses, fallback, answer cleaning |
| `tests/test_retrieval.py` | filters, gate, reranking, follow-ups |
| `tests/test_retrieval_eval.py` | shard merge equals a full run |
| `tests/test_router.py` | router rules |
| `tests/test_feedback.py` | feedback → review queue → regression set: masking, test-split guard, sheet validation |
| `tests/test_online_eval.py` | online evaluation: eligibility, sampling, daily cap, failures, own trace, via the API |
| `tests/test_canary.py` | canary: outcome rules, failure streak, Redis lock, loop resilience, dev-only questions |
| `tests/test_conversations.py` | multi-turn eval: the set, per-turn checks, both run modes |
| `tests/test_logging.py` | JSON log lines and the rotated log file for Loki |
| `tests/test_evaluators.py`, `test_eval_guards.py`, `test_eval_data.py` | metrics, eval safety guards, datasets |
| `tests/test_safety.py` | injection guard, PII masking |
| `tests/test_metrics.py` | metrics recorded and pre-created |
| `tests/test_ingest.py` | chunking and ingestion helpers |
| `tests/test_config.py`, `test_container.py`, `test_ci.py` | settings, compose/Dockerfile, CI consistency |
| `tests/test_embeddings.py` | GPU vs CPU vectors (skipped without a GPU) |

### Infrastructure, CI and docs

| File | What it does |
|---|---|
| `compose.yaml` | Qdrant, Redis, exporter, Prometheus, Grafana, Loki, Alloy, API (all on 127.0.0.1) |
| `docker/loki/config.yaml`, `docker/alloy/config.alloy` | log store (7 days) and the collector that tails the API's log file |
| `compose.loadtest.yaml` | load-test overrides for the API |
| `docker/api/Dockerfile` | API image: CUDA PyTorch, baked models, non-root |
| `docker/prometheus/prometheus.yml` | scrape targets |
| `docker/grafana/provisioning/*` | datasources (Prometheus, Loki), dashboard provider, alert rules |
| `docker/grafana/dashboards/*.json` | the two dashboards |
| `.github/workflows/ci.yml` | lint, tests, config checks |
| `.github/workflows/eval.yml` | retrieval gate (6 shards + merge) |
| `.github/workflows/llm-eval.yml` | manual LLM eval |
| `.github/actions/setup`, `restore-index` | shared CI steps |
| `requirements/*.in` / `*.txt` | dependency inputs and locks |
| `pyproject.toml` | ruff and pytest settings |
| `.pre-commit-config.yaml` | commit hooks |
| `.env.example` | template for `.env` |
| `.dockerignore`, `.gitignore`, `.gitattributes` | what stays out of images and git; line endings |
| `docs/results.md` | every measured result |
| `docs/PROMPTS.md` | prompt version history: texts, changes, reasons, results, rollback |
| `docs/RAG_ARCHITECTURE_OPTIONS.md` | retrieval architecture analysis: bi- vs cross-encoder, dense vs hybrid, production financial RAG, PageIndex, path to ~80% |
| `docs/EVAL_OBSERVABILITY_ROADMAP.md` | 13 proposed eval and observability improvements: what each answers, how it fits the code, pitfalls, token cost |
| `docs/runbook.md` | one section per alert |
| `docs/prd.md`, `tech_stack.md`, `architecture.md` | product requirements; technologies and versions; system design |
| `docs/database_schema.md`, `api_documentation.md` | stored data (Qdrant, Redis, Langfuse, metrics, files); the HTTP API |
| `docs/user_flow.md`, `task.md` | step-by-step flows per user; done, in progress and open tasks |
| `docs/HANDOVER.*` | setup guide for a new owner |
| `docs/report/*` | report, SDD, SSD (Markdown, Word, PDF), diagrams and build scripts |
| `data/manifest.json` | the 84 indexed filings with checksums |
