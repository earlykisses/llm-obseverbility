# CLAUDE.md

Guidance for Claude Code (and other agents) working in this repository. Read it before changing anything.

## What this is

A production-style RAG service over FinanceBench: 84 SEC filings, 28,560 chunks, 150 labeled questions. It runs
on free model APIs (Groq) and is instrumented with Langfuse (LLM quality) and Prometheus + Grafana (system
health). The services run in docker compose, and the API uses GPU 0.

- Measured results and the reasoning behind every decision: `docs/results.md`.
- One section per alert: `docs/runbook.md`.
- Full design: `docs/report/`.

## Hard rules

- **Change nothing without the owner's permission.** Do not change, add or remove anything in the project (code,
  tests, docs, config, data, comments, formatting), not even the smallest bit, unless the owner asked for that exact
  change. If something else looks worth changing, propose it and wait for a yes.
- **Secrets live only in `.env`** (git-ignored). `.env.example` holds placeholders only. Never print, log, echo or
  commit a key. Read keys from `.env` without displaying them. The pre-commit hook `scripts/check_secrets.py` must
  pass; never bypass hooks (`--no-verify`).
- **Bind every port to `127.0.0.1`** in `compose.yaml`. Nothing is exposed beyond the machine.
- **Use free model APIs only** (Groq, optionally Gemini). No OpenAI API key.
- **Ask before anything on GitHub** (push, release, secrets, settings). Commit locally when asked; the owner pushes
  or approves pushes.
- **Do not burn Groq quota casually.** Each model has 8K tokens/min and 200K tokens/day on a rolling 24 h. A dev eval
  needs ~107K tokens of gpt-oss-120b. Evals check the budget themselves (`evals/budget.py`); don't pass
  `--ignore-budget` without a reason. The running API's online eval spends the judge model's pool too (≤ 30 × ~2.35K
  a day): set `ONLINE_EVAL_DAILY_CAP=0` before a test-split eval. The golden-question canary spends ~27K generator
  tokens a day (4 questions every 6 h): set `CANARY_ENABLED=false` then too.
- **Evals never use the fallback model or the response cache.** A mixed-model run is invalid (`*_INVALID.json`).
- **Tune on dev, report on test.** Never reshuffle `evals/datasets/financebench_split.json`.

## Commands (Windows, PowerShell 5.1)

```powershell
.\.venv\Scripts\python.exe -m pytest -q                      # 290 tests, no network or keys needed
.\.venv\Scripts\pre-commit.exe run --all-files               # ruff, YAML/JSON, large files, secret scan
docker compose up -d                                         # qdrant, redis, exporter, prometheus, grafana, loki, alloy, api
docker compose -f compose.yaml -f compose.loadtest.yaml up -d api   # load-test config; revert: docker compose up -d api
python -m app.api                                            # API on the laptop instead of the container
python -m app.ingest.pipeline                                # (re)index; --force, --no-alias
python -m evals.run_retrieval --split dev --only serving     # retrieval eval, no LLM calls
python -m evals.run_experiment --split dev --label <name>    # full eval (Groq tokens; budget pre-flight)
python -m evals.compare <run.json> [<other.json>]            # 95% CIs; paired significance test (no tokens)
python -m evals.coverage <run.json> [--backfill]            # cost per correct answer, gate sweep (no tokens)
python -m evals.audit prepare|score <run.json|labels>        # blind labelling sheet; judge kappa + error taxonomy
python -m evals.rejudge run|compare <labels> --prompt v2     # re-grade the labelled answers with another judge rubric
python -m evals.judge_noise run|compare <run.json> [--shard 1/2]  # same judge, same answers again (judge noise)
python -m evals.run_conversations --mode retrieval|full --label <name>  # multi-turn set (retrieval: no tokens)
python -m app.rag.canary                                     # golden-question canary once (~7K tokens)
python -m evals.feedback queue|add <sheet>|upload            # thumbs-down -> review sheet -> regression set
python -m loadtest.probe                                     # one request per path, use during a failure drill
python -m scripts.lock_ci                                    # after re-locking requirements/dev.txt
python -m scripts.qdrant_snapshot                            # after a re-index (then publish the Release)
powershell -File docs\report\build\build.ps1                 # rebuild report/handover/presentation .docx + .pdf (docx npm package in .cache\node; Word + Edge)
```

Dependencies:
1. Edit `requirements/*.in`.
2. Re-lock: `python -m uv pip compile requirements/dev.in --universal --python-version 3.11 --torch-backend cu132 -o requirements/dev.txt`.
3. Run `python -m scripts.lock_ci`.

Install with `--torch-backend cu132` locally and `cpu` in CI.

## Environment quirks (each one cost time before)

- **The Bash tool is unreliable here.** Use PowerShell. Only 5.1 is available: no `&&`, `?:` or `??`.
- **`Set-Content -Encoding utf8` writes a BOM,** which broke JSON and YAML. Write files with
  `[IO.File]::WriteAllText($p, $text, (New-Object Text.UTF8Encoding($false)))` or the editor tools.
- **Use `127.0.0.1`, not `localhost`.** On Windows, localhost tries IPv6 first, which added ~2 s per Qdrant call.
- **A global `DATA_DIR` env var belongs to another app.** This project reads `RAG_DATA_DIR`.
- **C: is nearly full.** uv, Hugging Face and fastembed caches live in `.cache/` on D: (`app/_env.py`, imported first
  by `app/__init__.py`, also disables HF Xet downloads). Set `$env:UV_CACHE_DIR="$PWD\.cache\uv"` before uv
  installs.
- **RAM is 16 GB.** Keep `PARSE_WORKERS` at 4 or lower; 15 workers crashed ingestion. Stop the api container before
  running heavy CPU jobs.
- **Grafana provisioning expands `$`.** Write `$$` in alert titles and annotations. Reload alerts with
  `POST /api/admin/provisioning/alerting/reload`, and Prometheus with `docker compose kill -s SIGHUP prometheus`
  (its unauthenticated `/-/reload` is off since 2026-12-07).
- **Docker Desktop can hang under memory pressure,** which breaks `host.docker.internal` and the CLI. Restart it,
  with the owner's OK.
- **Evals on the laptop need free memory.** Stop the api container and any other project's servers first: on 2026-12-01 an MLflow UI plus an API (~4.6 GB) made Docker Desktop restart mid-eval. After such a restart a container can be healthy but unreachable from Windows (dead port forward); `docker compose restart <service>` fixes it (runbook).
- **Campus Wi-Fi (kiet.edu) intercepts HTTPS and drops DNS** now and then; LLM calls then fail with `getaddrinfo failed` or `CERTIFICATE_VERIFY_FAILED`. Prefer a stable connection for eval runs.
- **`docker compose up api` also starts `redis` and `qdrant`** (depends_on). For drills that need a dependency
  down, start the api with `--no-deps`.

## Architecture in one screen

```
api (FastAPI, 1 uvicorn worker, GPU 0)
  /v1/chat → limit_ip (Redis Lua sliding window, before auth) → API key → limit_key
           → pipeline.answer: guardrail (regex → DeBERTa) → cache lookup (first turns) → retrieve → gate → [router]
           → LLM (bulkhead: 4 slots, else 503 overloaded) → cache store
           → after the response: online eval (20% of fresh answers, ≤ 30/day, judge in its own trace)
  retrieve: contextualize(question, history) → bge-base embed → dense top-1 gate probe
            → (gate < 0.57: stop) → company/year-filtered search (30) → bge-reranker-v2-m3 → top 4
  LLM: gpt-oss-120b → fallback gpt-oss-20b (Groq, OpenAI-compatible client wrapped by langfuse.openai)
qdrant (alias "docs" → financebench_bge-base-en-v1.5_v1), redis (cache, history, rate limits, online-eval daily cap)
prometheus → grafana (2 dashboards, 19 alert rules as code: SLO burn rates, online groundedness, golden-question canary; latency exemplars link to Langfuse traces); Langfuse Cloud (traces, scores, prompts, datasets)
api JSON log file (LOG_FILE) → alloy (read-only, no Docker socket) → loki (7 d) → grafana; trace_id links to Langfuse
```

Key modules:

| Module | What it does |
|---|---|
| `app/rag/pipeline.py` | Orchestration; one Langfuse trace per question |
| `app/rag/retrieval.py` | `RetrievalConfig`, filters, gate, reranker |
| `app/rag/query_understanding.py` | Rule-based company and year detection; follow-up carry-over |
| `app/rag/llm.py` | Provider targets and fallback |
| `app/rag/online_eval.py` | Online evaluation: samples live answers, judges groundedness/relevance off the request path |
| `app/core/breaker.py` | Circuit breaker with a background probe (Redis, Qdrant) |
| `app/api/health.py` | Warm-up and readiness |

## Conventions

- **Version every result.** Every eval writes `evals/results/<date>_<split>_<label>.json` with a config snapshot,
  and the important ones get a section in `docs/results.md` that says what was measured, what changed and why.
- **Metrics stay low-cardinality:** model ids, stages, outcomes. Never ids, keys or question text, which belong in
  Langfuse with PII masked. Create every known label at 0 in `init_series()`.
- **Outages are 503 + `Retry-After`, never a 200 or an unhandled 500.** Statuses: `llm_error`, `retrieval_error`,
  rate limiter down while fail-closed. "I don't know" and blocked injections are normal 200s.
- **A re-index goes into a new collection version, then the alias switches** (zero downtime, rollback by alias).
  The cache key includes the physical collection, the prompt version and the config fingerprint, so a change never
  serves stale answers.
- **Ruff** is configured in `pyproject.toml` (line length 120). Tests use fakeredis (autouse fixture in
  `tests/conftest.py`) and never call real LLMs or Langfuse.
- **Keep comments and docs about why,** with the measured number that justified the choice.
