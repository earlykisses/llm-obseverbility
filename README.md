# LLM Observability: Production-style RAG Service

A RAG service on **free** model APIs (Groq; **no OpenAI key**), instrumented end to end:
**Langfuse Cloud** for LLM quality (traces, cost, prompts, evals) and **Prometheus + Grafana** for system health.
Target corpus: FinanceBench (84 SEC filings, 150 human-labeled questions). Embeddings run locally on the GPU.

> Status: Phases 0–1 done (repo foundations + infrastructure). Next: Phase 2, FinanceBench ingestion.
> FastAPI arrives in Phase 4, Redis-backed features in Phase 7. See "Roadmap" below.

## Architecture

```
LAPTOP (RTX 4050)                      DOCKER COMPOSE (all ports bound to 127.0.0.1)
ingestion CLI ── vectors ─────────►    qdrant :6333 (API key)      ◄── retrieve ── app (Gradio now, FastAPI in Phase 4)
                                       redis  :6379 (password)     ◄── cache / rate limit / history (Phase 7)
                                       prometheus :9090 ── scrapes qdrant, redis-exporter (+ api in Phase 4)
                                       grafana :3000   ── dashboards + alert rules, provisioned from git
app ── traces, scores, cost ──► Langfuse Cloud ◄── eval experiments (CI quality gate)
```

Per question, one Langfuse trace: `guardrail → retrieve → generate-answer` (gpt-oss-120b on Groq, qwen3 fallback),
with PII masked before export and scores for injection, retrieval relevance and user feedback.

## Layout

| Path | What |
|---|---|
| `app/core/` | settings (`.env`), Langfuse client + PII masking, guardrails |
| `app/rag/` | pipeline, LLM clients + fallback, prompts, embeddings + Qdrant |
| `app/ingest/` | loaders, chunking, ingestion CLI |
| `app/ui/` | Gradio chat UI with 👍/👎 feedback |
| `evals/` | golden set, evaluators, Langfuse experiments + CI gate |
| `scripts/` | seed prompts, register model prices, secret scanner |
| `compose.yaml`, `docker/` | infrastructure, Prometheus config, Grafana provisioning (datasource, dashboards, alerts) |
| `requirements/` | `*.in` = direct deps, `*.txt` = cross-platform lock files (uv) |

## Setup (Windows / PowerShell)

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements/dev.txt
.\.venv\Scripts\pre-commit.exe install      # ruff + secret scanner on every commit
copy .env.example .env                       # fill in keys; generate random infra passwords
```

Free keys: Langfuse Cloud (Settings → API Keys, needs the models permission for cost tracking) and Groq.
Gemini is optional.

## Infrastructure

```powershell
docker compose up -d          # qdrant, redis, redis-exporter, prometheus, grafana
docker compose ps             # all should be healthy
```

| UI | URL | Login |
|---|---|---|
| Grafana | http://127.0.0.1:3000 | `GRAFANA_ADMIN_USER` / `GRAFANA_ADMIN_PASSWORD` from `.env` |
| Prometheus | http://127.0.0.1:9090 | none (local only) |
| Qdrant dashboard | http://127.0.0.1:6333/dashboard | `QDRANT_API_KEY` |

Grafana content is code: edit `docker/grafana/dashboards/*.json` and `docker/grafana/provisioning/alerting/*.yaml`,
then `docker compose restart grafana`. Alert rules (Alerting → Alert rules): scrape target down, Redis down,
Redis memory > 90%.

Use `127.0.0.1`, not `localhost`, in `QDRANT_URL`: on Windows `localhost` tries IPv6 first and every Qdrant call
waited ~2 s (measured 2,064 ms vs 14 ms per request).

GPU in Docker works (checked with `nvidia/cuda:13.3.1-base-ubuntu24.04`). The current driver (610.74) supports
**CUDA ≤ 13.3**, so CUDA images and PyTorch builds must not target anything newer.

## Run

```powershell
python -m app.ingest.pipeline --reset     # index data/docs into Qdrant
python -m scripts.seed_prompts            # RAG prompt -> Langfuse Prompt Management (once)
python -m scripts.register_model_prices   # Groq prices -> Langfuse cost tracking (once)
python -m app.ui.gradio_app               # http://127.0.0.1:7860
```

## Evaluate

```powershell
python -m evals.run_experiment --local    # golden.jsonl from disk
python -m evals.upload_dataset            # push golden set to a Langfuse Dataset, then:
python -m evals.run_experiment            # run against it (compare runs in Langfuse)
```

Exits with code 1 if a metric average falls below `THRESHOLDS` in `evals/run_experiment.py`. Keep `--concurrency`
low on free tiers, or use `--no-judge`.

## Quality checks

```powershell
pytest -q                                  # no network, no keys needed
.\.venv\Scripts\pre-commit.exe run --all-files
```

Updating dependencies: edit `requirements/*.in`, then
`python -m uv pip compile requirements/dev.in --universal --python-version 3.11 -o requirements/dev.txt`
(same for `base`).

## What to look at in Langfuse

- **Tracing / Sessions / Users**: per-question steps, whole conversations, cost per user.
- **Scores**: `user_feedback`, `retrieval_top_score`, `prompt_injection`, eval metrics.
- **Prompts**: edit `rag-answer`, move the `production` label, compare versions by score.
- **Datasets → Runs**: experiment runs side by side.
- **Settings → Models**: Groq prices incl. output-rate reasoning tokens and 50%-off cached input.

## Roadmap

| Phase | Scope | Status |
|---|---|---|
| 0 | repo hygiene, layout, locked deps, ruff, pre-commit, secret scanning | done |
| 1 | compose: Qdrant, Redis, Prometheus, Grafana (dashboards + alerts as code) | done |
| 2 | FinanceBench download (HF `datasets` + GitHub PDFs), page-aware parsing, GPU embeddings | next |
| 3 | dev/test split, unanswerable set, retrieval + numeric evaluators, v0 baseline | |
| 4 | FastAPI service (`/v1/chat`, `/v1/feedback`, `/health`, `/ready`, `/metrics`) | |
| 5–6 | hybrid search, reranker, company/year filters, model router | |
| 7–8 | Redis (rate limit, cache, history), app metrics + Grafana dashboards/alerts | |
| 9–12 | API container (GPU), load/failure tests, GitHub Actions, results write-up | |
