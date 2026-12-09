# Tech stack

Every choice below was made for a reason, usually a measurement; the numbers come from [results.md](results.md).
Pinned versions live in `requirements/*.txt` (locked with uv) and `compose.yaml`.

## Runtime

| Layer | Technology | Version | Why |
|---|---|---|---|
| Language | Python | 3.11 | one version locally, in the container and in CI |
| API | FastAPI + uvicorn | ≥ 0.120 / ≥ 0.38 | typed request/response contract, OpenAPI docs, thread pool for blocking GPU calls |
| Settings | pydantic-settings | ≥ 2.10 | every option in one typed `Settings` class, read from `.env` |
| Chat UI | Gradio | 6.x | mounted at `/ui`; it is a client of the API, not a second code path |
| Vector database | Qdrant | v1.20.2 | dense + sparse vectors, payload filters, aliases for zero-downtime re-indexing |
| Cache, history, rate limits | Redis | 8.12.0 (alpine) | one Lua script gives an atomic sliding window; TTLs on every key |
| Embeddings | BAAI/bge-base-en-v1.5 (sentence-transformers ≥ 5) | 768 dims, fp16 on GPU | 43x faster on GPU than CPU; same model at ingestion and query time |
| Reranker | BAAI/bge-reranker-v2-m3 | fp16 on GPU | gold page in context 49.0% → 56.9% on dev (~580 ms) |
| Sparse vectors | fastembed BM25 | ≥ 0.9 | built and stored; hybrid search measured and kept off (it lowered recall) |
| Deep learning | PyTorch | ≥ 2.15, CUDA 13.2 build (`cu132`) | GPU 0 for embeddings and reranking; CPU build in CI |
| Injection classifier | protectai/deberta-v3-base-prompt-injection-v2 | local | recall 0% → 36.7% with 0 of 180 real questions blocked |
| PDF parsing | pypdf (pdfplumber kept for comparison) | ≥ 7.0 | same recall as pdfplumber, better word order, 2.3x faster |

## Models (Groq, free tier, OpenAI-compatible API)

| Role | Model | Why |
|---|---|---|
| Generator | `openai/gpt-oss-120b` | the largest open-weight model on Groq's free tier; questions that need reasoning go here |
| Simple-question route and fallback | `openai/gpt-oss-20b` | half the price per token, its own daily quota pool |
| Judge (offline evals and online evaluation) | `qwen/qwen3.8-27b` | a different model family from the generator, so it does not grade its own answers |

"openai/..." are open-weight models hosted by Groq; no OpenAI API key is used. Gemini is supported as an optional
provider. The `openai` Python package is only the HTTP client for these OpenAI-compatible endpoints.

## Observability

| Tool | Version | What it holds |
|---|---|---|
| Langfuse Cloud (SDK) | ≥ 5.2, < 6 | traces, scores, cost, prompt versions, datasets, eval experiments |
| Prometheus | v3.16.0 | system metrics, 30-day retention for SLO error budgets, exemplar storage |
| Grafana | 13.3.2 | 2 dashboards and 19 alert rules, all provisioned as code |
| redis_exporter | v1.99.0 | Redis server metrics for Prometheus |
| Loki | 3.7.11 | the API's JSON logs, 7-day retention, single binary on the filesystem |
| Grafana Alloy | v1.22.0 | log collector: tails the API's log file read-only (no Docker socket) into Loki. Promtail reached end of life in 2026 |
| prometheus-client | ≥ 0.23 | `/metrics`, OpenMetrics with exemplars (latency dot → Langfuse trace) |
| JSON logging | stdlib `logging` | one JSON line per event, request id attached, no question text |

## Data and evaluation

| Tool | Use |
|---|---|
| Hugging Face `datasets` | FinanceBench questions (`PatronusAI/financebench`) |
| FinanceBench PDFs (GitHub) | 84 filings, sha256-checked in `data/manifest.json` |
| Langfuse datasets and experiments | `financebench-dev`, `financebench-test`, `financebench-regression` |
| Own statistics module (`evals/stats.py`) | Wilson and bootstrap intervals, exact McNemar, Cohen's kappa; pure Python |
| csv + stdlib xlsx reader (`zipfile`, `xml.etree`) | blind human labelling sheets for the judge audit, without adding openpyxl |

## Infrastructure and tooling

| Tool | Use |
|---|---|
| Docker Compose | qdrant, redis, redis-exporter, prometheus, grafana, api; every port on `127.0.0.1` |
| API image | two-stage `python:3.11-slim`, models baked in, Hugging Face offline at runtime, non-root, 11.8 GB |
| NVIDIA GPU | RTX 4050 Laptop, 6 GB; compose reserves device 0 for the api container |
| uv | dependency locking (`requirements/*.in` → `*.txt`); `ci.txt` = same pins for Linux CPU |
| pytest + fakeredis | 290 unit tests, no network or keys |
| ruff | lint and format (line length 120) |
| pre-commit | ruff, YAML/JSON checks, large files, private keys, `scripts/check_secrets.py` |
| Locust | load tests (`loadtest/locustfile.py`) |
| GitHub Actions | `ci.yml` (every push), `eval.yml` (retrieval gate on PRs), `llm-eval.yml` (manual, token budget) |
| Node `docx` + Word + Edge | rebuild the report, handover and presentation as .docx and .pdf |
