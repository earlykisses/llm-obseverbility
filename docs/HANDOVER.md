# Handover Guide: running and working on this project

This guide takes a new person from an empty laptop to a running system, then through every tool the project uses.
It assumes no prior knowledge of the project.

Commands are given for **Windows PowerShell** (the system was built on Windows 11). Linux and macOS equivalents
are noted where they differ.

## 0. What you are setting up

| Piece | Where it runs | Needed for |
|---|---|---|
| Python 3.11 virtual environment | your laptop | ingestion, evals, tests, scripts |
| Docker Desktop + docker compose | your laptop | Qdrant, Redis, Prometheus, Grafana, the API container |
| NVIDIA GPU + driver | optional | fast embeddings and reranking; everything also runs on CPU |
| Groq account (free) | cloud | the LLM that writes the answers |
| Langfuse Cloud account (free) | cloud | traces, prompts, eval datasets and experiments |
| GitHub (optional) | cloud | CI workflows and the Qdrant snapshot Release |

Time needed: about 1 hour, most of it downloads. Disk needed: about 25 GB, mostly the API image, model weights and
PyTorch.

## 1. Install the prerequisites

1. **Git:** <https://git-scm.com/download/win>
2. **Python 3.11** (not 3.12+): <https://www.python.org/downloads/release/python-3119/>. Tick "Add python.exe to
   PATH".
3. **Docker Desktop:** <https://www.docker.com/products/docker-desktop/> with the WSL 2 backend.
   - In Settings → Resources, give it at least 8 GB of RAM.
4. **NVIDIA GPU (optional):**
   - Install a current driver (CUDA 13.x capable). Check it with `nvidia-smi`.
   - Docker Desktop on WSL 2 passes the GPU through automatically.
   - Check: `docker run --rm --gpus all nvidia/cuda:12.6.0-base-ubuntu24.04 nvidia-smi`
5. **Accounts and keys:**
   - **Groq:** <https://console.groq.com/keys>, then "Create API Key". The free tier is enough.
   - **Langfuse Cloud:** <https://cloud.langfuse.com>. Create an organization and a project, then Settings → API
     Keys → create a key. Give it the "models" permission if you want cost tracking.

Check the installs:

```powershell
git --version
python --version
docker --version
docker compose version
```

## 2. Get the code

```powershell
git clone https://github.com/earlykisses/llm-obseverbility.git
cd llm-obseverbility
```

## 3. Create the Python environment

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip uv
$env:UV_CACHE_DIR = "$PWD\.cache\uv"       # keep the large download cache inside the project folder
```

Then install the dependencies. Pick one:

```powershell
# NVIDIA GPU:
.\.venv\Scripts\python.exe -m uv pip install -r requirements/dev.txt --torch-backend cu132
```

```powershell
# no GPU (or a Mac):
.\.venv\Scripts\python.exe -m uv pip install -r requirements/dev.txt --torch-backend cpu
```

Install the git hooks:

```powershell
.\.venv\Scripts\pre-commit.exe install     # ruff + secret scanner run on every commit
```

Linux/macOS: use `source .venv/bin/activate`, then `python -m uv pip install …` and `pre-commit install`.

Check that PyTorch sees the GPU (prints `True` on a working GPU setup):

```powershell
.\.venv\Scripts\python.exe -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

## 4. Configure secrets (`.env`)

```powershell
Copy-Item .env.example .env
notepad .env
```

Fill in:

| Variable | Value |
|---|---|
| `GROQ_API_KEY` | your Groq key (`gsk_…`) |
| `LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY` | your Langfuse keys (`pk-lf-…`, `sk-lf-…`) |
| `LANGFUSE_BASE_URL` | `https://cloud.langfuse.com` (EU) or `https://us.cloud.langfuse.com` (US) |
| `LANGFUSE_PROJECT_ID` | the id in your Langfuse project URL (`…/project/<id>/…`); not a secret. Grafana uses it to open a trace from a latency dot |
| `QDRANT_API_KEY`, `REDIS_PASSWORD`, `GRAFANA_ADMIN_PASSWORD` | random strings (command below) |
| `API_KEYS` | one or more random strings, comma-separated; clients send one in `X-API-Key` |
| `UI_USERNAME`, `UI_PASSWORD` | the chat UI's login (`/ui`); without `UI_PASSWORD` the UI is disabled |

Generate a random value (run once per variable):

```powershell
-join ((48..57)+(97..122) | Get-Random -Count 32 | ForEach-Object {[char]$_})
```

Rules:
- `.env` is git-ignored. **Never commit it, and never put real values in `.env.example`.**
- Keep `127.0.0.1` (not `localhost`) in `QDRANT_URL` and `REDIS_URL`. On Windows, `localhost` tries IPv6 first and
  adds ~2 s per call.

## 5. Start the infrastructure (Docker)

```powershell
docker compose up -d qdrant redis redis-exporter prometheus grafana
docker compose ps                          # wait until every service shows "healthy"
```

| Service | URL | Login |
|---|---|---|
| Qdrant dashboard | <http://127.0.0.1:6333/dashboard> | paste `QDRANT_API_KEY` when asked |
| Prometheus | <http://127.0.0.1:9090> | none |
| Grafana | <http://127.0.0.1:3000> | `GRAFANA_ADMIN_USER` / `GRAFANA_ADMIN_PASSWORD` |
| Redis | 127.0.0.1:6379 | password = `REDIS_PASSWORD` |

All ports listen on 127.0.0.1 only; nothing is reachable from your network.

## 6. Build the search index

You need the 84 FinanceBench filings in Qdrant. Choose one path.

**Path A: build it yourself** (about 5 minutes on a GPU; about 1.5 hours on CPU):

```powershell
.\.venv\Scripts\python.exe -m app.ingest.financebench   # 150 questions (Hugging Face) + 84 PDFs (GitHub), checksummed
.\.venv\Scripts\python.exe -m app.ingest.pipeline       # parse → chunk → embed → collection v1 → alias "docs"
```

**Path B: restore the published snapshot** (fast, no GPU needed). This works only if the owner has published the
snapshot as a GitHub Release, under the tag named in `evals/datasets/qdrant_snapshot.json`:

1. Download the `.snapshot` file from the repository's Releases page into `data\snapshots\`.
2. Restore it:

```powershell
.\.venv\Scripts\python.exe -m scripts.qdrant_restore data\snapshots\financebench_bge-base-en-v1.5_v1.snapshot
.\.venv\Scripts\python.exe -c "from app.ingest.financebench import load_questions; load_questions()"
```

Check: the Qdrant dashboard shows the collection `financebench_bge-base-en-v1.5_v1` with 28,560 points, and the
alias `docs`.

## 7. Set up Langfuse (once per Langfuse project)

```powershell
.\.venv\Scripts\python.exe -m scripts.seed_prompts               # prompt "rag-answer" v1 with label "production"
.\.venv\Scripts\python.exe -m scripts.register_model_prices      # Groq prices, so Langfuse shows cost per trace
.\.venv\Scripts\python.exe -m evals.eval_data --upload           # datasets financebench-dev and financebench-test
```

Production runs prompt v2 (Langfuse version 3) since 2026-12-03. Read [PROMPTS.md](PROMPTS.md) for the history and the change process. To stage a new prompt: `python -m scripts.seed_prompts --prompt <vN> --label staging`. To promote a version:
`python -m scripts.seed_prompts --promote <N>`. The app reads whatever version carries the label in `PROMPT_LABEL`
(default `production`), with no redeploy.

## 8. Run the API and the UI

**One click (Windows):** after steps 1–7, double-click **`start.bat`** in the project folder. It:
1. starts Docker Desktop if it isn't running;
2. runs `docker compose up -d`, which builds the API image the first time (~15 min);
3. waits until every service is healthy (~1 min);
4. opens the chat UI, Grafana, the API docs and Langfuse.

`demo.bat` then runs a live terminal demo, and `stop.bat` stops everything. The manual equivalents follow.

**Option 1: in Docker** (the production-like way; needs an NVIDIA GPU as written):

```powershell
docker compose up -d --build api           # first build ~15 min (CUDA wheels + model download), image ~11.8 GB
docker compose ps                          # api turns "healthy" after ~40 s (models loading)
```

No NVIDIA GPU? Delete the `reservations: devices:` block under `api:` in `compose.yaml`, and add
`EMBED_DEVICE: cpu` to the api's `environment:`. Or use Option 2.

**Option 2: on your laptop** (good for development and debugging):

```powershell
.\.venv\Scripts\python.exe -m app.api     # http://127.0.0.1:8000 ; stops with Ctrl+C
```

Then open:

| URL | What |
|---|---|
| <http://127.0.0.1:8000/ui> | Gradio chat UI |
| <http://127.0.0.1:8000/docs> | FastAPI interactive API docs (try `/v1/chat` here) |
| <http://127.0.0.1:8000/ready> | readiness: every dependency with timings |
| <http://127.0.0.1:8000/metrics> | Prometheus metrics |

Ask a question from PowerShell:

```powershell
$key = (Select-String .env -Pattern '^API_KEYS=([^,]+)').Matches[0].Groups[1].Value
Invoke-RestMethod http://127.0.0.1:8000/v1/chat -Method Post -Headers @{"X-API-Key"=$key} `
  -ContentType application/json -Body '{"question":"What was 3M''s capital expenditure in FY2018?"}'
```

Expected: an answer around "$1,577 million" with sources from `3M_2018_10K`. Ask the same question again: the
response header `X-Cache` becomes `HIT` and it returns in about 20 ms.

## 9. A tour of every framework

### 9.1 FastAPI (the service)

- Code: `app/api/` (routes in `routes.py`).
- Interactive docs: `/docs`.
- Auth: send `X-API-Key`.
- Errors always look like `{"error": {...}}`. Outages are 503 with `Retry-After`.

### 9.2 Gradio (the UI)

- Code: `app/ui/gradio_app.py`.
- The UI calls the API over HTTP. The thumbs-up / thumbs-down buttons send feedback, which becomes a Langfuse score.

### 9.3 Qdrant (vector database)

- Dashboard: <http://127.0.0.1:6333/dashboard>. Browse points, run searches, see aliases.
- A re-index never overwrites: it builds a new collection version and moves the alias `docs`. To roll back, point
  the alias at the old collection.

### 9.4 Redis (rate limits, cache, history)

```powershell
docker compose exec redis sh -c 'redis-cli -a "$REDIS_PASSWORD" --no-auth-warning --scan --pattern "cache:*" | head'
docker compose exec redis sh -c 'redis-cli -a "$REDIS_PASSWORD" --no-auth-warning info memory | head -5'
```

Keys: `rl:*` (rate limits), `cache:answer:*` (24 h), `hist:*` (24 h).

### 9.5 Groq (LLM)

- Usage and limits: <https://console.groq.com>.
- The free tier allows 8K tokens/min and 200K tokens/day **per model**, on a rolling 24 h. One answer uses about
  1.7K tokens.
- Models are settings: `GENERATOR_MODEL`, `FALLBACK_MODEL`, `JUDGE_MODEL`.

### 9.6 Langfuse (LLM observability)

In the Langfuse UI:
- **Tracing:** one trace per question, with steps guardrail → cache-lookup → retrieve → generate-answer, plus
  tokens, cost and scores. Filter by `level = ERROR` to find failures.
- **Sessions / Users:** whole conversations, and cost per API key.
- **Prompts:** edit `rag-answer` and move labels.
- **Datasets → Runs:** compare eval experiments side by side.

### 9.7 Prometheus (metrics)

At <http://127.0.0.1:9090>:
- Status → Targets: `api`, `qdrant` and `redis-exporter` should be UP. `api` is only scraped when the API runs in
  Docker.
- Try these queries:
  - `sum by (status) (rate(rag_answers_total[5m]))`
  - `histogram_quantile(0.95, sum by (le) (rate(http_request_duration_seconds_bucket{route="/v1/chat"}[5m])))`
  - `sum by (model) (increase(llm_tokens_total[24h]))`
- After editing `docker/prometheus/prometheus.yml`: `docker compose kill -s SIGHUP prometheus` (the unauthenticated
  `/-/reload` endpoint is off)

### 9.8 Grafana (dashboards and alerts)

- <http://127.0.0.1:3000> → Dashboards: **RAG service** and **Infrastructure: Qdrant & Redis**.
- Alerting → Alert rules: 19 rules. Each annotation links to a section of `docs/runbook.md`.
- Everything is provisioned from `docker/grafana/`. Edit those files, not the UI.
- After changing alert files:

```powershell
curl.exe -X POST -u admin:<GRAFANA_ADMIN_PASSWORD> http://127.0.0.1:3000/api/admin/provisioning/alerting/reload
```

### 9.9 Docker / docker compose

```powershell
docker compose ps                     # status
docker compose logs -f api            # follow the API's JSON logs
docker compose restart api
docker compose stop                   # stop everything (data kept in volumes)
docker compose down                   # remove containers (volumes kept)
docker compose down -v                # also DELETE all data volumes (index, Grafana, Prometheus)
```

### 9.10 Evaluations

```powershell
.\.venv\Scripts\python.exe -m evals.run_retrieval --split dev --only serving   # no LLM calls; ~1 min on GPU
.\.venv\Scripts\python.exe -m evals.run_safety --label check                   # injection + PII, no LLM calls
.\.venv\Scripts\python.exe -m evals.run_router --split dev                     # router coverage and cost, no LLM
.\.venv\Scripts\python.exe -m evals.run_experiment --split dev --limit 5 --no-judge   # smoke run (~10K tokens)
.\.venv\Scripts\python.exe -m evals.run_experiment --split dev --label my-change      # full dev run (~107K tokens)
```

- A full run checks the Groq budget first and refuses to start (exit 3) if it doesn't fit today.
- Results go to `evals/results/` and appear in Langfuse → Datasets → Runs.
- **Never tune on the test split.**

### 9.11 Load testing (Locust) and failure drills

```powershell
docker compose -f compose.yaml -f compose.loadtest.yaml up -d api   # high limits, 1% tracing
.\.venv\Scripts\python.exe -m loadtest.prewarm
.\.venv\Scripts\locust.exe -f loadtest/locustfile.py --headless -u 20 -r 20 -t 60s --host http://127.0.0.1:8000
docker compose up -d api                                            # back to normal
```

Failure drill, for example Redis down:

```powershell
docker compose stop redis
.\.venv\Scripts\python.exe -m loadtest.probe
docker compose start redis
```

### 9.12 Tests and code quality

```powershell
.\.venv\Scripts\python.exe -m pytest -q                 # 286 tests, no network or keys needed
.\.venv\Scripts\pre-commit.exe run --all-files          # ruff, YAML/JSON checks, secret scan
```

### 9.13 GitHub Actions (CI)

- `ci.yml` runs on every push and PR: lint, tests, config checks.
- `eval.yml` runs on PRs touching retrieval. It needs the snapshot Release (Section 6, Path B):
  1. Create a GitHub Release with the tag from `qdrant_snapshot.json`.
  2. Attach the `.snapshot` file to it.
- `llm-eval.yml` is manual (Actions → llm-eval → Run workflow). It needs the repository secrets `GROQ_API_KEY`,
  `LANGFUSE_PUBLIC_KEY` and `LANGFUSE_SECRET_KEY` (Settings → Secrets and variables → Actions).

## 10. Common tasks

| Task | How |
|---|---|
| Change the LLM | set `GENERATOR_MODEL` / `FALLBACK_MODEL` in `.env`, restart the API; the cache key changes automatically |
| Change the prompt | new version in Langfuse; test with `PROMPT_LABEL=staging` and an eval run; then promote |
| Re-index (new chunking, new model) | change the settings, `python -m app.ingest.pipeline` (new version + alias switch), then `python -m scripts.qdrant_snapshot` for CI |
| Try a retrieval idea | add a config to `evals/run_retrieval.py` CONFIGS, run it on dev, compare with "serving" |
| Turn on the model router | `ROUTER_ENABLED=true` (after an A/B eval) |
| Add an API key / revoke one | edit `API_KEYS` (comma-separated), restart the API |
| Rotate a leaked key | create a new key at the provider, update `.env`, restart, delete the old key at the provider |
| Update dependencies | edit `requirements/*.in`, re-lock `dev.txt` (command in README), then `python -m scripts.lock_ci` |
| Run without a GPU | `EMBED_DEVICE=cpu` (slower: ~33 s per question with the reranker) or `RERANKER_MODEL=` (faster, lower quality) |

## 11. Troubleshooting

| Symptom | Likely cause | Fix |
|---|---|---|
| `/ready` is 503 | a dependency is down, or models are still loading | open `/ready` and read which check is `false`; `docker compose ps` |
| Every Qdrant call takes ~2 s | `localhost` in a URL on Windows | use `127.0.0.1` |
| 401 on `/v1/chat` | missing or wrong `X-API-Key` | use a value from `API_KEYS` |
| 503 "rate limiter unavailable" | Redis down with fail mode `closed` | start Redis, or set `RATE_LIMIT_FAIL_MODE=open` in development |
| 503 `llm_error` | Groq quota or key problem | Groq console; wait for the 24 h window or switch models |
| 503 `retrieval_error` | Qdrant down | `docker compose start qdrant`; the API recovers within ~1 s |
| Answers say "I don't know" for everything | wrong or empty collection | Qdrant dashboard: alias `docs` → collection with 28,560 points |
| api container won't start: GPU error | no NVIDIA GPU or driver | remove the GPU reservation (Section 8) |
| Ingestion crashes with MemoryError | too many parse workers for your RAM | `PARSE_WORKERS=2` |
| JSON/YAML file "invalid" after editing on Windows | file saved with a BOM | save as UTF-8 without BOM |
| Docker commands hang | Docker Desktop backend stuck | restart Docker Desktop |
| Grafana shows "$0.50" as ".50" | provisioning expands `$` | write `$$` in rule files |
| Tests touch real services | they never should | run from the repo root so `tests/conftest.py` loads (keys blanked, fakeredis) |

## 12. Where to read next

| File | What |
|---|---|
| `README.md` | overview, results at a glance, all commands |
| `docs/results.md` | every measured result, and why each decision was made |
| `docs/runbook.md` | what to do when each alert fires |
| `docs/report/` | full project report, design document (SDD) and sequence diagrams (SSD) |
| `CLAUDE.md` | rules and quirks for AI coding agents working on the repo |
