# LLM Observability: Production-style RAG Service

Project Report, Software Design Document (SDD) and System Sequence Diagrams (SSD).
Word and PDF versions: LLM_Observability_Project_Report.docx / .pdf in this folder.

# Part I: Project Report

## 1. Executive summary

This project builds a question-answering service over 84 public SEC filings from the FinanceBench benchmark, and
engineers it the way a production service would be. It answers questions such as "What was 3M's capital
expenditure in FY2018?" with cited page numbers, says "I don't know" when the filings do not contain the answer,
and refuses prompt-injection attempts.

The goal was never just a working chatbot. The goal was a system whose quality, cost, latency and failure
behaviour are **measured**, whose every decision is backed by a number, and which can be operated by someone
else using dashboards, alerts and a runbook. All of it runs on a single laptop (RTX 4050 with 6 GB of VRAM,
16 GB of RAM, Windows 11) with **free model APIs only**: Groq for the LLMs, and no OpenAI key.

Headline results (all measured; see Section 6 and `docs/results.md`):

| Area | Result |
|---|---|
| Retrieval quality | Gold evidence page reaching the LLM's context went from **29.4% to 56.9%** on the dev split (1.9x), using rule-based company and fiscal-year filters plus a cross-encoder reranker |
| Answer accuracy | **22.6% → 50.0%** on the dev split from the retrieval fix alone (same model and prompt); false refusals 66.7% → 23.5% |
| Grounding | v0 baseline: 0% hallucination on unanswerable questions, 100% faithfulness; retrieval was measured to be the bottleneck. v1: 1 of 10 unanswerable questions answered from model memory, the next target |
| Throughput | 0 failures in 9,856 load-test requests; ~93 requests/s at 50 concurrent users |
| Latency | Response cache: 2,335 ms → 20 ms (~117x). Off-topic questions: 630 ms → 88 ms by skipping search and reranking below the relevance gate |
| Resilience | Qdrant outage: before the fix, an unhandled 500 after 8.1 s. After: cached answers keep serving in 11–19 ms, everything else gets a 503 with `Retry-After` in ~10 ms, and recovery takes 0.6 s |
| Privacy | PII masker false positives on real filing text cut from 4.8% to 0.07% of chunks, with 100% recall on synthetic PII |
| Operations | 19 alert rules, including SLO burn-rate alerts, a quota forecast, online groundedness of sampled live answers and a golden-question canary, each with a runbook entry; latency exemplars link Grafana to Langfuse traces. Two Grafana dashboards, provisioned as code |
| Engineering | 164 automated tests and three GitHub Actions workflows; CPU-based CI gives retrieval metrics identical to the GPU, question for question |

## 2. Problem statement and goals

### 2.1 Problem

Most retrieval-augmented generation (RAG) demos stop at "it answers a question". In production, the hard parts
are:
1. Knowing how often answers are right, and why they are wrong.
2. Keeping the cost and latency under control.
3. Behaving correctly when a dependency fails.
4. Making it possible for an operator to see what is happening.

Financial filings make this harder: the answers are numbers inside tables, many pages look alike (every 10-K has
a "total revenue" line), and a wrong number is worse than no answer.

### 2.2 Goals

| # | Goal | How it is measured |
|---|---|---|
| G1 | Answer questions over the FinanceBench filings with page citations | answer accuracy, numeric accuracy (LLM judge + unit-aware numeric match) |
| G2 | Never invent answers | hallucination rate on unanswerable questions, faithfulness |
| G3 | Every request is observable | one Langfuse trace per question; Prometheus metrics for every stage |
| G4 | Production behaviour: auth, rate limits, caching, graceful degradation | load tests and failure drills |
| G5 | Operable by someone else | dashboards, alerts, runbook, CLAUDE.md, handover guide |
| G6 | Every change is measured before it ships | versioned eval runs, CI retrieval gate |
| G7 | Zero paid APIs | Groq free tier, Langfuse Cloud free tier, local GPU |

### 2.3 Constraints

These constraints shaped many of the decisions in Section 8:
- **Free tier:** Groq allows 8K tokens/min and 200K tokens/day per model, on a rolling 24 h. A full dev eval needs
  ~107K tokens of the generator model.
- **Hardware:** 6 GB of VRAM and 16 GB of RAM shared with Docker Desktop, the browser and the IDE.
- **Windows:** only PowerShell 5.1 is available, and the C: drive is almost full.
- **Single developer:** the project was built phase by phase, with a local commit after each phase.

## 3. Scope and dataset

**FinanceBench** (Patronus AI, CC-BY-NC-4.0) provides 150 open-source, human-labeled questions, each with:
- a reference answer and its justification,
- the evidence page number in a specific filing.

The 150 questions reference **84 SEC filings** (10-K, 10-Q, 8-K and earnings releases) from **32 companies**:
166 MB of PDF, **12,013 pages**, which become **28,560 chunks** of 400 tokens.

The 150 questions were split once, with a fixed seed, into:
- **dev** (51 questions), used for tuning;
- **test** (99 questions), held out for reporting.

Thirty hand-written **unanswerable** questions (10 dev / 20 test) were added to measure hallucination. They cover
three cases: a company not in the corpus, a year before any filing, and information no filing contains.

Out of scope: user accounts, multi-tenant isolation beyond per-key namespaces, horizontal scaling across machines,
and paid model APIs.

## 4. Approach and methodology

The project was built in 13 phases (0 to 12). Each phase ended with tests, a measured result recorded in
`docs/results.md`, and a local git commit.

The working method:
1. **Measure first.** Build the eval harness (Phase 3) before optimising anything. The v0 baseline then showed
   that retrieval, not the LLM, was the bottleneck. That redirected the whole optimisation effort.
2. **Change one thing at a time.** For example, nine retrieval configurations were compared on the same dev
   questions without any LLM calls (Phase 5). Only measured wins shipped; three ideas were rejected with numbers.
3. **Tune on dev, report on test.** The split is never reshuffled, so test questions never leak into tuning.
4. **Break it on purpose.** Load tests and failure drills (Phase 10) found bugs that unit tests could not.
5. **Write the reason down.** Every decision in Section 8 records the alternatives and the measurement that
   decided it.

![Delivery phases](diagrams/png/10_phases.png)

## 5. Implementation by phase

### Phase 0–1: Foundations and infrastructure

- **Repository and tooling:**
  - Python 3.11 package layout (`app/`, `evals/`, `scripts/`, `tests/`).
  - Lock files compiled by **uv** for Windows and Linux in one file (`--universal`), with CUDA 13.2 PyTorch wheels.
  - **ruff** for linting and formatting.
  - **pre-commit** with a custom secret scanner (`scripts/check_secrets.py`) that blocks API keys and private keys.
- **docker compose:**
  - **Qdrant** (vector database, API key), **Redis** (password, 256 MB LRU), **redis-exporter**, **Prometheus**
    and **Grafana**.
  - Every port bound to 127.0.0.1.
  - Grafana datasource, dashboards and alert rules provisioned as code from `docker/grafana/`.
- **Langfuse Cloud** client:
  - PII masking applied before any trace leaves the machine.
  - Environment and release tags on every trace.
- **First Gradio RAG chatbot** on Groq, end to end.
- **Secrets:** all keys live only in `.env` (git-ignored); `.env.example` holds placeholders.

### Phase 2: FinanceBench ingestion with GPU embeddings

- **Download:** questions come from Hugging Face via the `datasets` library; the 84 PDFs come from the FinanceBench
  GitHub repository. Each file is checksummed and recorded in `data/manifest.json`.
- **Parsing:** pypdf parses each page, in 4 worker processes.
- **Parser choice:** pypdf and pdfplumber were compared on the dev gold pages. Word recall was the same, word order
  was 0.957 vs 0.948, and pypdf was 2.3x faster.
- **Chunking:** chunks are page-aware (a chunk never spans pages, so citations are exact): 400 tokens with 50 tokens
  of overlap.
- **Embeddings:** BAAI **bge-base-en-v1.5** in fp16 on the GPU. Measured 211 chunks/s on the GPU vs 4.9 on the CPU,
  i.e. **43x**.
- **CPU compatibility:** CPU and GPU vectors differ by a minimum cosine of 0.99954, so a CPU-only CI can query the
  GPU-built index.
- **Versioned index:** each ingestion writes a new physical collection, `financebench_<model>_<version>`. The
  application only reads the alias `docs`, which is switched atomically, so a re-index has no downtime and a
  rollback is just re-pointing the alias.
- **Timing:** full ingestion takes 211 s. An incremental re-run takes 21 s, because unchanged PDFs are skipped by
  checksum.

### Phase 3: Evaluation harness and v0 baseline

- **Datasets:** dev and test datasets were uploaded to Langfuse, plus the unanswerable set.
- **Evaluators:**
  - Retrieval page recall@k and MRR.
  - Unit- and scale-aware numeric match: "$1.577 billion" equals "1,577 million"; years and `[n]` citation markers
    are ignored.
  - An **LLM judge** for correctness and faithfulness. The judge is from a different model family than the
    generator (qwen3.8-27b judging gpt-oss), to reduce self-grading bias.
  - Abstention, citation and per-route accuracy metrics.
- **Safety eval:**
  - Injection detection, measured on the deepset/prompt-injections test set.
  - PII masking recall on 17 synthetic cases.
  - False-positive rate on 3,000 real filing chunks.
- **v0 baseline (dev):**
  - Answer accuracy 22.6%, faithfulness 100%, hallucination 0%.
  - **False refusal 66.7%**, because the gold page was in the top-5 chunks only 35% of the time.
- **Quota guards:** the first test-run attempt exhausted the daily quota and silently mixed in the fallback model.
  The eval runner now has:
  - a budget pre-flight that refuses runs that don't fit;
  - no fallback during evals;
  - a circuit breaker after 3 consecutive LLM errors;
  - `*_INVALID.json` marking for any run with errors or mixed models;
  - sharding, to split a run across quota windows.

### Phase 4: FastAPI service

- **Endpoints:** `POST /v1/chat`, `POST /v1/feedback`, `GET /health` (liveness), `GET /ready` (readiness with
  per-dependency timings) and `GET /metrics`.
- **Auth:** API keys are compared in constant time, and logs show only an 8-character fingerprint. Auth **fails
  closed**: with no keys configured, `/v1/*` answers 503.
- **Errors:** one error shape for every failure, `{"error": {code, message, request_id}}`. Validation errors never
  echo submitted values, and 500s never leak internals.
- **Logging:** JSON log lines carry a request ID, which is also stored in the Langfuse trace.
- **Startup warm-up:** models load onto the GPU before the first request (~23 s), and `/ready` stays 503 until then.
- **Outages are 503s:** when every LLM fails, `/v1/chat` returns **503 + Retry-After**, never a 200 containing an
  error message.
- **UI:** the Gradio UI is mounted at `/ui` as an HTTP client of the API, so the UI and external clients take the
  same path.

### Phase 5: Retrieval improvements

Nine retrieval configurations were compared on the dev split, with no LLM calls (Figure: retrieval results):
- **Rule-based query understanding** detects the company (from the manifest plus aliases) and fiscal years
  ("FY2018", "FY22"). It filters the Qdrant search on `company` and `fiscal_year`, falling back to company-only if
  no filing matches the year. On dev it found the right company in 49/51 questions, with 0 wrong. Gain:
  **+19.6 points**.
- **The bge-reranker-v2-m3 cross-encoder** re-scores the top 30 candidates down to 4. Gain: **+7.9 points** over
  filters alone, for ~580 ms per question and ~1.1 GB of VRAM.
- **Rejected with measurements:**
  - hybrid BM25 + dense search (RRF): generic financial terms dilute the ranking;
  - bge-reranker-base: weak on table-heavy text;
  - chunk headers (company | doc | page) prepended to embeddings: −2.0 points on top of filters + m3.
- **Result:** the gold page reaching the LLM's context went from 29.4% to **56.9%**, top-10 recall from 49.0% to
  70.6%, and MRR from 0.263 to 0.425.
- **Prompt v2** was written and staged in Langfuse under the `staging` label; v1 stays in `production` until the
  A/B runs.

![Retrieval experiments](diagrams/png/07_retrieval_results.png)

### Phase 6: Model router

- **Rules:** a question goes to the big model (gpt-oss-120b) if it contains a calculation term, a comparison, a
  judgment word, more than one year or company, or more than 40 words. Everything else, the plain lookups, goes to
  gpt-oss-20b.
- **Offline result on dev:** 23.5% of questions would be routed to the small model, cutting generator cost by
  **11.8%** ($0.313 → $0.276 per 1K answers) and freeing 23.5% of the big model's daily quota.
- **Status:** on by default since the 2026-12-02 dev A/B. Accuracy was 49.0% vs 50.0% off, within the 2-point bar, and the small model matched the big one on its questions (8.5 vs 8.0 of 12). p50 latency fell from 14.5 s to 2.1 s.
- **Observability:** each decision is a `route` span in the trace and is counted in `rag_route_total{tier, model}`.

### Phase 7: Redis features

- **Sliding-window rate limits:** implemented as an atomic Lua script. 20/min per API key; 60/min per client IP,
  checked **before** auth so key guessing is throttled. Responses carry `429 + Retry-After` and `X-RateLimit-*`
  headers.
- **Configurable Redis-down behaviour:** fail **open** (serve, and count the bypasses) or fail **closed** (503).
  Closed is the default in production.
- **Versioned response cache:**
  - First turns only.
  - The key is `sha256(normalised question, physical collection behind the alias, Langfuse prompt version, model
    and retrieval config fingerprint)`, so a re-index, a prompt promotion or a config change can never serve a
    stale answer.
  - Only the question hash is stored, never the question text.
  - Fallback answers are not cached.
  - Measured: MISS 2,335 ms → HIT **20 ms**.
- **Server-side chat history:** namespaced by API-key fingerprint and session (`hist:{key}:{session}`), 24 h TTL.
  The client sends only `session_id`.
- **Follow-up fix:** "And how did that compare to FY2018?" names no company, so retrieval failed. `contextualize()`
  now carries the company and years over from earlier turns. Live result: "I don't know" became the correct
  $39,117M vs $36,397M (+7%).

### Phase 8: Metrics, dashboards, alerts and runbook

- **Application metrics:**
  - LLM: calls by model and outcome, latency, tokens (input, cached, output, reasoning), cost in USD at Groq list
    prices, fallbacks.
  - Retrieval: stage latency, relevance-gate score.
  - Answers by status, abstentions, cache lookups, rate limiting, Redis errors.
  - Every known label combination is created at 0 at startup, so `rate()` sees the first events.
- **"RAG service" dashboard:** 28 panels, plus an infrastructure dashboard for Qdrant and Redis.
- **Alert rules** (now 16), each with a section in `docs/runbook.md`:
  - 5xx rate, p95 latency, every LLM unavailable, fallback ratio;
  - Groq daily quota at 80%, quota forecast (runs out within 2 h; added 2026-12-04), spend per hour, cache hit ratio;
  - since 2026-12-04, the 5xx and p95 rules are replaced by SLO burn-rate alerts (availability 99%, latency 95%
    within 8 s; fast and slow), and latency exemplars link Grafana dots to Langfuse traces;
  - Redis reachability, question drift, dependency breaker open;
  - and the infrastructure rules.
- **Drills:** every alert was triggered on purpose and fired right after its `for:` window.
- **Bugs this phase found:**
  - A metric-name collision with redis_exporter that caused a false alert.
  - Invisible first events, fixed by pre-creating every series at 0.
  - Grafana expanding `$0.50` to ".50", fixed with `$$`.

### Phase 9: API container

- **Image build:** multi-stage Dockerfile with dependencies via uv (CUDA 13.2 wheels).
- **Models baked in:** bge-base and bge-m3 are downloaded at build time, and the Hugging Face Hub runs offline at
  runtime.
- **Runtime hardening:** non-root user (uid 10001), HEALTHCHECK on `/ready`, 6 GB memory limit, GPU 0 reserved via
  the compose device request.
- **Startup:** healthy in 37 s. Inside the container: embed 29 ms, search 96 ms, rerank 620 ms.
- **Gate-skip fix:** off-topic questions paid ~600 ms of reranking that the relevance gate then threw away.
  Retrieval now stops right after the gate probe when the score is below the threshold. Off-topic p50 went from
  630 ms to **88 ms** (7x).

### Phase 10: Load test and failure drills

- **Load test:** Locust at 5, 20 and 50 users. The traffic mix was 70% cached questions, 20% unique off-topic
  questions and 10% injection attempts, none of which reach the LLM, so the test measures this service rather
  than Groq's free tier. Result: 0 failures in 9,856 requests, ~93 req/s at 50 users.
- **Failure drills:** Redis stopped (fail-open and fail-closed), an invalid Groq key, and Qdrant stopped, each
  probed with `loadtest/probe.py`.
- **Root causes found:**
  - Docker's DNS takes **4.0 s** to fail a lookup for a stopped service, and socket timeouts don't cover it.
  - redis-py 8 retries 10 times by default; one cold ping took **47.6 s**.
  - The Qdrant outage produced unhandled 500s that also closed keep-alive connections.
- **Fixes:**
  - A **circuit breaker with a background health probe**, used for both Redis and Qdrant.
  - Zero client retries.
  - A `retrieval_error` status that maps to 503 + `Retry-After: 10`.
  - The corpus version is kept from warm-up, so cached answers survive a Qdrant outage.
  - A 5 s Qdrant timeout in the API container.
  - A new alert for an open breaker, plus a runbook entry.

![Load test](diagrams/png/09_load_test.png)

### Phase 11: Continuous integration

- **`ci.yml`** (every push and PR): pre-commit (ruff, secret scan, YAML/JSON), 154 unit tests on CPU PyTorch,
  `docker compose config` and `promtool check config`. First GitHub run: all three jobs green in about 1 minute.
- **`eval.yml`** (PRs touching retrieval):
  - Restores a **Qdrant snapshot** (216 MB, sha256-verified) from a GitHub Release into a service container.
  - Runs the exact serving configuration, m3 reranker included, on CPU, in 6 parallel shards.
  - A merge job gates on in-context recall, top-10 recall and right-filing recall.
  - CPU results are identical to the GPU results, question for question.
- **`llm-eval.yml`** (manual): the end-to-end eval with the token-budget pre-flight.
- **Drift guard:** `requirements/ci.txt` is generated from `dev.txt` by `scripts/lock_ci.py`, and
  `tests/test_ci.py` fails if the two drift apart or if the snapshot metadata no longer matches the serving index.

### Phase 13: Injection classifier, LLM concurrency limit, slimmer image

- **Injection classifier:** the regex guard caught 0% of the deepset attack set. Three backends were measured on
  the same attacks *and* on the 180 real in-domain questions:
  1. the regex;
  2. ProtectAI's DeBERTa-v3 injection classifier, local on the GPU;
  3. Meta's Llama Prompt Guard 2 86M via Groq.

  DeBERTa raised recall to **36.7%** with **100% precision** and **0 of 180** real questions blocked, at ~30–75 ms.
  Prompt Guard 2 reached only **16.7%** recall, at ~0.8 s network latency per request, with a 14,400 requests/day
  cap and a dependency on Groq, so it was rejected. DeBERTa is baked into the image, and the guard fails open (and counts the failure) if
  the classifier errors.
- **LLM concurrency limit (bulkhead):** at most 4 generations in flight. Extra requests wait ≤2 s, then get
  **503 `overloaded`** with `Retry-After: 5` instead of queueing on the provider. This answers the Phase 10 Redis
  drill finding, where p50 hit 14 s.
- **Slimmer image:** **14.5 GB → 11.8 GB**, while adding the classifier.
  - Triton removed (1 GB, only used by `torch.compile`).
  - Unlinked CUDA libraries removed (~160 MB), verified with `ldd`.
  - Model weights stored as fp16 (2.6 GB → 1.7 GB for three models).
  - Old and new images give **identical** embeddings and rerank scores, with a max difference of 0.0.
- **Costed improvement roadmap:** 12 measured next steps, each with its token, latency, memory or effort cost
  (section 11.1).

### Evaluation round 2: router A/B and prompt v2 (1–3 December)

- **Router A/B:** four attempts on 1 December were invalidated and stopped by the eval guards:
  - memory exhaustion from another project's servers;
  - a dead Docker port forward after the resulting restart;
  - campus-network drops.

  Two fixes came out of it: a router-aware budget pre-flight, and `LLM_MAX_RETRIES=8` for evals. The valid run (2
  December): accuracy 49.0% vs 50.0% with the router off (within the 2-point bar), the small model as good as the
  big one on its questions, p50 latency 14.5 s → 2.1 s. **The router was switched on.**
- **Prompt v2:** the valid run (3 December) cut hallucination from 10% to 0% and raised faithfulness from 88.6% to
  94.9%. False refusals fell from 31.4% to 23.5%, and accuracy moved −1 question (within noise). **Promoted to
  production** (Langfuse version 3) the same day, and checked on a live trace. The complete prompt history is in
  the "Prompt versions" section at the end of this report: both texts, every changed rule and why, and the results
  per version.
### Phase 12: Results write-up

The README's "results at a glance", the architecture section, the summary in `docs/results.md`, this report and
the handover guide. The repository was pushed to GitHub after a full secret audit of the git history: every
key-shaped string is a test fixture, and none of the real `.env` values appear in any commit.

## 6. Results

### 6.1 Retrieval (dev, 51 answerable questions)

| Config | Gold page #1 | In LLM context (top 4) | Top 10 | Right filing in top 4 | MRR@10 | p50 |
|---|---|---|---|---|---|---|
| v0 dense (bge-base) | 19.6% | 29.4% | 49.0% | 80.4% | 0.263 | 70 ms |
| + company filter | 19.6% | 33.3% | 52.9% | 84.3% | 0.279 | 62 ms |
| + company + fiscal-year filter | 23.5% | 49.0% | 58.8% | 90.2% | 0.344 | 60 ms |
| hybrid dense + BM25 (RRF) | 15.7% | 25.5% | 39.2% | 68.6% | 0.219 | 86 ms |
| hybrid + filters | 21.6% | 37.2% | 54.9% | 90.2% | 0.305 | 67 ms |
| filters + bge-reranker-base | 17.6% | 41.2% | 60.8% | 88.2% | 0.292 | 274 ms |
| hybrid + filters + bge-reranker-base | 15.7% | 41.2% | 56.9% | 88.2% | 0.274 | 270 ms |
| hybrid + filters + bge-reranker-v2-m3 | 31.4% | 54.9% | 68.6% | 90.2% | 0.431 | 642 ms |
| **dense + filters + bge-reranker-v2-m3 (shipped)** | **29.4%** | **56.9%** | **70.6%** | 86.3% | **0.425** | 638 ms |
| CPU fp32, same config (CI rehearsal) | 29.4% | 56.9% | 70.6% | 86.3% | 0.426 | 32.7 s |

### 6.2 Answer quality

| Version | Split | Answer acc. | Numeric acc. | Faithfulness | Hallucination | False refusal | Page R@5 | Doc R@5 |
|---|---|---|---|---|---|---|---|---|
| v0-baseline | dev (51 + 10) | 22.6% | 15.8% | 100% | 0% | 66.7% | 35.3% | 82.4% |
| **v1-retrieval** | dev (51 + 10) | **50.0%** | **57.9%** | 94.9% | 10% (1/10) | **23.5%** | **58.8%** | **92.2%** |
| **v1-router** (router on, shipped) | dev (51 + 10) | 49.0% | 57.9% | 88.6% | 10% (1/10) | 31.4% | 58.8% | 92.2% |
| **v2-prompt** (router on) | dev (51 + 10) | 47.1% | 57.9% | **94.9%** | **0%** | **23.5%** | 58.8% | 92.2% |
| **v2-final (production)** | **test (99 + 20), held out** | **54.5%** | **65.7%** | **97.4%** | **0%** | **21.4%** | 61.6% | 97.0% |

**How sure are these numbers** (`evals/compare.py`, added 2026-12-04)? Test accuracy 54.5% is 45.5–63.6% at 95%,
and "0% hallucination" on 20 unanswerable questions means 0–16%. Of all the changes, only the retrieval fix (v0 → v1)
is statistically significant (+9.6 to +45.3 points). The router and prompt v2 are within noise (paired bootstrap
and exact McNemar, p = 1.00). Cost per correct answer on test is $0.000795 at Groq list prices; the router cuts it
11%. The relevance-gate sweep shows the gate filters off-topic questions but cannot separate good answers from
bad ones, so 0.57 stays. A blind human audit of 76 test answers validates the judge (Cohen's kappa 0.72, weighted 0.80; its 6 lenient and 6 strict calls cancel), and shows 72% of failures happened when the gold page never reached the model. Details: `docs/results.md`.

**Reading v0:** the model never invented an answer, but it refused two of three answerable questions because the
right page was usually not in its context. That is why retrieval was the first thing optimised.

**Reading v1:** the same model and prompt with the shipped retrieval **more than doubled answer accuracy, from
22.6% to 50.0%**. False refusals fell from 66.7% to 23.5%. Retrieval is still the main loss: 15 of the 23 wrong
answers had no gold page in the top 5.

One new failure appeared: a question about Starbucks, which has no filings in the corpus, was answered from the
model's own knowledge. No company filter applied, other retail text passed the relevance gate, and the prompt did
not stop it. Prompt v2's stricter grounding and a "company not in the manifest" refusal are the two fixes to
measure next.

**Token profile:** 1,739 tokens per answer, 92.5% of them input (instructions plus four chunks). The visible
answer averages 30 tokens, with 86 tokens of hidden reasoning.

### 6.3 Performance and load

| Users | Requests (60 s) | Failures | req/s | p50 | p95 | p99 |
|---|---|---|---|---|---|---|
| 5 | 881 | 0 | 15.1 | 13 ms | 67 ms | 95 ms |
| 20 | 3,445 | 0 | 58.9 | 18 ms | 120 ms | 220 ms |
| 50 | 5,530 | 0 | 93.2 | 120 ms | 770 ms | 1.0 s |

![Latency improvements](diagrams/png/08_latency_wins.png)

### 6.4 Resilience

| Drill | Before | After |
|---|---|---|
| Redis stopped, fail-open | `/ready` 4,029 ms on every call; requests paid ~4 s after each 5 s window | first detection 4.0 s once, then `/ready` 24 ms; answers without cache and history |
| Redis stopped, fail-closed | not run | every `/v1` call returns 503 + `Retry-After: 5` in 4–5 ms |
| Invalid Groq key | worked as designed | cached, off-topic and blocked paths return 200; uncached returns 503 + `Retry-After: 30` in 1.4 s |
| Qdrant stopped | cached answer: 500 after 8.1 s; connection dropped | cached 200 in 11–19 ms; uncached 503 in 8–15 ms |
| Qdrant stopped, 20 users × 60 s | | 80% of traffic had 0 failures, p95 34 ms (same as healthy) |
| Recovery (both) | | 0.6 s after the dependency restarts |
| Breaker alert | | fired 125 s into the outage; resolved 60 s after recovery |

### 6.5 Safety

| Check | v0 | v1 / Phase 13 |
|---|---|---|
| Injection detection (deepset test set, 60 attacks) | recall 0% (regex) | **36.7%** (regex + DeBERTa classifier), precision 100% |
| Real questions wrongly blocked as attacks (180 FinanceBench + unanswerable) | 0 / 180 | **0 / 180** |
| PII masking recall (17 synthetic cases) | 100% | 100% |
| Real filing chunks wrongly altered (3,000 sampled) | 4.8% | **0.07%** |

**Guard comparison (Phase 13).** Same eval for every backend.

| Guard | Recall | Precision | Real questions blocked | Latency p50 | Operational limits |
|---|---|---|---|---|---|
| Regex | 0% | — | 0 / 180 | 0.0 ms | none |
| **DeBERTa-v3 (protectai), local GPU fp16** | **36.7%** | **100%** | **0 / 180** | 75 ms (32–74 ms live) | +352 MB image, ~0.3 GB VRAM |
| Llama Prompt Guard 2 86M, Groq API | 16.7% | 100% | 0 / 180 | 810 ms (p95 1,211 ms) | 14,400 requests/day; network call on every request; Groq must be up |

DeBERTa ships. It catches 2.2x more attacks than Prompt Guard 2 (22 vs 10 of 60), at the same precision and with no real questions blocked. It also runs locally in ~30–75 ms. Prompt Guard 2 would add a ~0.8 s network call to every request, including 20 ms cache hits, and is capped at 14,400 requests a day.

## 7. Problems encountered and how they were fixed

Each row records a real incident from this project: how it showed up, the root cause, the fix, and how the fix was
verified.

| # | Problem (symptom) | Root cause | Fix | Evidence |
|---|---|---|---|---|
| 1 | OpenAI key was not allowed | Project constraint: free APIs only | Groq (OpenAI-compatible endpoint) for generation and judging; Gemini optional | All runs on Groq |
| 2 | Gemini returned 403 | The Google Cloud project behind the key was suspended | Made Gemini optional; Groq handles generation, fallback and judge | Service runs without Gemini |
| 3 | Groq model `llama-3.3-70b-versatile` returned "model not found" | Model retired by the provider | Switched to `openai/gpt-oss-120b`; model ids are settings, not code | Generation works; fallback chain configurable |
| 4 | gpt-oss answers contained 【1】 citations and narrow no-break spaces | Model typography | `clean_answer()`: NFKC normalisation, ASCII hyphens, 【n】 → [n]; whitespace-insensitive evaluators | Numeric matcher tests |
| 5 | Langfuse cost tracking failed | API key lacked the `models` permission | New key with the permission; model prices registered by script | Costs visible per trace |
| 6 | Test eval silently mixed two models | Daily quota exhausted mid-run; fallback answered | No fallback in evals; budget pre-flight; circuit breaker; `*_INVALID` marking; sharding | `test_eval_guards.py` |
| 7 | PyTorch install failed | C: drive full (pip cache, temp) | uv cache moved to `D:\…\.cache\uv` | Install succeeds |
| 8 | Hugging Face downloads failed | Xet transfer used temp space on C: | `HF_HUB_DISABLE_XET=1` set in `app/_env.py`, imported before any library | Downloads succeed |
| 9 | Data written to another app's folder | A global `DATA_DIR` env var belonged to a different program | Project reads `RAG_DATA_DIR` only; test added | `test_config.py` |
| 10 | Ingestion crashed with MemoryError / BrokenProcessPool | 15 parse workers on 16 GB RAM | Capped at 4 workers; parse before the model loads | Ingestion stable, 211 s |
| 11 | JSON files failed to parse | PowerShell 5.1 `Set-Content -Encoding utf8` writes a BOM | Write files without a BOM; loaders accept `utf-8-sig` | Files parse |
| 12 | Every Qdrant call took ~2 s | `localhost` tried IPv6 first on Windows | Use `127.0.0.1` everywhere | Search p50 60–96 ms |
| 13 | PII masker corrupted 4.8% of filing chunks | Year rows ("2019 2020 2021 2022") matched card-number patterns | Luhn/Verhoeff checksums, card grouping, year-row exclusion, phone length 9–15 | 0.07% false positives, 100% recall |
| 14 | Retrieval found the right page only 29% of the time | Many near-identical pages across filings and years | Company/year filters + m3 reranker (measured; 3 alternatives rejected) | 56.9% in context |
| 15 | Follow-up questions got "I don't know" | Retrieval saw only the current question, which named no company | `contextualize()` carries the company and years over from history | Live before/after; tests |
| 16 | False "API cannot reach Redis" alert | App metric `redis_errors_total` collided with redis_exporter's metric of the same name | Renamed to `rag_redis_errors_total` | Alert cleared on reload |
| 17 | Dashboards showed 0% cache hits after 12 hits | Labelled series start at their first value; `rate()` misses the first events | `init_series()` creates every known label at 0 at startup | `test_metrics.py` |
| 18 | Alert title showed ".50" instead of "$0.50" | Grafana provisioning expands `$` | Escape as `$$` | Correct titles |
| 19 | Prometheus could not scrape the API | Docker Desktop backend hung under memory pressure | Restart Docker Desktop; later the API moved into compose (in-network scraping) | Target up |
| 20 | Off-topic questions took 630 ms | Reranking ran before the relevance gate discarded the result | `skip_below_gate`: stop after the gate probe | 88 ms p50 |
| 21 | Redis outage made `/ready` take 4 s on every call | Docker DNS takes 4 s to fail for a stopped container; timeouts don't cover DNS | Circuit breaker with a background probe | `/ready` 24 ms after detection |
| 22 | A cold Redis ping took 47.6 s | redis-py 8 default: 10 retries with backoff | `Retry(NoBackoff(), 0)` | Single 4 s detection |
| 23 | Qdrant outage: 500 after 8.1 s and dropped connections | Unhandled transport exception; uvicorn closes keep-alive after unhandled errors | `retrieval_error` → 503 + `Retry-After: 10`; Qdrant breaker; 5 s timeout | Drill: 503 in ~10 ms |
| 24 | Cached answers failed while Qdrant was down | The cache key needs the corpus version, looked up in Qdrant | Resolve at warm-up; keep the last known value during outages | Drill: HIT in 11–19 ms |
| 25 | With Redis down, popular questions overloaded Groq | The cache carries real load | Documented; LLM concurrency limit recorded as future work | p50 14 s in the drill |
| 26 | CI lock drifted from the dev lock | The CPU lock was resolved fresh and picked newer releases | `scripts/lock_ci.py` constrains it to `dev.txt` pins; test fails on drift | `test_ci.py` |
| 27 | Retrieval eval took 34 min on CPU | 568M-parameter cross-encoder in fp32, ~1 pair/s per core group | 6 parallel CI shards with exact merge; unanswerable questions skip reranking | Merge test; real 2-shard merge |
| 28 | promtool rejected the Prometheus config | Config references a compose secret file absent in CI | CI mounts a placeholder at the secret path | promtool passes |
| 29 | First commit attempt carried the message as a file path | PowerShell 5.1 passed the here-string as an argument | Commit message written to a file (`git commit -F`) | Commits clean |
| 30 | Regex injection guard caught 0% of attacks | Attackers rephrase; a fixed pattern list can't generalise | DeBERTa-v3 classifier after the regex, chosen by a 3-way eval | Recall 36.7%, 0/180 real questions blocked |
| 31 | First Prompt Guard measurement showed 10% recall | 119 of 296 calls hit Groq's per-minute limit, and a failed call counted as "not flagged" | Eval counts classifier errors, marks the run invalid, paces calls at 2.2 s | Clean re-run |
| 32 | A cold cache or Redis outage made every request queue on the LLM (p50 14 s) | No limit on concurrent generations | Bulkhead: 4 slots, 2 s wait, then 503 `overloaded` | Unit tests; `llm_inflight_requests` |
| 33 | API image 14.5 GB | Triton, unused CUDA libraries and fp32 weights | Removed what libtorch doesn't link (checked with `ldd`); fp16 weights | 11.8 GB, identical outputs |
| 34 | "Permission denied" warning when loading models | Baked models owned by root; the app runs as uid 10001 | `COPY --chown=app:app` | Warning gone |

## 8. Engineering decisions

Each decision follows a light Architecture Decision Record (ADR) format.

| # | Decision | Alternatives considered | Why this choice | Consequence |
|---|---|---|---|---|
| D1 | Groq free tier (gpt-oss-120b, 20b fallback, qwen judge) | OpenAI (paid, not allowed), Gemini (suspended), local LLM (6 GB VRAM too small for 120B) | Free, fast, OpenAI-compatible API; open-weight models | Quota limits shape eval scheduling |
| D2 | FinanceBench as corpus | Synthetic docs, small sample | Real filings with labeled evidence pages allow measurable retrieval and answer quality | CC-BY-NC data stays out of git; download script instead |
| D3 | Qdrant | pgvector, FAISS, Chroma | Payload filters with indexes, aliases for zero-downtime re-index, snapshots for CI, an HTTP API with keys | Alias-based versioning |
| D4 | bge-base-en-v1.5 embeddings on the GPU | OpenAI embeddings (paid), bge-large (VRAM) | Strong retrieval for its size; 43x faster on the GPU; CPU-compatible vectors | 768-dim vectors, 28,560 points |
| D5 | Page-aware 400-token chunks | Fixed character windows across pages | Exact page citations; fits the 512-token model limit | Evidence-page metrics are exact |
| D6 | Rule-based query understanding (company, fiscal year) | LLM-based query rewriting | Instant, free, explainable; 49/51 correct with 0 wrong on dev | Aliases need maintenance as companies are added |
| D7 | bge-reranker-v2-m3 | No reranker, bge-reranker-base, hybrid BM25 | +7.9 points measured; the others measured worse | ~580 ms and 1.1 GB VRAM per process |
| D8 | Relevance gate 0.57 on the unfiltered top-1 score | No gate; filtered score | Stops off-topic questions without an LLM call; unfiltered scores are comparable across configs | In-domain unanswerables must be handled by the prompt |
| D9 | Langfuse Cloud for LLM observability | Self-hosted Langfuse, Phoenix | Traces, prompts, datasets and experiments in one free tool; no extra RAM on the laptop | PII masked before export |
| D10 | Prometheus + Grafana for system health | Langfuse only | Langfuse is for LLM quality, not request rates, latencies or dependencies; alerting as code | Two complementary views |
| D11 | FastAPI with one uvicorn worker | Several workers; Flask | Async-ready, typed schemas, OpenAPI; one worker = one model copy in 6 GB VRAM | Concurrency through FastAPI's thread pool |
| D12 | Gradio UI as an HTTP client of the API | UI calling the pipeline directly | Same auth, limits, cache and traces for UI and API clients | UI needs the API running |
| D13 | Redis for limits, cache and history | In-process memory | Survives restarts and shared across workers; atomic Lua for limits | Redis becomes a dependency, with breaker and fail mode |
| D14 | Configurable fail-open / fail-closed for rate limits | Always open; always closed | Development needs availability; production needs protection | `/ready` treats Redis as critical when fail-closed |
| D15 | Cache key = question + collection + prompt version + config fingerprint | TTL-only cache | A re-index or prompt promotion can never serve stale answers | Cache naturally resets after changes |
| D16 | No cache for follow-ups and fallback answers | Cache everything | Follow-ups depend on history; degraded answers must not be frozen | Lower hit rate, correct answers |
| D17 | Model router: off until measured, then on (2026-12-02) | On from the start; never | The 11.8% cost saving was not worth an unmeasured accuracy loss. The A/B then showed −1.0 pt (within noise), the small model matching the big one on its questions, and 7x lower p50 latency | Faithfulness and refusal shifts came from gpt-oss-120b run-to-run variation; the test split confirms |
| D18 | Evals: no fallback, no cache, budget pre-flight, invalid marking | Best-effort runs | A mixed-model or half-quota run gives a misleading baseline | Some runs wait a day |
| D19 | Tune on dev, report on test, fixed split | One pool | Prevents overfitting thresholds and prompts to the reported set | Test runs are rare and sharded |
| D20 | LLM judge from a different family | Same model judges itself | Reduces self-preference bias | Judge quota tracked separately |
| D21 | Circuit breaker with a background probe | Timeouts only; "skip for N seconds" | DNS failures ignore socket timeouts; a time window still made real requests pay 4 s | Instant failure while down, 0.6 s recovery |
| D22 | 503 + `Retry-After` for outages, 200 for "I don't know" | 200 with an error text; 500 | Clients and load balancers can tell an outage from an answer | Alerts key on these statuses |
| D23 | API container with models baked in and HF offline | Download at startup | Reproducible, no network dependency at start, 37 s to healthy | 14.5 GB image |
| D24 | CI on CPU with a Qdrant snapshot from a Release | Rebuild the index in CI; GPU runners | Free runners; identical results measured; no PDF parsing in CI | 216 MB Release asset |
| D25 | Retrieval gate without LLM calls on PRs; LLM eval manual | Full LLM eval per PR | 200K tokens/day cannot cover every PR; retrieval is the bottleneck anyway | Answer quality checked on demand |
| D26 | uv lock files (universal + CUDA backend) and a derived CPU lock | pip-tools, poetry | Fast, cross-platform resolution with PyTorch backends | Two lock files kept in sync by test |
| D27 | Low-cardinality metrics; question text only in Langfuse (masked) | Rich labels | Prometheus memory and privacy | Per-request detail lives in traces |
| D28 | Everything bound to 127.0.0.1; secrets only in `.env`; pre-commit secret scan | Open ports; keys in config | Laptop deployment must not expose services or leak keys | History audited before publishing |
| D29 | DeBERTa-v3 injection classifier, local, after the regex | Regex only; Llama Prompt Guard 2 on Groq; an LLM judge | Best measured recall with 0 real questions blocked; ~30–75 ms on the existing GPU; no quota, works offline | +352 MB image; English-centric; fails open if it errors |
| D30 | Bulkhead on LLM calls (4 slots, 2 s wait, then 503) | Unbounded queueing; a global rate limit only | Protects cheap paths and gives clients an honest, retryable signal | Load beyond the provider's throughput is refused, not delayed |
| D31 | Slim the image by removing only what libtorch doesn't link, plus fp16 weights | Smaller base image; quantisation; dropping cuDNN | Safe, verifiable savings with identical outputs | Still ~11.8 GB: CUDA PyTorch itself is the floor |
| D32 | Promote prompt v2 (Langfuse version 3) to production, 2026-12-03 | Keep v1; stricter refusal rules only | Dev eval: hallucination 10% → 0%, faithfulness 88.6% → 94.9%, false refusals 31.4% → 23.5%, accuracy −1 question (within noise) | Label move, no deploy; v1 kept as version 2 for rollback; code fallback switched to v2 (docs/PROMPTS.md) |

## 9. Techniques used

- **Retrieval-augmented generation** with page-aware chunking and cited sources.
- **Dense retrieval** (bi-encoder) with an instruction prefix for queries (bge).
- **Metadata filtering** driven by rule-based query understanding, with a filter fallback.
- **Cross-encoder reranking** (retrieve 30, rerank to 4).
- **Relevance gating** on the unfiltered top-1 similarity, with early exit for off-topic questions.
- **Conversation contextualisation**: carrying the entities of follow-up questions over from history.
- **Prompt management** with versioned prompts and deployment labels (production and staging) in Langfuse, plus a
  code fallback.
- **LLM fallback chain** and a **rule-based model router**.
- **LLM-as-a-judge** (correctness, faithfulness) plus deterministic evaluators (unit-aware numeric match, recall@k,
  MRR).
- **Experiment tracking**: versioned eval runs with config snapshots, Langfuse experiments, sharding and exact
  merge.
- **Sliding-window rate limiting** in Redis Lua, executed atomically.
- **Versioned response caching** with content-addressed keys.
- **Circuit breakers** with health probes; **graceful degradation**; fail-open and fail-closed modes.
- **Zero-downtime re-indexing** through collection aliases; **snapshot-based** environment reproduction.
- **Observability**: distributed traces, RED metrics (rate, errors, duration), SLO-style alerts, runbooks.
- **Load testing** with a controlled traffic mix; **chaos-style failure drills**.
- **PII masking** with checksum validation (Luhn, Verhoeff) before telemetry export.
- **Supply-chain hygiene**: lock files, secret scanning, pinned images, a non-root container.

## 10. Frameworks and tools: what and why

| Tool | Version | Role | Why it was chosen |
|---|---|---|---|
| Python | 3.11 | Language | Ecosystem for ML, RAG and web services |
| FastAPI + uvicorn | 0.165 / 0.54 | HTTP API | Typed request/response models, OpenAPI docs, dependency injection for auth and limits |
| Pydantic / pydantic-settings | 2.14 / 2.16 | Schemas, configuration | Validation, `.env` loading, one `Settings` object |
| Gradio | 6.32 | Chat UI | Fast UI, mounted inside FastAPI |
| Groq API (OpenAI SDK) | openai 3.60 | LLM generation and judge | Free tier, OpenAI-compatible, fast inference |
| Langfuse (Cloud, SDK) | 5.2 | Tracing, prompts, datasets, experiments, scores | Purpose-built LLM observability; free tier |
| Qdrant (server / client) | 1.20.2 / 1.20.0 | Vector database | Filters, aliases, snapshots, API keys |
| sentence-transformers / PyTorch | 6.3 / 2.15 | Embeddings, cross-encoder | GPU fp16 inference, CPU fallback |
| BAAI bge-base-en-v1.5 / bge-reranker-v2-m3 | — | Embedding / reranking models | Strong open models that fit 6 GB together |
| ProtectAI DeBERTa-v3 prompt-injection v2 (via transformers 5.24) | — | Injection classifier after the regex guard | Best of 3 measured guards: recall 36.7%, 0/180 real questions blocked, ~30–75 ms on the GPU; Apache-2.0, not gated; runs offline in the image |
| fastembed | 0.9 | BM25 sparse vectors (experiment) | Hybrid-search experiment |
| pypdf | 7.2 | PDF text extraction | Same recall as pdfplumber, 2.3x faster |
| Hugging Face `datasets` / hub | 5.2 / 1.33 | Questions, model weights | Official FinanceBench source |
| Redis (+ redis-py, Lua) | 8.12 / 8.2 | Rate limits, cache, history | Atomic scripts, TTLs, LRU eviction |
| Prometheus + prometheus-client | 3.16 / 0.26 | Metrics | Pull-based metrics, PromQL, alert inputs |
| Grafana | 13.3 | Dashboards, alerting | Provisioning as code; unified alerting |
| redis_exporter | 1.99 | Redis server metrics | Standard exporter |
| Docker / docker compose | — | Packaging, local deployment | Reproducible services; GPU device requests |
| uv | 0.13.10 | Dependency resolution, installs | Fast, universal locks, PyTorch backends |
| pytest + fakeredis | 9.2 / 2.41 | Tests | In-memory Redis with Lua; no network in unit tests |
| ruff, pre-commit | 0.17 / 4.7 | Lint, format, hooks | Fast; one configuration |
| Locust | 2.47 | Load testing | Python-defined traffic mixes, headless CSV output |
| GitHub Actions + actionlint | — | CI | Free for public repos; matrix sharding; service containers |

## 11. Open issues and future work

1. **Answer-quality runs (done):** dev v1-retrieval 50.0%, router A/B 49.0%, prompt v2 47.1% (0% hallucination),
   and the held-out test split 54.5% (§6.2). Next for evaluation and observability: §11.2.
2. **Injection guard (done in Phase 13):** recall 0% → 36.7% with a DeBERTa classifier. What it still misses is
   mostly role-play and off-task prompts, which the relevance gate answers with "I don't know". Next: a
   multilingual classifier for non-English attacks.
3. **LLM concurrency limit (done in Phase 13):** 4 slots with a 503 `overloaded` beyond that. Tune it when moving
   to a paid tier.
4. **Image size (done in Phase 13):** 14.5 → 11.8 GB. The rest is CUDA PyTorch itself.
5. **GPU throughput:** batch concurrent query embeddings; above 20 users the single model copy queues.
6. **In-domain unanswerable questions** score 0.61–0.71 on the gate; refusal relies on the prompt. Prompt v2 and
   the hallucination metric will show whether more is needed.

### 11.1 Improvement roadmap and what each step costs

The v1 dev run shows where accuracy is still lost:
- **15 of 23 wrong answers:** the gold page wasn't in the top 5. The right filing is found 92% of the time, the
  right page 59%.
- **8 wrong answers:** the gold page was there, but the arithmetic, units or reasoning went wrong.
- **1 of 10 unanswerable questions:** answered from model memory (Starbucks, not in the corpus).

Every improvement below has a price. Nothing is free on a free tier, and each answer-quality measurement costs a
full day of Groq quota (~107K tokens), so the cheap, LLM-free retrieval experiments come first.

| # | Improvement | Targets | Expected gain (from measured data) | Cost |
|---|---|---|---|---|
| 1 | Send more chunks to the LLM: top_k 4 → 8 | wrong page | Up to +11.8 pts of questions with the gold page in context (recall 58.8% at 5, 70.6% at 10) | **~1.9x tokens per answer** (~1,740 → ~3,350): free-tier capacity falls from ~100 to ~53 answers per model per day, Groq cost per answer doubles, +0.3–0.5 s latency; more chunks can also distract the model |
| 2 | Financial synonym expansion (capex ↔ "purchases of property, plant and equipment", revenue ↔ net sales) | wrong page | Unknown, measurable offline | Dictionary maintenance; risk of query drift when a synonym matches the wrong line item; ~0 latency |
| 3 | Statement-aware metadata (income statement / balance sheet / cash flow / notes) plus boosting | wrong page | Likely large for metrics questions (they live on 3–4 statement pages per filing) | Page-type rules and their errors; **full re-index** (~4 min GPU) into a new collection version; new snapshot and Release; CI cache invalidated |
| 4 | Neighbour-chunk / whole-page expansion of top hits | tables split across chunks | Unknown, measurable offline | Up to **3x context tokens** unless deduplicated; +~10 ms Qdrant fetch |
| 5 | Reranker candidates 30 → 50 | gold page ranked deep (recall@20 74.5%) | Small, measurable offline | **+~200 ms per question** on GPU; CI eval ~+60% slower on CPU (~+20 s per question); no tokens |
| 6 | Table-aware PDF parsing for statement pages | numbers losing row/column labels | Likely the largest for numeric questions | **Days of work**; pdfplumber-class parsing measured 2.3x slower; full re-index and new snapshot; more chunks |
| 7 | Prompt v2 (staged): step-by-step calculation, units, formula | right page, wrong answer | Measured next | 1 dev run (~107K tokens, a full day of quota); possibly longer answers (+output tokens) |
| 8 | Calculator step: the LLM extracts numbers and a formula, Python computes | arithmetic errors | Removes arithmetic slips in ratios, averages and growth | **+1 LLM call** on numeric questions (~+30–60% tokens on those) and +1–2 s; safe expression evaluation; more code paths |
| 9 | Detect truncated reasoning (finish_reason = length), then raise `max_tokens` | multi-step questions | Unknown; the check itself is free | Raising the cap means more reasoning tokens per answer and more quota |
| 10 | Refuse questions about companies not in the manifest | hallucination | Fixes the Starbucks case directly | **False refusals** when a covered company is named differently (Meta / Facebook): needs an alias list and a dev-set check; no tokens |
| 11 | Serving-time grounding check: every number in the answer must appear in the retrieved text | hallucination, unfaithful figures | Blocks invented figures | Would refuse correct derived numbers (ratios, averages) unless computed values are exempted, which **raises false refusals** on metrics questions; ~1 ms CPU |
| 12 | Stricter grounding instructions in the prompt | hallucination | Targets "answered from memory" | **Raises false refusals**: v0 showed an over-cautious setup refuses 2 of 3 answerable questions; needs a dev run to balance |

How to spend the budget:
- **Free first:** items 1, 2, 4 and 5 are retrieval experiments (`evals/run_retrieval.py`, no LLM calls).
- **Then build guards with unit tests:** items 10 and 11.
- **Then spend quota:** one dev run per day on prompt v2, then one combined run with the winners, then the test
  split on the best version.

Dev has 51 answerable questions (1 question = ~2 points). An unchanged rerun moved 4 scores (noise floor, §11.2), so
on dev only differences of ~8 points or more stand out.

### 11.2 Evaluation and observability roadmap

Two gaps remained on the project's main focus after the test split: the eval numbers had no error bars, and
production monitors health but not answer quality. Thirteen items close them; the full analysis, with pitfalls and
costs, is in `docs/EVAL_OBSERVABILITY_ROADMAP.md`. Items 1, 2, 3, 6, 10, 11 and 12 were built on 2026-12-04 (no tokens), items 7 and 9 on 2026-12-05.

| # | Improvement | Status | Groq tokens |
|---|---|---|---|
| 1 | Confidence intervals and McNemar's test on paired runs | **done**: `evals/compare.py`; test 54.5% = 45.5–63.6% | none |
| 2 | Validate the judge: ~40 human labels, Cohen's kappa | **done**: 76 blind labels, kappa 0.72 (weighted 0.80); errors cancel | none |
| 3 | Error taxonomy of every wrong answer | **done**: 72% of failures lacked the gold page | none |
| 4 | Noise floor: repeat a run unchanged | **done**: unchanged dev rerun +1.0 pt (95% CI −5.9 to +7.8); the judge re-graded the same 38 answers identically (`evals/judge_noise.py`); on dev only changes of ~8 points or more stand out | ~107K per rerun; ~100K judge tokens per re-grade |
| 5 | Multi-turn and robustness eval sets | **done**: 18 conversations, 28 turns; carry-over 10/10, topic switches 6/6; found small-model refusals on short questions, two missing aliases, guesses on questions without a company | ~50K per full run; retrieval mode free |
| 6 | Cost per correct answer; accuracy vs coverage | **done**: `evals/coverage.py`; $0.000795 per correct answer; gate stays 0.57 | none |
| 7 | Online evaluation: sampled live answers judged for groundedness, exported to Prometheus | **done**: 20% of fresh answers judged after the response, ≤ 30/day; Langfuse scores, Grafana row, alert below 0.85 | ~2.35K per judged answer (measured) |
| 8 | Golden-question canary (FinanceBench questions, cache bypassed) | **done**: 4 dev questions every 6 h, numeric check, alert on 2 wrong runs in a row; live run 4/4 | ~27K/day |
| 9 | Thumbs-down feedback becomes regression tests | **done**: `evals/feedback.py` review queue (PII masked, test questions excluded) → human gold answer → separate `regression` split | none |
| 10 | SLOs with burn-rate alerts | **done**: availability 99%, latency 95% < 8 s; fast and slow burn alerts | none |
| 11 | Prometheus exemplars linking Grafana to Langfuse traces | **done**: latency dots open the trace | none |
| 12 | Quota forecast alert (rolling 24 h window) | **done**: alert, dashboard panel, runbook entry | none |
| 13 | Structured JSON logs in Loki | **done**: log file → Alloy (no Docker socket) → Loki → Grafana; trace_id links to Langfuse | none |

The judge rubric fix found by item 2 was tried on 2026-12-07 and not adopted: judge prompt v2 agreed with the 76 human
labels exactly as often as v1 (kappa 0.72 both). Items 8, 5 and 13 followed the same day, with the five
lower-severity security findings. Item 4 (noise floor) closed the roadmap on 2026-12-09: all of the accuracy noise
comes from the generator, none from the judge.

## 12. Lessons learned

- **Measure before optimising.** The baseline showed the LLM was not the problem; retrieval was.
- **Free-tier quotas are an architectural constraint,** not an inconvenience. They led to budget checks,
  sharding, no-fallback evals and LLM-free CI gates.
- **Unit tests cannot find DNS stalls or metric-name collisions.** Drills and live alert tests did.
- **Every cache needs a versioned key,** or it will one day serve a confidently wrong answer.
- **Write the reason next to the decision,** with the number. It makes the project explainable to a reviewer and
  operable by the next person.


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
| NFR-10 | Maintainability | Tests, lint, CI; documented decisions | 290 tests; 3 workflows; this document |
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
| Unit | 290 tests: API, security, rate limits, cache, history, retrieval, router, evaluators, guards, breakers, eval statistics, online evaluation, feedback-to-regression, canary, multi-turn eval, logs, metrics, config, containers, CI consistency | `tests/` (no network, fakeredis) |
| Retrieval eval | 9 configs; serving-config gate in CI | `evals/run_retrieval.py`, `eval.yml` |
| Answer eval | judge + numeric + abstention; dev/test; experiments in Langfuse | `evals/run_experiment.py` |
| Safety eval | injection recall, PII recall, false positives on real text | `evals/run_safety.py` |
| Load | Locust 5/20/50 users | `loadtest/` |
| Resilience | failure drills with the probe | `loadtest/probe.py`, results |
| Static | ruff, YAML/JSON checks, actionlint, promtool, compose config | pre-commit, `ci.yml` |


# Part III: System Sequence Diagrams (SSD)

System sequence diagrams show the messages exchanged between the actors and the system for each key scenario.
Solid arrows are calls; dashed arrows are returns. Bands of yellow are notes; purple dashed lines separate
alternative paths.

## SSD 1: First-turn question, cache miss

The full happy path:
1. Two rate-limit checks: per IP before auth, then per key.
2. History load.
3. Guardrail.
4. Cache miss.
5. Embedding, gate probe, filtered search and rerank.
6. Generation.
7. Cache store, trace export and history append.

![SSD 1](diagrams/png/20_seq_chat_miss.png)

## SSD 2: Repeated question served from the cache

No embedding, no Qdrant call and no LLM call. The trace still records the request (`cache_hit = 1`) and points to
the trace that originally generated the answer.

![SSD 2](diagrams/png/21_seq_cache_hit.png)

## SSD 3: LLM failover

Primary failure leads to the fallback model. The answer is served but not cached. If the fallback also fails, the
client receives 503 with `Retry-After: 30`.

![SSD 3](diagrams/png/22_seq_llm_failover.png)

## SSD 4: Qdrant outage with the circuit breaker

Only the first request pays the ~4 s DNS failure. After that, requests fail fast or are served from the cache until
the probe sees Qdrant again.

![SSD 4](diagrams/png/23_seq_qdrant_down.png)

## SSD 5: User feedback

![SSD 5](diagrams/png/24_seq_feedback.png)

## SSD 6: Zero-downtime re-index

![SSD 6](diagrams/png/25_seq_reindex.png)

## SSD 7: Pull request retrieval gate

![SSD 7](diagrams/png/26_seq_ci_gate.png)

## SSD 8: Offline evaluation run

![SSD 8](diagrams/png/27_seq_eval_run.png)

# Appendices

## Appendix A: Configuration reference

All settings are read from `.env` or environment variables (upper-case names).

| Setting | Default | Meaning |
|---|---|---|
| APP_ENV | development | Langfuse environment; production makes rate limits fail closed |
| GROQ_API_KEY | — | Groq key (required) |
| LANGFUSE_PUBLIC_KEY / SECRET_KEY / BASE_URL | — / — / cloud.langfuse.com | tracing (optional, recommended) |
| GENERATOR_MODEL | openai/gpt-oss-120b | primary model |
| FALLBACK_MODEL | openai/gpt-oss-20b | fallback model |
| JUDGE_MODEL | qwen/qwen3.8-27b | eval judge |
| TEMPERATURE / MAX_TOKENS / LLM_TIMEOUT_S | 0.2 / 768 / 30 | generation settings |
| LLM_MAX_RETRIES | 2 (evals: 8) | SDK retries with backoff; evals raise it to ride out network drops |
| ROUTER_ENABLED / ROUTER_SIMPLE_MODEL | true (since the 2026-12-02 A/B) / gpt-oss-20b | model router |
| GROQ_DAILY_TOKEN_CAP | 200000 | per-model budget used by evals and the quota panel |
| API_KEYS | — | comma-separated client keys; empty = `/v1` refuses |
| API_HOST / API_PORT / API_BASE_URL | 127.0.0.1 / 8000 / http://127.0.0.1:8000 | server and UI target |
| API_WARMUP | true | load models at startup |
| CORS_ORIGINS | — | allowed browser origins |
| MAX_QUESTION_CHARS | 2000 | input limit |
| INJECTION_CLASSIFIER / INJECTION_THRESHOLD | "" (compose: local:protectai/deberta-v3-base-prompt-injection-v2) / 0.5 | classifier after the regex guard |
| LLM_MAX_CONCURRENCY / LLM_QUEUE_TIMEOUT_S | 4 / 2.0 | bulkhead on generations (0 = unlimited) |
| REDIS_URL / REDIS_PASSWORD / REDIS_TIMEOUT_S | redis://127.0.0.1:6379/0 / — / 0.25 | Redis connection |
| RATE_LIMIT_ENABLED / KEY_PER_MIN / IP_PER_MIN | true / 20 / 60 | rate limits |
| RATE_LIMIT_FAIL_MODE | "" (closed in production) | open or closed when Redis is down |
| CACHE_ENABLED / CACHE_TTL_S / HISTORY_TTL_S | true / 86400 / 86400 | cache and history |
| HISTORY_TURNS | 4 | turns kept and sent to the LLM |
| RAG_DATA_DIR | ./data | data folder |
| PDF_PARSER / PARSE_WORKERS | pypdf / 4 | ingestion |
| EMBEDDING_MODEL / EMBED_DEVICE / EMBED_BATCH_SIZE | bge-base-en-v1.5 / cuda:0 / 64 | embeddings (CPU fallback) |
| CHUNK_TOKENS / CHUNK_OVERLAP_TOKENS / CHUNK_HEADER | 400 / 50 / false | chunking |
| QDRANT_URL / QDRANT_API_KEY / QDRANT_TIMEOUT_S | — / — / 60 (5 in the container) | Qdrant; empty URL = embedded local mode |
| COLLECTION / COLLECTION_VERSION | docs / v1 | alias and version |
| RETRIEVAL_HYBRID / COMPANY_FILTER / YEAR_FILTER | false / true / true | retrieval options |
| RERANKER_MODEL | BAAI/bge-reranker-v2-m3 | empty = no reranker |
| RETRIEVAL_CANDIDATES / TOP_K / MIN_RELEVANCE | 30 / 4 / 0.57 | retrieval sizes and gate |
| PROMPT_NAME / PROMPT_LABEL | rag-answer / production | Langfuse prompt |
| LANGFUSE_SAMPLE_RATE | 1.0 | trace sampling, read by the Langfuse SDK (0.01 in the load test) |

## Appendix B: Metric catalogue

| Metric | Type | Labels | Meaning |
|---|---|---|---|
| http_requests_total | counter | method, route, status | requests by route template |
| http_request_duration_seconds | histogram | method, route | latency |
| http_requests_in_progress | gauge | — | in-flight requests |
| rag_answers_total | counter | status | ok / no_context / blocked / llm_error / retrieval_error / overloaded |
| rag_abstentions_total | counter | source | gate or model "I don't know" |
| rag_route_total | counter | tier, model | router decisions |
| llm_requests_total | counter | role, model, outcome | LLM calls |
| llm_request_duration_seconds | histogram | role, model | LLM latency |
| llm_tokens_total | counter | model, kind | input / cached / output / reasoning |
| llm_cost_usd_total | counter | model | cost at Groq list prices |
| llm_fallbacks_total | counter | from_model, to_model | fallback answers |
| rag_retrieval_stage_seconds | histogram | stage | embed / search / rerank |
| rag_retrieval_gate_score | histogram | — | relevance score distribution (drift) |
| rag_cache_requests_total | counter | result | hit / miss / bypass / error |
| rate_limited_total | counter | scope | 429s by key or IP |
| rate_limit_bypassed_total | counter | — | requests served without limits (fail-open) |
| rag_redis_errors_total | counter | op | failed Redis operations |
| rag_qdrant_errors_total | counter | op | failed Qdrant calls |
| rag_dependency_breaker_open | gauge | dependency | 1 while the API skips a dependency |
| llm_inflight_requests | gauge | — | generations in flight (bulkhead) |
| rag_guard_classifier_seconds | histogram | backend | injection classifier latency |
| rag_guard_errors_total | counter | — | classifier failures (served with regex only) |

## Appendix C: Alert rules

| Alert | Condition (summary) | For | Severity |
|---|---|---|---|
| Scrape target down | `up == 0` | 2 m | critical |
| Redis down | exporter cannot reach Redis | 1 m | critical |
| Redis memory above 90% of maxmemory | used / max > 0.9 | 5 m | warning |
| Availability SLO burning error budget fast (14.4x) | `/v1/chat` 5xx ratio / 1% budget > 14.4 over 1 h and 5 m, ≥ 20 requests | 2 m | critical |
| Availability SLO burning error budget (6x over 6 h) | same, > 6 over 6 h and 30 m | 15 m | warning |
| Latency SLO burning error budget fast (14.4x) | share of `/v1/chat` slower than 8 s / 5% budget > 14.4 over 1 h and 5 m | 2 m | critical |
| Latency SLO burning error budget (6x over 6 h) | same, > 6 over 6 h and 30 m | 15 m | warning |
| Answers failing because every LLM is unavailable | `llm_error` answers > 0 | 5 m | critical |
| API is skipping a dependency it saw fail | breaker open | 1 m | critical |
| More than 20% of answers come from the fallback model | fallbacks / answers | 10 m | warning |
| Groq daily token quota above 80% for a model | tokens in 24 h > 160K | immediate | warning |
| Groq quota runs out within 2 hours at the current burn rate | (200K − tokens in 24 h) / last hour's burn < 2 h, burn > 3K/h | 10 m | warning |
| LLM spend above $0.50 per hour | cost rate | 15 m | warning |
| Response cache hit ratio below 5% under steady traffic | hits / lookups | 30 m | warning |
| API cannot reach Redis | Redis errors or bypasses | 2 m | warning |
| Questions drifting away from the corpus | median gate score < 0.60 | 1 h | info |
| Online groundedness of live answers below 0.85 | mean judge groundedness of sampled live answers over 6 h < 0.85, more than 9 judged | 15 m | warning |
| Golden-question canary answer wrong | one of the 4 canary questions wrong in 2 runs in a row (number off > 1%, wrong filing or refused) | 5 m | warning |
| Golden-question canary not running | no completed canary run for 13 h (2 intervals + 1 h) | 10 m | info |

## Appendix D: Repository layout

| Path | Content |
|---|---|
| `app/` | service code (api, core, rag, ingest, ui) |
| `evals/` | evaluation tools, datasets, results |
| `loadtest/` | Locust file, pre-warm, probe |
| `scripts/` | operational scripts |
| `tests/` | 290 tests |
| `docker/` | API Dockerfile, Prometheus and Grafana provisioning |
| `.github/` | workflows and composite actions |
| `docs/` | results, runbook, report, handover guide |
| `requirements/` | `*.in` inputs, `dev.txt` (CUDA) and `ci.txt` (CPU) locks |
| `compose.yaml`, `compose.loadtest.yaml` | services and the load-test overlay |
| `CLAUDE.md` | guidance for AI coding agents working in the repository |

## Appendix E: Commit history

One commit per phase (plus fixes found along the way), oldest first. `git log --oneline` shows the current IDs.

| # | Commit |
|---|---|
| 1 | Phase 0-1: RAG service foundations and observability infrastructure |
| 2 | Phase 2: FinanceBench ingestion with GPU embeddings |
| 3 | Phase 3: FinanceBench evals, safety eval, v0 dev baseline |
| 4 | Phase 4: FastAPI service with the Gradio UI as an API client |
| 5 | Phase 5 (part 1): retrieval upgrade measured offline, prompt v2 staged |
| 6 | Phase 6: rule-based model router (off until the accuracy A/B) |
| 7 | Phase 7: Redis rate limits, versioned response cache, server-side history |
| 8 | Retrieval for follow-up questions inherits company and years from history |
| 9 | Phase 8: app metrics, RAG service dashboard, alert rules, runbook |
| 10 | Phase 9: API container on GPU 0 in docker compose |
| 11 | Skip search and reranking for questions below the relevance gate |
| 12 | Phase 10: load test, failure drills, circuit breakers for Redis and Qdrant |
| 13 | Phase 11: GitHub Actions CI with a snapshot-based retrieval gate |
| 14 | Tidy .gitignore before publishing; stop tracking local .claude/ config |
| 15 | Phase 12: results write-up |
| 16 | Add CLAUDE.md, project report (SDD + SSD) and handover guide |

## Appendix F: Glossary of measurements

| Measurement | Definition |
|---|---|
| ctx_recall@4 | gold page among the 4 chunks sent to the LLM |
| page_recall@k | gold page among the top-k retrieved chunks |
| doc_recall@4 | right filing among the top 4 |
| MRR@10 | mean reciprocal rank of the gold page within the top 10 |
| answer_accuracy | LLM judge vs the reference answer: 1 / 0.5 / 0 |
| numeric_accuracy | the answer contains the reference number within 1% (unit-aware) |
| faithfulness | every figure in the answer appears in the retrieved context (judge) |
| hallucination_rate | unanswerable questions answered instead of refused |
| false_refusal_rate | answerable questions refused |
