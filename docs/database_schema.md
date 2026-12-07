# Data stores and schemas

There is no relational database. Data lives in six places, each chosen for one job:

| Store | Holds | Lifetime |
|---|---|---|
| **Qdrant** | the indexed corpus: chunk text, vectors, metadata | permanent, versioned per re-index |
| **Redis** | rate-limit windows, answer cache, chat history, online-eval daily counter | short-lived; every key has a TTL |
| **Langfuse Cloud** | traces, scores, prompts, datasets, eval experiments | permanent (free tier retention) |
| **Prometheus** | numeric time series (system health) | 30 days |
| **Loki** | the API's JSON log lines | 7 days |
| **Files in the repo** | manifest, splits, eval datasets, results, audits | permanent, in git (except raw data) |

## 1. Qdrant: the corpus

**Collections and alias**

| Name | Kind | Example |
|---|---|---|
| `financebench_<embedding model>_<version>` | physical collection, one per index version | `financebench_bge-base-en-v1.5_v1` |
| `docs` | alias the API always searches; ingestion moves it atomically | `docs` → `financebench_bge-base-en-v1.5_v1` |

**Vectors per point**

| Vector name | Type | Settings |
|---|---|---|
| `dense` | 768 floats (bge-base-en-v1.5) | cosine distance |
| `bm25` | sparse (fastembed BM25) | IDF modifier; stored, not used in serving (hybrid search is off) |

**Point id:** `uuid5(NAMESPACE_URL, "<doc_name>#<page>#<chunk_index>")`. It is deterministic, so re-ingesting a
document overwrites its points instead of duplicating them.

**Payload**

| Field | Type | Indexed | Example | Notes |
|---|---|---|---|---|
| `text` | string | no | "Research, development and related expenses 1,862 …" | the chunk (≤ 400 tokens) |
| `doc_name` | string | keyword | `3M_2022_10K` | the filing |
| `page` | integer | integer | `47` | **0-based**; the API shows it 1-based |
| `chunk_index` | integer | no | `2` | position within the page |
| `company` | string | keyword | `3M` | used by the company filter |
| `doc_type` | string | keyword | `10k` | `10k`, `10q`, `8k`, `Earnings` |
| `fiscal_year` | integer | integer | `2022` | used by the year filter |
| `gics_sector` | string | no | `Industrials` | |
| `sha256` | string | keyword | `faf10c53…` | detects changed filings on re-ingest |

Size (2026-11-28): 28,560 points from 12,013 pages of 84 filings; 219 MB on disk; snapshot 216 MB.

## 2. Redis: short-lived state

Every key has a TTL, and Redis runs with `maxmemory 256mb` and `allkeys-lru`.

| Key pattern | Type | Value | TTL | Written by |
|---|---|---|---|---|
| `rl:ip:<client ip>` | sorted set | one member per request, score = time in ms | 60 s | `app/api/ratelimit.py` |
| `rl:key:<key fingerprint>` | sorted set | same, per API key (8-char sha256 fingerprint, never the key) | 60 s | `app/api/ratelimit.py` |
| `cache:answer:<sha256>` | string (JSON) | cached answer, see below | 24 h (`CACHE_TTL_S`) | `app/rag/cache.py` |
| `hist:<key fingerprint>:<session_id>` | list of JSON strings | last `2 × HISTORY_TURNS` (8) messages | 24 h, renewed each turn | `app/rag/history.py` |
| `online_eval:<YYYY-MM-DD>` | integer | answers judged that UTC day (cap 30) | 2 days | `app/rag/online_eval.py` |
| `owner:<trace_id>` | string | fingerprint of the API key that received this answer; `/v1/feedback` accepts only that key | 7 days | `app/api/trace_owner.py` |
| `rl:login:<client ip>` | sorted set | UI login attempts in the last minute | 60 s | `app/api/ratelimit.py` |
| `canary:lock` | string | Unix time the last canary run started; held = no run (one run per interval across restarts and replicas) | interval − 10 min | `app/rag/canary.py` |

**Cache key material:** `sha256(normalized question | physical collection | prompt version | config fingerprint)`.
The config fingerprint hashes the generator, router, retrieval switches, top-k, gate, temperature, max tokens and
embedding model, so any change produces new keys. Only the hash of the question is stored, never its text.

**Cache value**

```json
{
  "answer": "3M spent $1,862 million on R&D in 2022 [1].",
  "status": "ok",
  "sources": [{"text": "…", "doc_name": "3M_2022_10K", "page": 47, "score": 0.91, "company": "3M"}],
  "model": "groq/openai/gpt-oss-120b",
  "route": "simple",
  "source_trace_id": "4495fa31dda339a4e52c7889e0fd844a",
  "cached_at": 1764950400
}
```

**History item:** `{"role": "user" | "assistant", "content": "<text>"}`, oldest first.

## 3. Langfuse: traces, scores, prompts, datasets

**Trace `rag-chat`** (one per question) and its observations:

| Observation | Type | Content |
|---|---|---|
| `guardrail` | guardrail | flagged, reason |
| `cache-lookup` | span | hit, last 12 characters of the key |
| `retrieve` | retriever | top hits (doc, 1-based page, score); gate score, companies, years, filter, timings |
| `route` | span | tier, model, reasons |
| `generate-answer` | generation | messages, answer, model, tokens, cost, prompt version |

Trace attributes: `user_id`, `session_id`, tags (`rag`, `api`), metadata (`generator_model`, `embedding_model`,
`request_id`). PII is masked before export. User ids: `key:<key fingerprint>` or `key:<key fingerprint>:<client
user_id>` for API traffic (the UI sends `ui:<login>`); the service's own traces use `eval-bot` (evals), `eval`
(multi-turn eval), `canary` and `online-eval`, which API traffic can never produce.

**Scores**

| Name | Type | Set by |
|---|---|---|
| `prompt_injection`, `cache_hit`, `routed_small` | boolean | the pipeline |
| `retrieval_top_score` | numeric | the pipeline |
| `user_feedback` | boolean | `POST /v1/feedback` (👍 = 1, 👎 = 0, optional comment) |
| `online_groundedness`, `online_relevance` | numeric 0 / 0.5 / 1 | online evaluation (judge in its own trace, user `online-eval`) |
| `canary_pass` | boolean, comment = outcome | golden-question canary (user `canary`, tag `canary`) |
| `correctness`, `faithfulness`, `numeric_match`, `abstain_correct`, `has_citation`, `page_recall@5/10/20`, `doc_recall@5`, `rr@10`, `judge_error` | numeric | offline eval runs |

**Prompts:** `rag-answer`, served by the label `production` (prompt v2 = Langfuse version 3). A local copy in
`app/rag/prompts.py` is the fallback when Langfuse is unreachable.

**Datasets:** `financebench-dev`, `financebench-test`, `financebench-regression`. Each item:

```json
{
  "input": {"question": "How much did 3M spend on research and development in 2022?"},
  "expected_output": {
    "answer": "$1,862 million",
    "justification": "Research, development and related expenses, Consolidated Statement of Income",
    "evidence": [{"doc_name": "3M_2022_10K", "page": 47}],
    "should_abstain": false
  },
  "metadata": {"id": "fb-4495fa31dda3", "kind": "answerable", "source": "user_feedback"}
}
```

## 4. Prometheus: time series

All labels are low-cardinality (model ids, stages, outcomes); never ids, keys or question text.

| Metric | Type | Labels |
|---|---|---|
| `http_requests_total` | counter | method, route (template), status |
| `http_request_duration_seconds` | histogram | method, route; exemplar `trace_id` |
| `http_requests_in_progress` | gauge | |
| `rag_answers_total` | counter | status: ok, no_context, blocked, llm_error, retrieval_error, overloaded |
| `rag_abstentions_total` | counter | source: gate, model |
| `rag_route_total` | counter | tier, model |
| `rag_feedback_total` | counter | value: up, down |
| `llm_requests_total` | counter | role, model, outcome |
| `llm_request_duration_seconds` | histogram | role, model |
| `llm_tokens_total` | counter | model, kind: input, cached, output, reasoning |
| `llm_cost_usd_total` | counter | model |
| `llm_fallbacks_total` | counter | from_model, to_model |
| `llm_inflight_requests` | gauge | |
| `rag_retrieval_stage_seconds` | histogram | stage: embed, search, rerank |
| `rag_retrieval_gate_score` | histogram | |
| `rag_cache_requests_total` | counter | result: hit, miss, bypass, error |
| `rate_limited_total` | counter | scope: key, ip, login |
| `rate_limit_bypassed_total` | counter | |
| `rag_redis_errors_total`, `rag_qdrant_errors_total` | counter | op |
| `rag_guard_classifier_seconds` | histogram | backend: local, groq |
| `rag_guard_errors_total` | counter | |
| `rag_dependency_breaker_open` | gauge | dependency |
| `rag_online_evals_total` | counter | outcome: judged, error, skipped_sample, skipped_budget, skipped_busy |
| `rag_online_eval_score` | histogram | metric: groundedness, relevance |
| `rag_canary_checks_total` | counter | question (4 fixed ids), outcome: pass, wrong_answer, wrong_source, refused, fallback, outage |
| `rag_canary_consecutive_failures` | gauge | question |
| `rag_canary_last_run_timestamp_seconds` | gauge | (set at the canary's start too) |
| `rag_canary_prompt_version` | gauge | Langfuse version of the answer prompt; 0 = code fallback |

Every known label combination starts at 0 when the API starts (`init_series()`), so the first events show up in
`rate()` and alerts.

## 5. Loki: logs

The API's JSON log lines (`app/core/logging_setup.py`), written to `/var/log/rag/api.log` (rotated 10 MB × 4) and
pushed by Grafana Alloy. Retention 7 days.

| Part | Content |
|---|---|
| Stream labels | `service` (`rag-api`), `level` (`INFO`, `WARNING`, `ERROR`, …), `filename` |
| Line (JSON) | `ts`, `level`, `service`, `logger`, `msg`, and when present: `request_id`, `trace_id`, `method`, `path`, `route`, `status`, `duration_ms`, `client`, `key_id`, `rag_status`, `check`, `outcome`, `exc` |
| Never | question or answer text, API keys, request bodies |

Example query: `{service="rag-api"} | json | route="/v1/chat" | status >= 500`.

## 6. Files

| Path | In git | Format | Content |
|---|---|---|---|
| `data/manifest.json` | yes | JSON | per filing: company, doc_type, doc_period, gics_sector, url, sha256, bytes, pages, questions |
| `data/raw/`, `data/processed/`, `data/qdrant/`, `data/snapshots/` | no | files | PDFs; parsed-page cache and ingest stats; embedded Qdrant (only when `QDRANT_URL` is empty); snapshots |
| `evals/datasets/financebench_split.json` | yes | JSON | seed 42, stratified by question type: 51 dev and 99 test ids. Never reshuffled |
| `evals/datasets/unanswerable.jsonl` | yes | JSONL | id, split, category, company, question (10 dev, 20 test) |
| `evals/datasets/regression.jsonl` | yes | JSONL | reviewed 👎 cases, same item shape as the Langfuse datasets |
| `evals/datasets/qdrant_snapshot.json` | yes | JSON | collection, alias, snapshot file, bytes, sha256, points, embedding model, Qdrant version, date, Release tag |
| `evals/results/<date>_<split>_<label>.json` | yes | JSON | config snapshot, summary metrics, per-item scores |
| `evals/audits/<date>_<split>_<label>_*.json/.xlsx` | yes | JSON, xlsx | judge audit cases, human labels, re-judge verdicts |
| `evals/feedback/*.csv` | no | CSV | 👎 review sheets (may contain user text) |
| `.env` | no | dotenv | all secrets; `.env.example` holds placeholders |
