# User flows

The paths each kind of user takes through the system, step by step. Users are described in [prd.md](prd.md); the
HTTP details are in [api_documentation.md](api_documentation.md).

## 1. Analyst: ask a question in the chat UI

```mermaid
flowchart TD
    A0[Open http://127.0.0.1:8000/ui] --> A[Log in: UI_USERNAME / UI_PASSWORD]
    A --> B[Type a question, press Enter]
    B --> C{Injection?}
    C -- yes --> C1[Refusal message]
    C -- no --> D{Same first question asked before?}
    D -- yes --> D1[Cached answer in ~20 ms, marked 'from cache']
    D -- no --> E[Retrieve passages from the filings]
    E --> F{Relevant enough? gate 0.57}
    F -- no --> F1["I don't know based on the provided documents."]
    F -- yes --> G[LLM writes the answer with citations]
    G --> H[Answer in the chat]
    H --> I[Open 'Sources & trace': filing, page, score, snippet, Langfuse link]
    H --> J[Rate it 👍 / 👎]
    H --> K[Ask a follow-up in the same chat]
```

1. The analyst opens `http://127.0.0.1:8000/ui` (the root URL redirects there) and logs in with `UI_USERNAME` /
   `UI_PASSWORD` from `.env` (10 attempts a minute per IP). Without `UI_PASSWORD` the UI is disabled and shows a
   503 message. Each browser tab gets its own session id, and traces carry the login name as `ui:<name>`.
2. They type a question, for example "What was 3M's FY2018 capital expenditure?".
3. The UI sends it to `POST /v1/chat` with the session id. The API keeps the history; the UI sends no history.
4. The answer appears with `[n]` citations. The "Sources & trace" panel shows the status, model, cache flag, request
   id, latency, each source (filing, 1-based page, score, snippet) and a link to the Langfuse trace.
5. Possible outcomes:
   - **An answer** with citations.
   - **"I don't know based on the provided documents."** when no passage is relevant or the passages do not
     contain the answer.
   - **A refusal** for prompt-injection attempts.
   - **"The service is busy" / "temporarily unavailable"** during an outage (the API returned 503); try again later.
6. **Follow-up:** "And how did that compare to FY2017?" The question names no company, so retrieval keeps 3M from
   the previous turn and uses both years.
7. **Feedback:** 👍 or 👎 on an answer sends `POST /v1/feedback` with that answer's trace id.
8. **New chat** clears the conversation and starts a new session id.

## 2. API client: integrate the service

1. Get an API key from the owner (one of `API_KEYS` in `.env`).
2. `POST /v1/chat` with `X-API-Key`, a `question` and a stable `session_id` per conversation.
3. Read `status`:
   - `ok`, `no_context` or `blocked` (HTTP 200): show `answer` and `sources`.
   - `overloaded`, `retrieval_error` or `llm_error` (HTTP 503): wait `Retry-After` seconds, then retry.
4. On `429`, wait `Retry-After`. On `401`, check the key. On `422`, fix the request (see `details`).
5. Optionally send `POST /v1/feedback` with the `X-Trace-Id` of the answer.
6. Quote `X-Request-ID` when reporting a problem; it finds the log lines and the trace.

## 3. Operator: an alert fires

```mermaid
flowchart LR
    A[Grafana alert fires] --> B[Open the RAG service dashboard]
    B --> C[Find the panel: errors, latency, quota, cache, online groundedness]
    C --> D[Click a slow latency dot: exemplar]
    D --> E[Langfuse trace of that exact request]
    E --> F[See which step failed or was slow]
    A --> G[Open the alert's section in docs/runbook.md]
    G --> H[Diagnose and fix, e.g. docker compose restart qdrant]
    H --> I[python -m loadtest.probe: confirm every path]
```

1. One of 17 Grafana alert rules fires (SLO burn rate, Groq quota, dependency down, online groundedness, ...).
2. The operator opens the **RAG service** dashboard (or **Infrastructure: Qdrant & Redis**).
3. For latency, a dot on the latency panel links to the Langfuse trace of that request.
4. The trace shows each step: guardrail, cache lookup, retrieval (filters, scores, timings), route, generation
   (model, tokens, cost, fallback).
5. For the exact error text or a retry, the "Logs" row or Grafana → Explore → Loki:
   `{service="rag-api"} | json | request_id="<id>"`. A `trace_id` in a log line opens the same Langfuse trace.
6. The runbook (`docs/runbook.md`) has one section per alert: what it means, how to confirm, what to do.
7. During a drill or after a fix, `python -m loadtest.probe` sends one request per path and `/ready`.

## 4. Developer: change something and prove it helped

```mermaid
flowchart TD
    A[Idea: retrieval, prompt or model change] --> B[Retrieval-only eval on dev, no tokens]
    B --> C[Full eval on dev: budget pre-flight, then run]
    C --> D[python -m evals.compare old.json new.json]
    D --> E{Significant and no regression?}
    E -- no --> F[Record it in docs/results.md and keep the old setting]
    E -- yes --> G[Ship it: config, prompt label or alias]
    G --> H[Test split only for the final report]
```

1. Change one setting (e.g. `RERANKER_MODEL`) or create a new prompt version in Langfuse.
2. `python -m evals.run_retrieval --split dev`: retrieval quality with no LLM tokens.
3. `python -m evals.run_experiment --split dev --label <name>`: the budget pre-flight refuses runs that would exceed
   the daily Groq quota; evals never use the cache or the fallback model.
4. `python -m evals.compare <old> <new>`: confidence intervals and a paired significance test.
5. Record what was measured and why in `docs/results.md`, whether or not it helped.
6. Ship: change the default in `app/core/config.py`, move the Langfuse `production` label, or switch the alias.
7. Run the held-out test split only for a final report, never to tune.

## 5. Reviewer: turn a 👎 into a regression test

1. Users rate answers 👎 in the UI (or via `/v1/feedback`).
2. `python -m evals.feedback queue` writes a review sheet (`evals/feedback/<date>_review.csv`) with each thumbs-down:
   question, answer, sources, comment. PII is masked; held-out test questions are never queued.
3. The reviewer fills in `decision` (add or skip), `kind` (answerable or unanswerable), the gold answer, document and
   1-based page, and notes.
4. `python -m evals.feedback add <sheet>` appends the reviewed cases to `evals/datasets/regression.jsonl`.
5. `python -m evals.feedback upload` syncs them to the Langfuse dataset `financebench-regression`.
6. `python -m evals.run_experiment --split regression --label <name>` runs them, reported apart from dev.

## 6. Owner: re-index the corpus

1. Download or update filings: `python -m app.ingest.financebench`.
2. For a full re-index (new embedding model, new chunking), raise `COLLECTION_VERSION` first (e.g. `v2`).
   `python -m app.ingest.pipeline` then parses, chunks and embeds into the new collection and switches the `docs`
   alias; the API keeps serving the old version until the switch. With the same version it updates the current
   collection incrementally: unchanged filings are skipped by checksum, changed ones replaced.
3. Cached answers from the old version can never be served: the cache key contains the collection name.
4. Rollback: point the alias back to the previous collection.
5. `python -m scripts.qdrant_snapshot`, then publish the snapshot as a GitHub Release so CI can restore it.

## 7. What a user sees during an outage

| Failure | What the user gets | Recovery |
|---|---|---|
| Groq quota or network down | 503 `llm_error`, "temporarily unavailable", `Retry-After: 30` | automatic when Groq answers again; the fallback model is tried first |
| Qdrant down | cached answers still served; others 503 `retrieval_error`, `Retry-After: 10` | breaker probe closes within ~1 s of recovery (measured 0.6 s) |
| Redis down | answers still served, without cache, history or (outside production) rate limits | automatic |
| Too many requests at once | 503 `overloaded`, `Retry-After: 5` | immediate, once a slot frees |
| Over the rate limit | 429, `Retry-After` | the window slides |
