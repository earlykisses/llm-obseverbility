# API documentation

FinanceBench RAG API. Base URL: `http://127.0.0.1:8000` (local only). Interactive OpenAPI docs: `/docs` and
`/openapi.json`, served only when `APP_ENV` is not `production`. Source: `app/api/routes.py`, `schemas.py`.

| Method | Path | Auth | Purpose |
|---|---|---|---|
| `POST` | `/v1/chat` | `X-API-Key` | Answer a question from the filings, with sources |
| `POST` | `/v1/feedback` | `X-API-Key` | Rate an earlier answer (👍 / 👎) |
| `GET` | `/health` | none | Liveness: the process is up |
| `GET` | `/ready` | none | Readiness: can this instance serve traffic now |
| `GET` | `/metrics` | none | Prometheus metrics (text, or OpenMetrics with exemplars) |
| `GET` | `/` | none | Redirects to the chat UI at `/ui` |
| `GET` | `/ui` | UI login | Gradio chat UI; needs `UI_USERNAME` / `UI_PASSWORD`, disabled (503) when no password is set |

## Authentication

Send one of the server's keys (comma-separated `API_KEYS` in `.env`) in the `X-API-Key` header.

- Missing or wrong key: `401 unauthorized` with `WWW-Authenticate: ApiKey`.
- No keys configured on the server: `503 unavailable`. The API fails closed and never runs open.
- Keys are compared in constant time. Logs and metrics only ever see an 8-character sha256 fingerprint.

## Rate limits

Sliding 60-second windows in Redis.

| Scope | Applies to | Default | Setting |
|---|---|---|---|
| Client IP | every `/v1/*` call, **before** auth (failed logins count too) | 60 / min | `RATE_LIMIT_IP_PER_MIN` |
| API key | `/v1/chat` | 20 / min | `RATE_LIMIT_KEY_PER_MIN` |
| Client IP | `POST /ui/login`, every attempt (right or wrong) | 10 / min | `RATE_LIMIT_LOGIN_PER_MIN` |

Responses carry `X-RateLimit-Ip-Limit`, `X-RateLimit-Ip-Remaining`, and on `/v1/chat` also `X-RateLimit-Key-Limit`
and `X-RateLimit-Key-Remaining`. Over the limit: `429 rate_limited` with `Retry-After` (seconds). If Redis is down,
`RATE_LIMIT_FAIL_MODE` decides: `open` (default outside production) serves without limits; `closed` (production
default) returns `503` with `Retry-After: 5`.

## Common headers

| Header | Direction | Meaning |
|---|---|---|
| `X-Request-ID` | request and response | Accepted from the client if it matches `^[A-Za-z0-9._-]{1,64}$`, otherwise generated. Appears in logs and the Langfuse trace |
| `X-Trace-Id` | response (`/v1/chat`) | Langfuse trace id of this answer; send it to `/v1/feedback` |
| `X-Cache` | response (`/v1/chat`) | `HIT` (served from cache), `MISS` (first turn, not cached), `BYPASS` (follow-up turn, never cached) |
| `Retry-After` | response | Seconds to wait, on `429` and `503` |

## `POST /v1/chat`

**Request body** (unknown fields are rejected)

| Field | Type | Required | Rules |
|---|---|---|---|
| `question` | string | yes | trimmed; not blank; ≤ 2,000 characters (`MAX_QUESTION_CHARS`) |
| `session_id` | string | no | `^[A-Za-z0-9._:@-]{1,128}$`. With it, the server keeps the chat history (24 h) |
| `user_id` | string | no | same pattern; groups traces per end user in Langfuse. Stored as `key:<key fingerprint>:<user_id>`, so a client can't pose as another key's users or the service's own (`eval-bot`, `canary`) |
| `history` | list of `{role, content}` | no | ≤ 20 messages; `role` is `user` or `assistant`; `content` ≤ 8,000 characters per message and ≤ 16,000 in total (`MAX_HISTORY_CHARS`). If sent, it is used instead of the server-side history, and the injection guard checks every message |

```json
{"question": "What was 3M's FY2018 capital expenditure?", "session_id": "s-123", "user_id": "analyst-7"}
```

**Response body**

| Field | Type | Meaning |
|---|---|---|
| `answer` | string | The answer with `[n]` citations, or a fixed message for the non-`ok` statuses |
| `status` | string | see the table below |
| `sources` | list | `{doc_name, page (1-based), company, score, snippet (≤ 300 chars)}` for the passages used |
| `model` | string or null | e.g. `groq/openai/gpt-oss-120b`; null when no LLM was called |
| `cached` | boolean | true when served from the answer cache |
| `trace_id` | string or null | Langfuse trace id (same as `X-Trace-Id`) |
| `trace_url` | string or null | link to the trace in Langfuse |
| `request_id` | string | same as `X-Request-ID` |
| `latency_ms` | integer | server-side time for this request |

```json
{
  "answer": "3M's FY2018 capital expenditure was $1,577 million [1].",
  "status": "ok",
  "sources": [{"doc_name": "3M_2018_10K", "page": 60, "company": "3M", "score": 0.9312, "snippet": "Purchases of property, plant and equipment (PP&E) (1,577) …"}],
  "model": "groq/openai/gpt-oss-20b",
  "cached": false,
  "trace_id": "4495fa31dda339a4e52c7889e0fd844a",
  "trace_url": "https://cloud.langfuse.com/project/<project>/traces/4495fa31dda339a4e52c7889e0fd844a",
  "request_id": "7f3c2a9e0b4d4c1e9a6f2b8d5e1c0a47",
  "latency_ms": 2140
}
```

(Illustrative values.)

**Statuses**

| `status` | HTTP | Meaning | `Retry-After` |
|---|---|---|---|
| `ok` | 200 | Answered (this includes the model saying "I don't know") | |
| `no_context` | 200 | Relevance gate: no passage is close enough, so "I don't know" without an LLM call | |
| `blocked` | 200 | Prompt injection detected in the question or in client-sent history; refused | |
| `overloaded` | 503 | More than 4 generations already in flight | 5 |
| `retrieval_error` | 503 | Qdrant unavailable (cached answers still work) | 10 |
| `llm_error` | 503 | Every LLM provider failed (quota, network, bad key) | 30 |

A `503` from `/v1/chat` still has the normal response body, so clients can show its message. "I don't know" and
blocked questions are normal `200`s: they are answers, not failures.

**Behaviour**
- First turns can be served from the cache. The cache key includes the index version, prompt version and config, so a
  change never serves a stale answer.
- Follow-ups that name no company inherit the previous turn's company and years.
- History sent by the client is untrusted: every message, user and assistant (a forged assistant turn is an
  injection channel too), goes through the injection guard. History the server keeps per `session_id` is not
  re-checked: its questions passed the guard when they were asked, and its answers are the service's own.
- After the response is sent, about 20% of fresh answers (at most 30 a day) are scored by an LLM judge for
  groundedness and relevance. This adds no latency.

## `POST /v1/feedback`

| Field | Type | Required | Rules |
|---|---|---|---|
| `trace_id` | string | yes | 32 lowercase hex characters: the `X-Trace-Id` of the answer |
| `value` | integer | yes | `1` = helpful, `0` = not helpful |
| `comment` | string | no | ≤ 1,000 characters |

Returns `204 No Content`. The rating becomes the Langfuse score `user_feedback` on that answer's trace. Thumbs-down
answers can later be reviewed into regression tests (`python -m evals.feedback queue`). Only the per-IP limit applies.

Only the API key that received the answer can rate it, for 7 days. Any other trace id (another key's answer, an
expired or unknown one) gets `404 not_found`, the same answer in every case so trace ids can't be probed. If Redis,
which records the owner, is down: `503` with `Retry-After: 5`.

## Chat UI (`/ui`)

The Gradio UI calls `/v1/chat` with the server's first API key, so it is protected by its own login:
`UI_USERNAME` (default `admin`) and `UI_PASSWORD` from `.env`, compared in constant time. Without `UI_PASSWORD` the
UI is not mounted and every `/ui` path answers `503 unavailable` (it fails closed, like `API_KEYS`). Login attempts
are limited per IP (`429 rate_limited` with `Retry-After`). The logged-in name becomes the trace's `user_id`
(`ui:<name>`).

## `GET /health`

Always `200 {"status": "ok"}` while the process runs. It never touches dependencies, so a slow database cannot get
the container restarted.

## `GET /ready`

`200` when every critical check passes, else `503`. Critical: `qdrant` (alias exists and has points), `embeddings`
(model and reranker loaded), `llm` (provider key set; it never calls the LLM, to save quota). Optional: `langfuse`,
`redis`; Redis becomes critical when rate limits fail closed.

The endpoint is unauthenticated, so with `APP_ENV=production` each check shows only `{"ok": true|false}`: no error
text, hostnames, collection names or model ids. Failures are always logged with the detail (and so are in Loki).
Outside production (the example below) the detail is in the response too.

```json
{
  "ready": true,
  "checks": {
    "qdrant": {"ok": true, "collection": "financebench_bge-base-en-v1.5_v1", "points": 28560, "ms": 4.1},
    "embeddings": {"ok": true, "model": "BAAI/bge-base-en-v1.5", "device": "cuda:0", "reranker": "BAAI/bge-reranker-v2-m3", "ms": 0.1},
    "llm": {"ok": true, "generator": "openai/gpt-oss-120b", "fallback": "openai/gpt-oss-20b", "ms": 0.0},
    "langfuse": {"ok": true, "ms": 0.0},
    "redis": {"ok": true, "ping_ms": 0.6, "ms": 0.7}
  }
}
```

## `GET /metrics`

Prometheus text format by default; OpenMetrics when the `Accept` header asks for it (Prometheus does). Only
OpenMetrics carries exemplars: the Langfuse trace id on `http_request_duration_seconds`. The metric list is in
[database_schema.md](database_schema.md#4-prometheus-time-series).

## Errors

Every error has one shape:

```json
{"error": {"code": "validation_error", "message": "request validation failed", "request_id": "…", "details": [{"loc": ["body", "question"], "msg": "…", "type": "…"}]}}
```

| HTTP | `code` | When |
|---|---|---|
| 401 | `unauthorized` | missing or invalid API key |
| 404 | `not_found` | unknown path; feedback on a trace this key didn't receive |
| 422 | `validation_error` | body fails the schema; `details` say where, never echo the submitted values |
| 429 | `rate_limited` | over the per-IP, per-key or UI login limit |
| 500 | `internal_error` | unexpected bug; the stack trace goes to the logs only |
| 503 | `unavailable` | no API keys configured, the rate limiter is down while failing closed, or `/ui` without `UI_PASSWORD` |

## Examples

PowerShell (reads the first key from `.env` without printing it):

```powershell
$key = (Select-String .env -Pattern '^API_KEYS=([^,]+)').Matches[0].Groups[1].Value
$r = Invoke-RestMethod http://127.0.0.1:8000/v1/chat -Method Post -Headers @{"X-API-Key"=$key} -ContentType application/json -Body '{"question":"What was Nike''s total current assets at the end of FY2019?","session_id":"demo-1"}'
$r.answer
Invoke-RestMethod http://127.0.0.1:8000/v1/feedback -Method Post -Headers @{"X-API-Key"=$key} -ContentType application/json -Body (@{trace_id=$r.trace_id; value=1} | ConvertTo-Json)
```

Python:

```python
import httpx

with httpx.Client(base_url="http://127.0.0.1:8000", headers={"X-API-Key": API_KEY}, timeout=90) as api:
    r = api.post("/v1/chat", json={"question": "What was 3M's FY2018 capital expenditure?", "session_id": "s-1"})
    if r.status_code == 503:
        wait_s = int(r.headers["Retry-After"])  # an outage: retry later
    body = r.json()
    print(body["answer"], [(s["doc_name"], s["page"]) for s in body["sources"]])
    api.post("/v1/feedback", json={"trace_id": body["trace_id"], "value": 0, "comment": "wrong year"})
```
