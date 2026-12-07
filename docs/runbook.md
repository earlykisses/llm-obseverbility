# Runbook

One section per alert (Grafana → Alerting → Alert rules; definitions in `docker/grafana/provisioning/alerting/`).
Each entry says what the alert means, what users see, and what to check first.

Useful everywhere:

```powershell
docker compose ps                                     # container health
curl.exe -s http://127.0.0.1:8000/ready              # which dependency is not ready, with timings
curl.exe -s http://127.0.0.1:8000/metrics | Select-String "rag_|llm_|redis_"
```

Dashboards: **RAG service** (app) and **Infrastructure: Qdrant & Redis**. Per-request detail: Langfuse. Filter
traces by `level = ERROR/WARNING`, or by the `request_id` from the API's JSON logs.

---

## Scrape target down
**Meaning:** Prometheus can't scrape a target for 2 minutes. `job="api"` = the API is down (or, until Phase 9, the API
runs on the laptop and Docker Desktop's host forwarding to `host.docker.internal` is broken).
**Users see:** for `api`, nothing works. For `qdrant`, `/ready` is 503, cached answers and guardrail refusals keep
working, and every uncached question gets 503 + `Retry-After: 10` (next-but-one section). For `redis`, see below.
**Check:** `docker compose ps`; `docker compose logs <service>`; for the API, its console or log.
**Fix:** restart the service. If `docker` commands hang, restart Docker Desktop.

### After a Docker Desktop restart: a container is healthy but unreachable from Windows
Seen on 2026-12-01. After Docker Desktop crash-restarted under memory pressure, Qdrant answered fine inside the
compose network (`docker exec llm-observability-prometheus-1 wget -qO- http://qdrant:6333/readyz` returned "all shards
are ready"). From the laptop, `http://127.0.0.1:6333` dropped every connection ("connection was closed
unexpectedly", "Server disconnected without sending a response"): `com.docker.backend` still listened on the port,
but the forward was dead.
**Fix:** `docker compose restart qdrant` (or whichever service), which rebuilds the port mapping; data stays in its
volume. **Prevent:** keep memory free before heavy jobs. Stop other projects' servers, and stop the api container
while running evals on the laptop.

## Redis down
**Meaning:** redis-exporter can't reach Redis.
**Users see:** answers keep working, but uncached and without chat history. Rate limits follow `RATE_LIMIT_FAIL_MODE`
(open: unlimited and counted in `rate_limit_bypassed_total`; closed: every `/v1` call returns 503).
**Check:** `docker compose logs redis`; `REDIS_PASSWORD` matches between `.env` and the container.

## Redis memory above 90% of maxmemory
**Meaning:** Redis is close to `--maxmemory` (256 MB). LRU eviction starts dropping keys: cache entries first, but
history and rate-limit windows too.
**Fix:** raise `--maxmemory` in `compose.yaml`, or shorten `CACHE_TTL_S`.

## Availability SLO burning error budget
Two rules: **fast** (critical: burn rate above 14.4x over 1 h, confirmed over 5 min) and **slow** (warning: above 6x
over 6 h, confirmed over 30 min). They replaced "API 5xx error rate above 5%" on 2026-12-04.
**Meaning:** the SLO is 99% of `/v1/chat` requests not 5xx over 30 days, so 1% may fail (the error budget). A burn
rate of 14.4x spends ~2% of the month's budget per hour; 6x spends ~5% per 6 hours. `503` outages count as bad;
"I don't know", blocked injections and `429` rate limits are correct behaviour and count as good. Fewer than 20
requests in the long window never fire.
**Users see:** errors on a share of their questions (the alert summary gives the burn rate). The dashboard row
"SLOs and error budget" shows how much of the 30-day budget is left.
**Check:** "Requests/s by route and status" shows which status. **503** with `rag_answers_total{status="llm_error"}`
means an LLM outage (next section); with `status="retrieval_error"`, Qdrant is down (see "API is skipping a
dependency"). With `status="overloaded"`, the LLM concurrency limit is shedding load: `llm_inflight_requests` sits at
`LLM_MAX_CONCURRENCY` (default 4). That is deliberate: extra requests wait up to `LLM_QUEUE_TIMEOUT_S` (2 s) and
then get 503 + `Retry-After: 5` instead of queueing on Groq. Usual causes are a cold cache, Redis down (no cache)
or a traffic spike. Fix the cause, or raise the limit if the LLM tier allows more throughput. **503** "rate
limiter unavailable" means Redis is down with fail mode `closed`. `rag_guard_errors_total` rising means the
injection classifier is failing and questions are passing with only the regex guard (fail-open); check the API
logs for "injection classifier failed".
**500** means an unhandled error: search the API's JSON logs for `"level": "ERROR"` and the `request_id`, then open
the Langfuse trace.

## Latency SLO burning error budget
Two rules, fast (critical, 14.4x over 1 h and 5 min) and slow (warning, 6x over 6 h and 30 min). They replaced
"/v1/chat p95 latency above 8 s" on 2026-12-04.
**Meaning:** the SLO is 95% of `/v1/chat` requests within 8 s over 30 days, so 5% may be slower. Fast burn means
more than 72% of the last hour's requests took over 8 s; slow burn, more than 30% over 6 hours. Normal: ~1–3 s,
~20 ms for cache hits.
**Find the slow request:** on "/v1/chat latency (p50 / p95 / p99)", the exemplar dots carry each request's Langfuse
trace id. Click a high dot, then "Open trace in Langfuse" to see which span (guardrail, retrieval, generation) was
slow.
**Check:** "LLM latency p95 by model" first. A jump there usually means Groq 429 retries (free tier: 8K tokens/min,
~4 answers/min). "Retrieval stage latency": `rerank` above ~1 s means the GPU is busy or the reranker fell back to CPU
(`/ready` → `embeddings.device`).
**Fix:** for rate limits, lower traffic or upgrade the Groq tier. On the GPU, check `nvidia-smi` for other processes.

## Answers failing because every LLM is unavailable
**Meaning:** the generator AND its fallback both failed; users get 503 + `Retry-After`.
**Check:** Langfuse traces with level ERROR show the provider message (expired key, `429 … tokens per day`,
timeouts); "LLM calls/s by model and outcome".
**Fix:** a daily quota resets on a rolling 24 h window; meanwhile point `GENERATOR_MODEL` or `FALLBACK_MODEL` at a
model with quota left. For key problems, rotate `GROQ_API_KEY`.

## More than 20% of answers come from the fallback model
**Meaning:** the primary model is failing or out of quota; answers come from the backup (gpt-oss-20b, weaker on
reasoning questions). Quality drops before availability does.
**Check:** "Fallbacks/min" and "Groq daily quota". Langfuse traces with level WARNING "fallback to …".
**Note:** fallback answers are deliberately not cached, so the cache does not freeze degraded answers.

## Groq daily token quota above 80% for a model
**Meaning:** this API process used over 160K of a model's 200K tokens/day (free tier, rolling 24 h). Evals and
other clients share the same quota, so the real headroom may be smaller.
**Fix:** expect fallbacks soon. Postpone eval runs (they refuse to start when over budget). Consider turning on
`ROUTER_ENABLED`, which shifts plain lookups to gpt-oss-20b's separate quota pool, or a paid tier.

## Groq quota runs out within 2 hours at the current burn rate
**Meaning:** at the last hour's token burn, a model's remaining 24 h quota (200K tokens, free tier) lasts under 2
hours, for 10 minutes. It fires before the 80% alert when traffic is heavy, and stays quiet when burn is under
3K tokens/h. Added 2026-12-04 (validated against Prometheus; not fired live, which would cost real quota).
**Pessimistic:** Groq's window is rolling, so tokens used 24 h ago free up as time passes. Like the 80% alert, it
counts this API process only: an eval running on the laptop burns the same quota unseen, so real headroom can be
smaller.
**Check:** "Groq quota: hours left at the last hour's burn rate" and "Tokens/min by model and kind". A spike from one
user shows in Langfuse → Users; `rate_limited_total` shows whether the limits are holding.
**Fix:** postpone eval runs. Enable the router (`ROUTER_ENABLED`) to move plain lookups to gpt-oss-20b's separate
pool. Lower `RATE_LIMIT_KEY_PER_MIN` if one client causes it. Expect fallbacks, then 503s, when it runs out.

## LLM spend above $0.50 per hour
**Meaning:** at Groq list prices (`app/core/pricing.py`), spend over $0.50/h for 15 minutes; ~1,600 answers/h at
~$0.0003 each.
**Check:** "Cost $/hour by model" and "Tokens/min by model and kind". A heavy user shows up in Langfuse → Users;
`rate_limited_total` shows whether the limits are holding.
**Fix:** lower `RATE_LIMIT_KEY_PER_MIN`, revoke an abused key from `API_KEYS`, or enable the router.

## Response cache hit ratio below 5% under steady traffic
**Meaning:** almost every first-turn question misses the cache for 30 minutes.
**Expected after:** a re-index (the `docs` alias moved), a prompt promotion in Langfuse, or a model/retrieval
setting change. All of these change the cache key on purpose, and the ratio recovers as the cache refills.
**Otherwise check:** Redis health (`rag_redis_errors_total`), and whether `CACHE_ENABLED` or `CACHE_TTL_S` changed.

## API cannot reach Redis
**Meaning:** the API itself hits Redis errors, or lets requests through without rate limits (fail-open), for 2 minutes.
**Users see:** no cache, no chat history. Rate limits are open or 503 depending on the mode.
**Check:** `/ready` → `redis`; `REDIS_URL` (use `127.0.0.1`, not `localhost`, on Windows) and `REDIS_PASSWORD`.

## API is skipping a dependency it saw fail
**Meaning:** a circuit breaker (`app/core/breaker.py`) has been open for 1 minute. After the first failed call to
Qdrant or Redis, the API stops calling it and a background probe retries every second. Requests fail fast instead
of each one waiting out DNS and timeouts. A stopped compose service costs ~4 s of DNS per call.
**Users see:**
- `dependency="qdrant"`: cached answers and refusals still work; uncached questions get 503 + `Retry-After: 10`
  in ~10 ms; `/ready` is 503, so a load balancer drains the instance.
- `dependency="redis"`: as in "Redis down".

**Check:** `/ready` shows `down for N s` and the last probe error; `docker compose ps`.
**Fix:** start the dependency. The breaker closes on the first successful probe, within about 1 s (measured
0.6 s for both). No API restart is needed.

## Questions drifting away from the corpus
**Meaning:** for an hour, the median relevance score of incoming questions is below 0.60 (answerable questions
usually score 0.61–0.80). Users are asking about companies, years or topics the 84 filings don't cover.
**Not an outage:** a product signal. Look at recent low-score traces in Langfuse (`retrieval_top_score`) to see what
users want, and consider adding filings (re-index into a new collection version, then switch the alias).

## Online groundedness of live answers below 0.85
**Meaning:** online evaluation (`app/rag/online_eval.py`) judges a sample of fresh live answers. Over 6 h, with more
than 9 judged, their mean groundedness is below 0.85: about 1 answer in 7 states a figure its passages don't
contain. Offline, the same definition (faithfulness) scored 0.97 on the test split, so this is a real change.
**Users see:** confident answers with numbers that are not in the cited filings.
**Check:**
1. Langfuse → Scores, `online_groundedness` < 1. Each score's comment is the judge's reason; it sits on the
   answer's trace, so open it and compare the answer with the retrieved passages. The judge's own trace is linked
   in the score metadata (`judge_trace_id`).
2. What changed when the line dropped: a prompt promotion (Langfuse → Prompts, `production` label), the model
   (`rag_route_total`, `llm_fallbacks_total`: is the fallback or the small model answering more?), or a re-index.
3. Whether the judge is the problem: if the reasons look wrong, compare with the offline judge audit
   (docs/results.md) before acting.

**Fix:** roll back the change (move the prompt's `production` label back, or the `docs` alias). If it is the
fallback model, see "More than 20% of answers come from the fallback model".
**Budget:** each judgment costs ~2.4K tokens from the judge model's daily pool, which the offline evals share.
Set `ONLINE_EVAL_DAILY_CAP=0` (or `ONLINE_EVAL_ENABLED=false`) on a day you run a test-split eval.

## Golden-question canary answer wrong
**Meaning:** every 6 h the API answers 4 dev questions with known numeric answers through the real pipeline, without
the cache (`app/rag/canary.py`). One of them (label `question`) has been wrong in 2 runs in a row: the number is off
by more than 1%, the gold filing is not among the passages, or the bot refused. Every dev run answered all four
correctly, so something changed: the model behind a Groq model id, the prompt in production, or the index.
**Users see:** possibly nothing yet. The same change can quietly make other answers wrong.
**Check:**
1. Langfuse → Traces, filter tag `canary` (user `canary`): open the latest trace of that question. The score
   `canary_pass` has the outcome as its comment (`wrong_answer`, `wrong_source` or `refused`).
2. `wrong_source`: the `retrieve` step shows which filings came back. Was the `docs` alias moved (re-index)?
   `/ready` shows the collection behind it.
3. `wrong_answer` or `refused`: compare with an older passing trace of the same question. Same passages but a
   different answer = the model or the prompt changed. Look at `rag_canary_prompt_version` (did the Langfuse
   `production` label move?) and the model on the `generate-answer` step.
4. Run it by hand: `python -m app.rag.canary` (laptop, ~7K tokens, prints each answer).

**Fix:** roll back what changed: the prompt label, the alias, or pin a different model. If Groq changed the model,
run a dev eval to measure how much it changed before choosing.
**Budget:** ~1.7K generator tokens per question, ~27K a day. Set `CANARY_ENABLED=false` on a day you run a
test-split eval.

## Golden-question canary not running
**Meaning:** no canary run has completed for 13 h (2 intervals + 1 h), counted from the last run or the API start.
**Check:**
1. API logs: `docker compose logs api | Select-String canary`. A "canary run failed" line has the exception.
2. Redis: the canary runs only when it can take the lock `canary:lock`. Is Redis down (`/ready`, "Redis down")?
3. `CANARY_ENABLED` and `CANARY_INTERVAL_S` in `.env`: an interval over 6 h needs this rule's threshold raised.

**Fix:** fix the cause in the log; restart the API if the loop is stuck (`docker compose restart api`). The next run
starts within 10 min of the lock expiring.
