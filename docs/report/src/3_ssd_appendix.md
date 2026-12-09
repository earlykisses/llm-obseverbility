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
