# Product requirements: FinanceBench RAG service

Status: built and running locally (2026-12-06). This document states what the product is for and what it must do;
how it does it is in [architecture.md](architecture.md), and every measured number comes from
[results.md](results.md).

## 1. Problem

Most retrieval-augmented generation (RAG) demos answer a few questions and report one accuracy number. Nobody can
tell whether that number is real, whether a change helped, why a given answer was wrong, or what happens when a
dependency goes down. A team that has to run an LLM system needs those answers before it can trust it.

## 2. Product

A question-answering service over 84 SEC filings (the FinanceBench corpus: 32 companies, 12,013 pages,
28,560 chunks). A user asks a financial question in plain English and gets an answer that cites the filing and page,
or "I don't know" when the filings do not support an answer. Around it sits everything needed to evaluate and operate
it: offline evaluation with statistics, tracing, metrics, alerts, a runbook and failure drills.

## 3. Users

| User | Needs |
|---|---|
| **Analyst (end user)** | Ask questions about the filings in a chat UI; see the sources; follow up; rate answers. |
| **API client (another program)** | A stable HTTP contract with auth, clear errors and outage signals it can retry on. |
| **Operator (on call)** | Know when the service is unhealthy, which request caused it, and what to do (runbook). |
| **ML engineer (developer)** | Change retrieval, prompts or models and know, with statistics, whether it helped. |
| **Reviewer (owner)** | Turn bad live answers into regression tests; audit the LLM judge against human labels. |

## 4. Goals and non-goals

**Goals**
1. Grounded answers with citations; refuse rather than guess.
2. Trustworthy evaluation: a held-out test split, confidence intervals, significance tests, a judge validated against
   human labels.
3. Observability that leads to action: one trace per question, metrics, SLO alerts, each alert with a runbook entry.
4. Tested reliability: outages become fast `503 + Retry-After`, never hangs or unhandled 500s.
5. Zero running cost: free model APIs (Groq), Langfuse Cloud free tier, a laptop GPU.

**Non-goals**
- Raising accuracy further (the current scope is evaluation and observability).
- An agent loop or tool calling: this is a single-shot RAG pipeline.
- Public hosting, multi-tenant accounts, user logins (local only; every port binds to `127.0.0.1`).
- Commercial use: FinanceBench is CC-BY-NC-4.0.

## 5. Functional requirements

| ID | Requirement | Where it lives |
|---|---|---|
| FR-1 | Answer a question about the filings with cited sources (document, 1-based page) | `app/rag/pipeline.py` |
| FR-2 | Answer "I don't know" when the filings do not support an answer | relevance gate (0.57) + prompt rule |
| FR-3 | Refuse prompt-injection attempts, in the question and in client-sent history | regex + DeBERTa classifier (`app/core/safety.py`, `injection.py`) |
| FR-4 | Support follow-up questions within a session | Redis history + `query_understanding.contextualize()` |
| FR-5 | Record user feedback (👍/👎) on an answer | `POST /v1/feedback` → Langfuse score |
| FR-6 | Authenticate clients by API key | `app/api/security.py` |
| FR-7 | Rate-limit per API key and per client IP | `app/api/ratelimit.py` (Redis sliding window) |
| FR-8 | Serve repeated first-turn questions from a cache that can never go stale | `app/rag/cache.py` |
| FR-9 | Re-index the corpus without downtime, with rollback | versioned Qdrant collections + alias switch |
| FR-10 | Evaluate retrieval and answers on fixed splits, with statistics | `evals/` |
| FR-11 | Expose health, readiness and metrics endpoints | `/health`, `/ready`, `/metrics` |
| FR-12 | Provide a chat UI behind a login | Gradio at `/ui` (`app/ui/gradio_app.py`) |
| FR-13 | Judge a sample of live answers for groundedness, off the request path | `app/rag/online_eval.py` |
| FR-14 | Turn reviewed thumbs-down answers into regression test cases | `evals/feedback.py` |
| FR-15 | Re-ask known questions on a schedule and alert when a known answer changes | `app/rag/canary.py` |
| FR-16 | Evaluate follow-ups, topic switches, aliases, typos and ambiguous questions | `evals/run_conversations.py` |
| FR-17 | Searchable logs linked to the trace of each request | Loki via Alloy; Grafana derived field |

## 6. Non-functional requirements

| ID | Area | Target | Measured |
|---|---|---|---|
| NFR-1 | Cost | free tiers only, no paid API | $0 (Groq free tier, Langfuse free tier, local GPU) |
| NFR-2 | Latency, cache hit | p95 < 100 ms at 20 users | 36 ms |
| NFR-3 | Latency, uncached answer | p95 < 8 s (SLO alert threshold) | p50 2.0 s, p95 14.7 s on the Groq free tier |
| NFR-4 | Throughput | no failures at 50 users on non-LLM paths | 0 failures in 9,856 requests, ~93 req/s |
| NFR-5 | Degradation | outages give 503 + `Retry-After` | drills pass; Qdrant recovery 0.6 s |
| NFR-6 | Observability | every request traced; alerts with runbooks | 19 alert rules, 2 dashboards, trace links from metrics |
| NFR-7 | Privacy | no question text in logs or metrics; PII masked in traces | masker 0.07% false positives, 100% recall |
| NFR-8 | Security | keys only in `.env`; localhost ports; non-root container | secret scan in pre-commit and CI |
| NFR-9 | Reproducibility | locked dependencies, versioned index, CI snapshot | uv locks; sha256-checked Qdrant snapshot |
| NFR-10 | Maintainability | tests, lint, CI | 286 tests, 3 workflows |
| NFR-11 | Resource fit | 6 GB VRAM, 16 GB RAM | 1 worker, fp16 models, API capped at 6 GB |

## 7. Success metrics (held-out test split, 2026-12-04)

| Metric | Result | 95% CI |
|---|---|---|
| Answer accuracy (judge 1 / 0.5 / 0, 99 answerable) | 54.5% | 45.5–63.6% |
| Hallucination (20 unanswerable) | 0% | 0–16.1% |
| Faithfulness (77 graded answers) | 97.4% | 91.0–99.3% |
| False refusals | 21.4% | 14.5–30.5% |
| Judge vs human (76 blind labels) | Cohen's kappa 0.72 | 0.55–0.87 |
| Cost per correct answer | $0.000795 at list prices | |

## 8. Constraints

- Groq free tier: 8K tokens/min and 200K tokens/day per model, on a rolling 24 h window. Evals check a budget first.
- One laptop: RTX 4050 (6 GB VRAM), 16 GB RAM, Windows, Docker Desktop.
- Data licence: CC-BY-NC-4.0 (attribution: Patronus AI).

## 9. Known limits and risks

- Small samples: one test run's accuracy is about ±9 points, so only large changes show as significant.
- Retrieval is the bottleneck: 72% of wrong test answers never had the gold page in context.
- The chat UI has a single shared login (`UI_USERNAME` / `UI_PASSWORD`), not per-user accounts.
- Questions that name no company get a guess (2 of 3 in the multi-turn set), and the small model refuses some short
  questions it could answer.
- Query understanding and routing are rules, tuned to this corpus.

## 10. Release status

Phases 0–13 and 12 of the 13 evaluation and observability roadmap items are done. Open work is tracked in
[task.md](task.md).
