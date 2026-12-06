# Tasks

What is done, in progress and still open (2026-12-06). Details of each finished item are in
[results.md](results.md) and [EVAL_OBSERVABILITY_ROADMAP.md](EVAL_OBSERVABILITY_ROADMAP.md).

Rules for every task: change nothing in the project without the owner's permission; tune on dev, report on test;
check the Groq budget before any eval; record each measured result in `docs/results.md`.

## In progress

- [ ] **Judge rubric fix** (follow-up to roadmap items 2 and 3)
  - [x] Judge prompt v2: completeness rule and rounding rule; `JUDGE_PROMPT_VERSION` setting (v1 stays default)
  - [x] `evals/rejudge.py`: re-grade the 76 human-labelled test answers with exact passages from Langfuse
  - [x] Half 1 (38 answers, 104K judge tokens): v1 and v2 both agree with the human on 29 of 38
  - [ ] Half 2 (38 answers, ~104K judge tokens) on the next quota day
  - [ ] `python -m evals.rejudge compare ...`: kappa, same-grade rate, McNemar on all 76 (in-sample)
  - [ ] Owner decides: switch to v2, write a v3 (numbers within 1% count as equal), or keep v1
  - [ ] Write it up in `docs/results.md` and the roadmap; rebuild the report .docx/.pdf

## Open: evaluation and observability roadmap

| # | Task | Question it answers | Groq tokens | Effort |
|---|---|---|---|---|
| 8 | Golden-question canary | Did a model or prompt change silently? | ~20K/day at 4 runs/day | 1 day |
| 5 | Multi-turn and robustness sets | Does it work in real conversations? | small | ½ day + runs |
| 4 | Noise floor (repeat runs) | How much does a score move by itself? | ~107K per dev rerun | 1 day of quota |
| 13 | Structured logs + Loki | What exactly happened in this request? | none | 1 day (+RAM) |

## Open: security review findings (2026-12-04)

- [ ] The chat UI at `/ui` calls the API with the server's own key and has no login. Fix before any public demo.
- [ ] Client-sent `history` skips the injection guard and has no total length cap.
- [ ] Five lower-severity findings from the same review.

## Open: decisions for the owner

- [ ] Deployment: cloud credits available? Always on, or only for demos?
- [ ] Regression case `fb-4495fa31dda3` (3M 2022 R&D) fails on a retrieval miss. Fixing it is accuracy work, which
      is out of the current scope.

## Done

| Area | What |
|---|---|
| Phase 0 | Repo layout, locked dependencies, ruff, pre-commit, secret scanning |
| Phase 1 | Compose: Qdrant, Redis, Prometheus, Grafana (dashboards and alerts as code) |
| Phase 2 | FinanceBench download, page-aware parsing, GPU embeddings, versioned collections |
| Phase 3 | Unanswerable set, retrieval and numeric evaluators, safety eval, v0 baseline |
| Phase 4 | FastAPI service: `/v1/chat`, `/v1/feedback`, `/health`, `/ready`, `/metrics` |
| Phase 5 | Company/year filters and the m3 reranker; prompt v2 |
| Phase 6 | Rule-based model router, switched on after the dev A/B |
| Phase 7 | Redis rate limits, versioned answer cache, server-side history |
| Phase 8 | App metrics, RAG service dashboard, alert rules, runbook |
| Phase 9 | API container: CUDA PyTorch, baked models, non-root, GPU 0 |
| Phase 10 | Locust load test, failure drills, circuit breakers |
| Phase 11 | GitHub Actions: CI, retrieval gate from a Qdrant snapshot, manual LLM eval |
| Phase 12 | Results write-up; held-out test run: 54.5% accuracy, 0% hallucination |
| Phase 13 | DeBERTa injection classifier, LLM concurrency limit, smaller image |
| Roadmap 1 | Confidence intervals and McNemar tests (`evals/compare.py`) |
| Roadmap 2, 3 | Judge validated on 76 blind labels (kappa 0.72); error taxonomy |
| Roadmap 6 | Cost per correct answer; accuracy vs coverage sweep |
| Roadmap 7 | Online evaluation of live answers, alert and panels |
| Roadmap 9 | Thumbs-down feedback becomes regression tests |
| Roadmap 10 | SLOs with burn-rate alerts |
| Roadmap 11 | Latency exemplars link metrics to Langfuse traces |
| Roadmap 12 | Groq quota forecast alert |
