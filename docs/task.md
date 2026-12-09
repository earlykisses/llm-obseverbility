# Tasks

What is done, in progress and still open (2026-12-09). Details of each finished item are in
[results.md](results.md) and [EVAL_OBSERVABILITY_ROADMAP.md](EVAL_OBSERVABILITY_ROADMAP.md).

Rules for every task: change nothing in the project without the owner's permission; tune on dev, report on test;
check the Groq budget before any eval; record each measured result in `docs/results.md`.

## In progress

Nothing. All 13 roadmap items are done.

## Done recently

- [x] **Roadmap item 4: noise floor**, 2026-12-09 (`evals/judge_noise.py`): an unchanged dev rerun moved accuracy
      +1.0 pt (95% CI −5.9 to +7.8, 4 of 51 scores changed); the judge re-graded the same 38 answers identically
      (38/38 correctness, 36/38 faithfulness). On dev, only changes of ~8 points or more stand out.
- [x] **Roadmap item 5: multi-turn and robustness set**, 2026-12-07 (`evals/run_conversations.py`): 28 turns;
      carry-over and topic switches all pass; findings: small-model refusals on short questions, missing aliases
      ("Lockheed", "MSFT"), guesses on questions with no company.
- [x] **Roadmap item 13: logs in Loki**, 2026-12-07: API log file → Alloy → Loki → Grafana, trace_id links.
- [x] **Five lower-severity security findings**, 2026-12-07 (see below).
- [x] **Roadmap item 8: golden-question canary**, 2026-12-07 (`app/rag/canary.py`): 4 dev questions every 6 h,
      2 alert rules (19 in total), dashboard row, runbook sections; live run 4/4 pass.
- [x] **Judge rubric fix** (follow-up to roadmap items 2 and 3), 2026-12-07: judge prompt v2 (completeness and
      rounding rules) re-graded the 76 human-labelled answers. Same agreement as v1 (64 of 76 grades, kappa 0.72),
      so v1 stays. Optional retry: a rubric that treats numbers within 1% as equal, checked on a fresh labelled sample.
- [x] **Security fixes** (below), 2026-12-07.

## Security review findings (2026-12-04): all fixed

- [x] The chat UI at `/ui` called the API with the server's own key and had no login. Fixed 2026-12-07: login
      (`UI_USERNAME` / `UI_PASSWORD`), disabled without a password, 10 login attempts a minute per IP.
- [x] Client-sent `history` skipped the injection guard and had no total length cap. Fixed 2026-12-07: every
      client-sent message is guarded (user and assistant), 16,000 characters in total.
- [x] Five lower-severity findings, fixed 2026-12-07: client `user_id`s namespaced under the API key; feedback only
      on the caller's own answers; Prometheus lifecycle endpoints off; `/ready` terse in production; unused secrets
      blanked in the api container.
- [ ] Deployment notes (not findings): set `APP_ENV=production`; behind a proxy, trust forwarded IPs only from it.

## Open: findings from the multi-turn set (accuracy work, outside the current scope)

- [ ] gpt-oss-20b (simple route) answers "I don't know" to short questions whose filing was retrieved.
- [ ] Aliases for short names and tickers ("Lockheed", "MSFT"); typo-tolerant company names.
- [ ] A prompt rule to ask which company when a question names none.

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
| Roadmap 8 | Golden-question canary: 4 known questions every 6 h, alert on 2 wrong runs in a row |
| Roadmap 5 | Multi-turn and robustness set: 18 conversations, retrieval and full modes |
| Roadmap 13 | Logs in Loki via Alloy (no Docker socket), trace_id links to Langfuse |
| Roadmap 4 | Noise floor: unchanged dev rerun and judge re-grade (`evals/judge_noise.py`) |
