# Evaluation and observability roadmap: 13 improvements

Status (2026-12-09): **all 13 items are done**; the last, item 4 (noise floor), on 2026-12-09 (results in `docs/results.md`); the judge rubric fix that followed item 2 was measured and not adopted. Only item 7 spends tokens: ~2.4K judge tokens per sampled live answer, capped per day.

The system already measures answer quality offline (LLM judge, numeric matcher, faithfulness, hallucination, page
recall) and system health online (Prometheus, Grafana, 13 alerts, Langfuse traces). Two gaps remain:

- **The eval numbers have no error bars,** so "within noise" is a judgement, not a measurement.
- **Production watches health, not quality.** Nothing tells you when live answers get worse.

These 13 items close those gaps. Each one lists what it answers, how it fits this codebase, what to watch out for and
what it costs. Groq's free tier allows 200K tokens per model per day on a rolling 24 h, so the token cost matters.

## Summary

| # | Improvement | Question it answers | Today | Groq tokens | Effort |
|---|---|---|---|---|---|
| 1 | Confidence intervals + McNemar's test | Is this difference real? | **Done**: `evals/compare.py` | none | ½ day |
| 2 | Validate the judge (human audit, Cohen's kappa) | Can we trust the judge? | **Done**: kappa 0.72 on 76 blind labels | none | 1 day |
| 3 | Error taxonomy | Why are answers wrong? | **Done**: 72% of test failures lacked the gold page | none or small | ½–1 day |
| 4 | Noise floor (repeat runs) | How much does a score move by itself? | **Done**: rerun +1.0 pt (−5.9 to +7.8); judge regrades 38/38 the same | ~107K per dev rerun | 1 day of quota |
| 5 | Multi-turn and robustness sets | Does it work in real conversations? | Unit tests only for follow-ups | small | ½ day + runs |
| 6 | Cost per correct answer; accuracy vs coverage | What does a correct answer cost? Is the gate set right? | **Done**: `evals/coverage.py` | none | ½ day |
| 7 | Online evaluation of live answers | Is production quality dropping? | **Done**: 20% sample judged after the response, alert + panels | ~2.4K judge tokens per judged answer, ≤ 30/day | 2–3 days |
| 8 | Golden-question canary | Did a model or prompt change silently? | No | ~20K/day at 4 runs/day | 1 day |
| 9 | Feedback becomes test cases | Do real failures become regression tests? | **Done**: `evals/feedback.py` queue → review → regression split | none | 1 day |
| 10 | SLOs with error-budget (burn-rate) alerts | Are we meeting reliability targets? | **Done**: 4 burn-rate rules + budget panels | none | 1 day |
| 11 | Link metrics to traces (exemplars) | Which request caused this spike? | **Done**: latency dots open the Langfuse trace | none | 1 day |
| 12 | Quota forecast alert | When will the quota run out? | **Done**: alert + panel + runbook | none | ½ day |
| 13 | Structured logs + Loki | What exactly happened in this request? | Plain container logs | none | 1 day (+RAM) |

## Part 1. Evaluation: are the numbers trustworthy?

### 1. Confidence intervals and significance tests

**What.** Report every accuracy with a 95% confidence interval. Compare two configurations run on the same questions
with McNemar's test.

**Why here.** The samples are small:

| Run | Questions | Accuracy | Approx. 95% CI |
|---|---|---|---|
| Final test (v2-final) | 99 answerable | 54.5% | ±10 points (≈ 45–64%) |
| Dev runs (v1-retrieval 50.0%, v1-router 49.0%, v2-prompt 47.1%) | 51 answerable | | ±14 points |

All three dev results lie inside each other's intervals. Test and dev are different question sets, so comparing test
54.5% with dev 47.1% is not an A/B test at all.

**McNemar's test** uses only the questions on which two runs disagree. Example: A gets 60 right and B gets 65. If B
fixes 15 of A's errors but breaks 10 of A's correct answers, the test looks at 15 vs 10 and gives p ≈ 0.42, which is
not significant. The 5-point gain could easily be chance.

**How.** Add a script `evals/compare.py` that reads `item_rows` from two result files:
- bootstrap CI per metric (resample questions 10,000 times);
- exact McNemar p-value on paired correctness;
- a "significant / not significant" line for `docs/results.md`.

Overlapping intervals are only a rough signal. The paired test is the right check, because it removes question
difficulty from the comparison.

**Cost.** No tokens; it uses existing result files. About half a day.

**Status: done (2026-12-04).** `python -m evals.compare <run> [<other run>]`. Test accuracy 54.5% is 45.5–63.6% at 95%. Of all changes measured, only the retrieval fix (v0 → v1, +9.6 to +45.3 points) is significant; the router and prompt v2 are within noise (McNemar p = 1.00). Partial credit (0.5) uses a bootstrap; McNemar counts "fully correct"; a change is significant only when both tests agree. Unpaired comparisons use Newcombe's interval, which stays valid at 0%.

### 2. Validate the judge

**What.** Check the LLM judge (qwen3.8-27b, a different family from the answering model) against human labels.

**How.**
1. Pick ~40 answers from dev results: a mix of judged-correct, judged-wrong and borderline (rounding, units, partial
   answers).
2. The owner labels them by hand against the FinanceBench gold answer, without seeing the judge's verdict.
3. Compute Cohen's kappa (agreement beyond chance) and the confusion matrix (judge too lenient or too strict?).
4. Free extra check: list every question where the judge and the unit-aware numeric matcher disagree.

| Kappa | Agreement |
|---|---|
| < 0 | worse than chance |
| 0–0.20 | slight |
| 0.21–0.40 | fair |
| 0.41–0.60 | moderate |
| 0.61–0.80 | substantial |
| 0.81–1.00 | almost perfect |

**Watch out.** With 40 items, kappa itself has a wide interval: report it with a CI, and add items if it lands
between bands. The judge grades against a gold answer here, which is easier than open-ended grading.

**Cost.** No tokens (verdicts already exist). About one day, mostly labelling.

**Status: done (2026-12-04).** `python -m evals.audit prepare | score` (`evals/audit.py`, `evals/audits/`). The owner graded 76 test answers blind. Cohen's kappa 0.72 (95% CI 0.55–0.87) for correct vs not, weighted 0.80; 84% same grade; every disagreement one step apart; 6 lenient and 6 strict cases, which cancel (human-corrected accuracy is also 54.5%). The judge is too lenient on incomplete answers and too strict on rounding in calculated metrics. The numeric matcher agreed with the human on 29 of 29.

### 3. Error taxonomy

**What.** Classify every wrong answer by its cause, not just count it.

| Category | How it is detected in this system |
|---|---|
| Retrieval failure | Automatic: the gold page is not in the 4 chunks sent to the LLM (already logged per item) |
| Gold page present, misread | Manual: wrong row, wrong year, wrong line item |
| Reasoning failure | Manual: right numbers, wrong conclusion |
| Arithmetic error | Manual or calculator check: right inputs, wrong result |
| Unit or scale error | Manual: millions vs billions, % vs points (common in FinanceBench) |
| Incorrect refusal | Automatic: "I don't know" on an answerable question; split into gate refusal (no LLM call) and LLM refusal |
| Truncated / empty answer | Automatic: `finish_reason = length` (the one test-split failure) |
| Judge error | From item 2: the answer was actually right |

**Why.** It decides what to build next. On v1 dev, 15 of 23 wrong answers were retrieval misses, which is why
table-aware parsing is the top accuracy item in `docs/RAG_ARCHITECTURE_OPTIONS.md`.

**How.** A script pre-fills the automatic categories from `item_rows`; the owner tags the rest in a CSV. Run it on the
45 wrong test answers once and on dev after every change.

**Cost.** No tokens (an LLM pre-labeller would cost a little). Half a day to a day.

**Status: done (2026-12-04),** in the same labelling pass as item 2. 53 of 99 answerable test questions were not fully correct. Refused without the gold page 18, incomplete 9, misread 6, arithmetic 5, retrieval 5, reasoning 3, other 3, refused despite the gold page 3, failed 1. Root cause: 38 of 53 (72%) happened when the gold page never reached the model. With the page in context, 78% of answers are fully correct; without it, 27%.

### 4. Noise floor

**What.** Run the same configuration twice and measure how much the score moves with nothing changed.

**Two sources, measured separately:**
- **Answer noise:** regenerate the answers (gpt-oss reasoning is not deterministic). Costs a full dev run.
- **Judge noise:** re-judge the same saved answers. Cheaper: judge tokens only.

**Why.** Item 1 covers "which questions were sampled". This covers "same questions, different randomness". A claimed
improvement must beat both.

**Cost.** ~107K gpt-oss-120b tokens per dev rerun (one day of quota). Judge-only rerun ~60K judge tokens.

**Status: done (2026-12-09).** Answer noise: the v2-prompt dev run, repeated unchanged on 2026-12-08, moved answer accuracy from 47.1% to 48.0% (+1.0 pt, 95% CI −5.9 to +7.8, McNemar 2 / 2, p = 1.00); 4 of 51 scores changed, all on gpt-oss-120b. Judge noise: `python -m evals.judge_noise` re-graded the rerun's 38 judged answers with the same judge, prompt and passages; 38 of 38 correctness grades were the same, and 36 of 38 faithfulness grades. So all of the accuracy noise comes from the generator, and on dev only changes of roughly 8 points or more stand out from a rerun.

### 5. Multi-turn and robustness sets

**What.** New small eval sets alongside FinanceBench:

| Set | Example (companies must be in the 84-filing corpus) | Checks |
|---|---|---|
| Follow-ups | "What was Nike's FY2022 revenue?" → "And the year before?" | company and year carry-over (`query_understanding.py`) |
| Topic switch | … → "What about Adobe?" | the old company is dropped |
| Aliases | "Alphabet" vs "Google", "Meta" vs "Facebook" | company detection |
| Paraphrase and typos | "capex", "capital expenditure", "captial expenditures" | same answer for the same question (consistency) |
| Ambiguous | "What was revenue?" (no company) | asks or refuses instead of guessing |

**Why.** Follow-up carry-over is a feature with only unit tests today. A real bug was found there once ("I don't know"
on a follow-up).

**How.** Store them as Langfuse datasets with a `turns` field; `run_experiment` replays the history. Keep them out of
the test split.

**Cost.** ~20–40 items, a few thousand tokens per run.

**Status: done (2026-12-07).** `evals/datasets/conversations.jsonl` (18 conversations, 28 turns, dev filings only) and
`evals/run_conversations.py` (retrieval mode: no LLM calls; full mode: answers, no cache, no fallback, budget
pre-flight). Not stored as a Langfuse dataset: each conversation is a Langfuse session instead, and the checks need no
judge. Full run: 18/28 turns; carry-over 10/10, topic switches 6/6; the small model refuses short questions (6 of 7
wrong numbers), "Lockheed"/"MSFT" are not aliases, and 2 of 3 ambiguous questions got a guess. Details in
`docs/results.md`.

### 6. Cost per correct answer; accuracy vs coverage

**What.**
- **Cost per correct answer** = total tokens (or $ at list price) ÷ correct answers. It makes a cheaper but weaker
  configuration (the router) comparable with a stronger, pricier one.
- **Coverage** = answered ÷ total; **selective accuracy** = correct ÷ answered. Plot one against the other while
  sweeping a threshold.

**In this system.** The 0.57 gate is a *retrieval relevance* score (dense top-1 cosine), not a confidence that the
answer is right. Sweep it, and the reranker score, offline to see the trade-off. The system says "I don't know"; it
does not ask clarifying questions.

**Which is better** depends on the cost of a wrong answer. In finance a confident wrong number is worse than "I don't
know", which is why the project tracks hallucination (0%) and false refusals (21.4%) separately.

**Cost.** No tokens (existing per-item scores and token counts). Half a day.

**Status: done (2026-12-04).** `python -m evals.coverage <run> [--backfill]`. Eval runs now record gate score, tokens and cost per question; the four earlier runs were backfilled (gate scores recomputed locally, token usage from Langfuse). Cost per correct answer: $0.000795 on test; the router cuts it 11% at the same accuracy. The gate sweep shows the gate filters off-topic questions but barely separates right from wrong answers (median 0.724 vs 0.687), so 0.57 stays and live quality monitoring needs a judge (item 7).

## Part 2. Observability: how does it behave in production?

### 7. Online evaluation

**What.** Score a sample of live answers automatically after they are served.

```
question → answer (served immediately) → Langfuse trace
         → sampler (10–20%, daily cap) → async judge: groundedness, relevance
         → Langfuse score + Prometheus metric rag_online_groundedness → Grafana panel + alert
```

**Groundedness** = every claim in the answer is supported by the retrieved chunks. No gold answer is needed, which is
why it works on live traffic. It is not factual correctness: a grounded answer can still be wrong if retrieval found
the wrong page.

**Watch out.**
- Run the judge off the request path, so users never wait for it.
- Cap it: ~1.5K judge tokens per sampled answer means ≤ ~130 judged answers per day on the free tier.
- Skip cache hits and refusals (nothing new to judge).

**Cost.** 2–3 days. Judge tokens as above. It is the most important missing piece.

**Status: done (2026-12-05).** `app/rag/online_eval.py`, started from `/v1/chat` as a FastAPI background task.
- **Which answers:** fresh answers only (status ok, not a cache hit, not "I don't know"), sampled at
  `ONLINE_EVAL_SAMPLE_RATE` = 20%.
- **Budget:** at most `ONLINE_EVAL_DAILY_CAP` = 30 per UTC day, counted in Redis; if Redis is down, nothing is judged.
  Measured live: 2,345 and 2,354 judge tokens per judgment, so 30/day ≈ 70K of the judge model's 200K. That pool is
  shared with the offline evals, which the budget pre-flight already counts. Set the cap to 0 on a test-split eval
  day.
- **One at a time:** a second sampled answer while a judgment runs is skipped, not queued.
- **Judge:** the offline judge model (qwen3.8-27b), with a prompt without a reference answer
  (`ONLINE_JUDGE_PROMPT`). Groundedness uses the same definition as offline faithfulness, so the two can be
  compared. Relevance asks whether the answer addresses the question.
- **Output:**
  - Langfuse scores `online_groundedness` and `online_relevance` on the answer's trace, with the judge's reason.
  - The judge runs in its own `online-eval` trace, so its tokens never count as the user's cost.
  - Prometheus metrics `rag_online_eval_score{metric}` and `rag_online_evals_total{outcome}`.
  - A row of 5 panels on the RAG service dashboard.
  - An alert when mean groundedness over 6 h is below 0.85 with more than 9 answers judged, with a runbook entry.
    Alert rules: 16 → 17.
- **Verified live:**
  - Two judged answers scored 1 / 1.
  - The user's response time was unaffected (1.7–2.9 s; the judge starts after the response is sent).
  - A cache hit and an "I don't know" were not judged.
  - The first live run found a bug: the background task inherited the request's tracing context, so the judge's
    spans landed inside the user's trace. It now runs in a fresh context (regression test).

### 8. Golden-question canary

**What.** Every few hours, ask a few questions with known answers and alert if an answer changes.

**Watch out.**
- **Generic questions do not work here.** "What is 2 + 2?" or "capital of France?" would be stopped by the relevance
  gate ("I don't know"). Use 3–5 FinanceBench dev questions with numeric gold answers, checked by the numeric matcher
  (no judge tokens).
- Bypass the response cache, or the canary will keep seeing the old answer.
- Check the model id and prompt version on the trace as well.

**Catches:** Groq changing a model behind the same name, the wrong prompt label in production, a broken re-index.

**Cost.** ~1.7K tokens per question: 4 questions × 4 runs per day ≈ 27K gpt-oss-120b tokens (~14% of the daily
quota). One day of work.

**Status: done (2026-12-07).** `app/rag/canary.py`: a loop inside the API answers 4 dev questions (3M capex, Costco
total assets, Amazon revenue growth, Lockheed asset turnover; two per router route) every 6 h through
`pipeline.answer` without the cache. Each answer is `pass`, `wrong_answer` (number off by more than 1%, the
`numeric_match` rule, now shared in `app/rag/numeric.py`), `wrong_source`, `refused`, `fallback` or `outage`. Alert
"Golden-question canary answer wrong" at 2 wrong runs in a row; "not running" after 13 h. A Redis lock keeps one run
per interval across restarts. Live run: 4/4 pass.

### 9. Feedback becomes test cases

**What.** A thumbs-down becomes a reviewed regression test.

```
thumbs down → Langfuse score user_feedback = 0 (exists today) → weekly review queue
            → owner writes the correct answer → Langfuse dataset "regression" → runs in every dev eval
```

**Watch out.**
- Mask PII before a question enters a dataset.
- Keep the regression set separate from the held-out test split, which must stay untouched.
- A human decides the gold answer. The LLM is not retrained; only the tests grow.

**Cost.** One day; no tokens beyond running the (small) set.

**Status: done (2026-12-05).** `evals/feedback.py`, no LLM calls:

```
python -m evals.feedback queue [--days 30]      # 👎 scores in Langfuse -> evals/feedback/<date>_review.csv
python -m evals.feedback add <sheet>            # reviewed rows -> evals/datasets/regression.jsonl (tracked)
python -m evals.feedback upload                 # -> Langfuse dataset financebench-regression
python -m evals.run_experiment --split regression --label <version>
```

- **Queue:** reads each thumbs-down's `rag-chat` span, which exists for every outcome, cached and refused answers
  included. Each row has the question, the answer, its status, the sources (1-based pages) and the user's comment.
  - PII is masked.
  - A question already queued is skipped.
  - A held-out test question is never queued.
  - Rows are flagged when the question duplicates a dev question or a regression case, is a follow-up that needs a
    standalone rewrite, or was served from the cache.
  - The sheets are git-ignored, because they hold real users' questions.
- **Review (the owner):**
  - `decision` (add | skip) and `kind` (answerable | unanswerable).
  - A `gold_answer`, written by a person.
  - Optionally `gold_doc` + `gold_page`, which feed the page-recall metrics.
- **Add:**
  - Validates every row and masks again.
  - Refuses a held-out test question, even one pasted in during review.
  - Appends each case once, in the same item shape as dev and test.
  - Re-running the same sheet adds nothing.
- **Its own split:** `regression` runs next to dev evals but is reported apart, so dev numbers stay comparable
  with every earlier run.
- **Trend:** `rag_feedback_total{value}` counts 👍/👎, with a panel on the RAG service dashboard.
- **Verified with real data:** one 👎 sent through `/v1/feedback` on a live answer (3M's 2022 R&D question, answered
  "I don't know"). It produced one review row with the question, answer, sources and comment; the three existing 👍
  were ignored. `add` on the unreviewed sheet wrote nothing ("not reviewed yet: 1"). The regression set stays empty
  until the owner reviews a case.

### 10. SLOs with error-budget alerts

**What.** A few targets with error budgets, alerted on burn rate instead of fixed thresholds.

| SLO | Target | Counts as bad |
|---|---|---|
| Availability | 99% of `/v1/chat` requests succeed | 5xx (503 outages included). "I don't know" and blocked injections are successes |
| Latency | 95% under 5 s | slower requests (cache hits excluded or tracked separately) |
| Groundedness (quality SLO, needs item 7) | ≥ 95% of sampled answers grounded | judged ungrounded |

A 99% target allows 1% failures: about 432 minutes a month in downtime terms, or 1 in 100 requests. A **burn-rate
alert** fires when the budget is being spent too fast: for example 14.4× the allowed rate over 1 h (the budget would
be gone in ~2 days), confirmed over 5 min so a single blip does not page.

**Watch out.** On a laptop, 99% is a notional target. The value is the method: it replaces the current fixed
thresholds (5xx > 5%, p95 > 8 s) with alerts tied to user impact.

**Cost.** One day; Prometheus recording and alert rules only.

**Status: done (2026-12-04).** Availability 99% and latency 95% within 8 s on `/v1/chat` over 30 days, each with a fast (14.4x over 1 h, confirmed over 5 min) and a slow (6x over 6 h, confirmed over 30 min) burn-rate alert, and a 20-request traffic floor. They replace the fixed 5xx and p95 rules (removed with `deleteRules`); 16 rules in total. Dashboard row "SLOs and error budget"; Prometheus retention 30 days. The availability budget currently reads −354% because the failure drills' 699 deliberate 503s are still in the 30-day window.

### 11. Link metrics to traces

**What.** Click a slow request on a Grafana latency panel and open its Langfuse trace.

**How.**
- Attach the Langfuse trace id as a **Prometheus exemplar** to each observation in the latency histogram.
- Enable exemplar storage in Prometheus (`--enable-feature=exemplar-storage`; the metrics endpoint must serve
  OpenMetrics).
- Add a Grafana data link from the exemplar to the Langfuse trace URL.

**Watch out.** Exemplars attach to individual observations (the dots on a histogram panel), not to an average. The
Langfuse trace shows the guardrail, retrieval and generation spans; Redis/Qdrant detail would need extra spans.

**Cost.** One day; no tokens. A strong live demo.

**Status: done (2026-12-04).** The middleware attaches the trace id to `http_request_duration_seconds`; `/metrics` negotiates OpenMetrics; Prometheus runs with exemplar storage; the Grafana datasource links `trace_id` to `LANGFUSE_BASE_URL/project/LANGFUSE_PROJECT_ID/traces/<id>`. Verified live with off-topic questions (relevance gate, no LLM call): the exemplars reached Prometheus with the same trace ids as the API responses.

### 12. Quota forecast alert

**What.** Predict when a model's daily quota will run out, not just that 80% is used (today's alert).

**How.** Groq's limit is 200K tokens per model on a **rolling** 24 h window, so old usage ages out. Forecast from
`llm_tokens_total` with Prometheus `predict_linear` over the last hour, then alert when exhaustion is less than 2 h
away. Track each model separately (gpt-oss-120b, gpt-oss-20b, judge).

Example: 160K used in the window, burning 20K/hour, so 40K remaining lasts ~2 h. That triggers the alert.

**Watch out.** Eval runs burn fast and then stop, so use a short window and a minimum burn rate to avoid noise.

**Cost.** Half a day; no tokens. Quota exhaustion has been the project's most common failure.

**Status: done (2026-12-04).** Grafana rule "Groq quota runs out within 2 hours at the current burn rate" (`for: 10m`, burn > 3K tokens/h), a "hours left" panel on the RAG service dashboard, and a runbook entry. Validated against Prometheus (expression and arithmetic) and evaluated healthy in Grafana; not fired live, because that would spend real quota. Alert rules: 13 → 14.

### 13. Structured logs + Loki (the third pillar)

**What.** JSON logs with a trace id, collected by Loki and searchable in Grafana.

| Pillar | Answers | Here |
|---|---|---|
| Metrics | What is happening, how much? | Prometheus |
| Traces | Where, in which step of which request? | Langfuse |
| Logs | What exactly happened (error text, retries)? | **missing** |

```json
{"ts": "2026-12-04T10:30:00Z", "level": "ERROR", "service": "rag-api", "trace_id": "abc123",
 "stage": "llm_generation", "model": "openai/gpt-oss-120b", "error": "rate_limit", "retry": 3}
```

**Watch out.**
- The same rule as for metrics applies: no question text, keys or PII in logs.
- Loki plus a collector adds ~300–500 MB RAM on a 16 GB laptop that is already tight.

**Cost.** One day; no tokens.

**Status: done (2026-12-07).** The API writes its JSON log lines to a rotated file too (`LOG_FILE`); Grafana Alloy
tails it read-only (no Docker socket) into Loki 3.7.11 (7-day retention, labels `service` and `level`); Grafana's Loki
datasource turns each `trace_id` into a Langfuse link; a "Logs" dashboard row; Prometheus scrapes Loki and Alloy.
Measured memory: Loki 97 MiB, Alloy 230 MiB.

## Recommended order

1. **Items 1, 2 and 3.** Free, fast, and they make every number already published defensible. *(Done.)*
2. **Items 7 and 11.** Quality monitored live, and an alert leads straight to the trace. *(Done.)*
3. **Items 12 and 10.** Better alerts for the failures this project actually had (quota, outages). *(Done.)*
4. **Items 8, 9, 6, 5, 4 and 13** as time and quota allow. *(6 and 9 done.)* The judge rubric fix from item 2 was
   tried on 2026-12-07 and not adopted: judge prompt v2 agreed with the 76 human labels exactly as often as v1
   (kappa 0.72 both; `docs/results.md`, "Judge rubric fix"). Items 8, 5 and 13 are done (2026-12-07), and item 4 on 2026-12-09.

Results of each item go into `docs/results.md`, with what was measured and why, like every other change.
