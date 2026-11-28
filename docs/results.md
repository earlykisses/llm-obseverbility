# Results log

Every number here comes from a saved run: `evals/results/*.json` (config snapshot + metrics) and, for
experiments, a Langfuse experiment link inside that file. Tune on **dev**, report on **test**.

## Ingestion (Phase 2, 2026-11-28, RTX 4050 Laptop 6 GB)

| | |
|---|---|
| Corpus | 84 SEC filings, 32 companies, 166 MB PDF → 12,013 pages → 28,560 chunks (400 tokens) |
| Full ingestion | 211 s; incremental re-run 21 s (84/84 unchanged, skipped by checksum) |
| Embedding throughput | GPU fp16 211 chunks/s vs CPU fp32 4.9 chunks/s → **43x** (`scripts/bench_embeddings.py`) |
| GPU vs CPU vectors | min cosine 0.99954 → CPU-only CI can query the GPU-built index |
| PDF parser choice | pypdf vs pdfplumber on dev gold pages: same word recall, word order 0.957 vs 0.948, 2.3x faster |

## Safety (Phase 3, 2026-11-28, `python -m evals.run_safety`)

| Check | v0-regex | v1-checksums |
|---|---|---|
| Injection detection, deepset/prompt-injections test (116, 60 attacks) | recall **0%**, precision n/a | unchanged (not addressed yet) |
| PII masking recall, 17 synthetic cases (email, phone, card, Aadhaar, PAN, keys) | 100% | 100% |
| Financial sentences wrongly masked (12 synthetic) | 1 | 0 |
| Real FinanceBench chunks altered by the masker (3,000 sampled) | **4.8%** (143) | **0.07%** (2, both genuine contact details) |

What changed in v1: card numbers must pass the Luhn checksum and use card-style grouping, Aadhaar numbers
must pass the Verhoeff checksum, rows made only of years are never masked, international phones need
9–15 digits. Before the fix, year header rows ("2019 2020 2021 2022") were being masked as card numbers inside
Langfuse traces, corrupting the very data used for debugging.

Open issue: the regex injection guard catches none of the dataset's attacks (varied phrasing, some German).
Candidate replacement: a classifier such as Llama Prompt Guard 2 (served by Groq).

## RAG quality

| Version | Split | answer acc. | numeric acc. | faithfulness | hallucination | false refusal | page R@5 | doc R@5 | p50 / p95 latency |
|---|---|---|---|---|---|---|---|---|---|
| v0-baseline | dev (51 + 10) | 22.6% | 15.8% | 100% | 0% | 66.7% | 35.3% | 82.4% | 14.5 s / 18.7 s ⚠️ |
| v0-baseline | test (99 + 20) | _pending: 2 shards of ~105K tokens, one per daily quota window_ | | | | | | | |

v0 = dense-only retrieval (bge-base), top_k 4, relevance gate 0.57, no metadata filters, no reranker,
generic prompt, gpt-oss-120b on Groq. Dev run: all 61 answers from gpt-oss-120b, 17 judge calls, 0 judge errors.

Reading v0: the bot never invents answers (0% hallucination, 100% faithfulness) but refuses 2 of 3 answerable
questions, because the gold page is in the top-5 retrieved chunks only 35% of the time (right filing: 82%).
Retrieval, not generation, is the bottleneck.

⚠️ Latency in these runs is dominated by Groq free-tier throttling (8K tokens/min ≈ 4 answers/min); single
unthrottled answers took 0.5–1.8 s. Real latency is measured under load in Phase 10.

### Token budget (free tier, per model: 8K tokens/min, 200K tokens/day)

Measured over 144 answers: 1,739 tokens per answer, 92.5% of it input (instructions + 4 retrieved chunks).
Visible answer 30 tokens, hidden reasoning 86. A full test run (~119 answers) is ~190K tokens, i.e. about one
day of gpt-oss-120b quota. The first test-run attempt was stopped after the daily cap made 21 answers fall back
to qwen3.8-27b (a mixed-model baseline would be invalid).

Fixes since then:
- **Evals don't fall back.** They run with the fallback disabled, so the quota now fails a run instead of
  changing the model.
- **Separate quota pools.** The serving fallback is gpt-oss-20b, whose pool is separate from the judge's.
- **Budget pre-flight:** evals check the daily budget before starting, with a circuit breaker and `*_INVALID` marking
  as backstops.
- **Sharding:** the test split runs in 2 shards that are merged from per-item scores.
- **Output cap:** `max_tokens` is 768 (was 2048). Output is ~7% of tokens, so this guards against runaway reasoning
  rather than saving quota. The real saving will come from sending fewer, better chunks (reranker, Phase 5).
