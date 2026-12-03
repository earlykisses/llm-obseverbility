# RAG architecture options: where this system stands and what could come next

This project's focus is **LLM evaluation and observability**, not RAG for its own sake. This document compares the
retrieval architecture used here with two well-known alternatives: a "production financial RAG" stack and PageIndex
(vectorless RAG). Each one is a candidate that the project's eval and observability tooling can measure: is it worth
its cost? Nothing here is implemented yet; it is analysis, written 2026-12-03.

## 1. What this system uses today

| Stage | Component | Type |
|---|---|---|
| Query understanding | rule-based company + fiscal-year detection (`app/rag/query_understanding.py`) | metadata filter |
| Candidate search | `BAAI/bge-base-en-v1.5`, top 30 from Qdrant | **bi-encoder**, dense only |
| Reranking | `BAAI/bge-reranker-v2-m3`, 30 → 4 | **cross-encoder** |
| Relevance gate | dense top-1 cosine ≥ 0.57, otherwise "I don't know" without an LLM call | threshold |
| BM25 / hybrid | sparse vectors stored (fastembed), hybrid RRF implemented | **off**: measured worse |

**So: dense bi-encoder retrieval + metadata filters + cross-encoder reranking. Not hybrid, not BM25.**

Why hybrid is off (dev, 51 questions, gold page among the 4 chunks the LLM sees; `docs/results.md`):

| Config | In LLM context |
|---|---|
| dense + company/year filters | 49.0% |
| hybrid (dense + BM25, RRF) + filters | 37.2% |
| **dense + filters + bge-reranker-v2-m3 (shipped)** | **56.9%** |
| hybrid + filters + bge-reranker-v2-m3 | 54.9% |

Generic financial terms ("revenue", "total", "fiscal") appear on hundreds of pages per filing, so BM25 dilutes the
dense ranking.

## 2. "Naive" vs "production" financial RAG, layer by layer against this system

| Layer | Naive RAG (~19–50%) | Production financial RAG (claimed 90%+) | This system | Verdict |
|---|---|---|---|---|
| Parsing | raw text (pypdf), broken tables | layout-aware Markdown/HTML tables with unit headers | pypdf raw text; tables flattened | **Gap**: likely the largest for numeric questions |
| Chunking | fixed 500-token windows | intact tables + hierarchical section metadata | page-aware 400-token chunks that never cross pages | **Partial**: tables can split inside a page; no section metadata |
| Retrieval | single-shot dense search | metadata filter + hybrid + cross-encoder rerank | metadata filter + cross-encoder rerank; hybrid measured and rejected | **Already at this level**, apart from hybrid, which the data says hurts. Re-test hybrid after table-aware parsing |
| Context gathering | static top-k chunks | multi-hop agent loop (search + grep + read_page) | static top 4 | **Gap**: right filing found 92% of the time, right page only 59% |
| Calculation | LLM mental math | sandboxed Python + unit checks | LLM computes; prompt v2 shows the formula and inputs | **Gap**: arithmetic and unit slips remain possible |

**On "90%+":** the FinanceBench paper (2023) reports about 50% for a per-document vector store, about 79% for long
context, and about 85% when the model is handed the exact evidence pages. Claims above that depend heavily on which
questions, which judge and how lenient the grading is. Verifying such a claim is exactly what this project's eval
harness is for.

## 3. Standard vector RAG vs PageIndex (vectorless RAG)

| Dimension | Standard vector RAG (this system) | PageIndex (vectorless) |
|---|---|---|
| Indexing unit | text chunks (here: 400 tokens, page-aware) | hierarchical JSON tree mapped to exact page ranges |
| Storage | vector database (Qdrant) | lightweight JSON tree + raw pages |
| Retrieval | cosine similarity / ANN, then rerank | multi-step LLM reasoning over section titles and summaries |
| Context integrity | can split tables from headers or footnotes | keeps complete pages and full tables |
| Cross-references | weak on multi-hop links ("see Note 9") | follows references in its reasoning loop |
| Latency and cost | fast: retrieval ~0.1–0.7 s here, low token overhead | slower: several LLM navigation calls per question, roughly 3–10x the tokens |

**Why it fits FinanceBench:**
- 10-K filings are highly structured (Item 7 MD&A, Item 8 statements, Notes 1–20), so a section tree is natural.
- The measured weakness is picking the right page *inside* the right filing (92% → 59%), which is what tree
  navigation targets.
- Whole statement pages reach the model intact.

**Costs for this project:**
- Several LLM calls per question. On Groq's free tier (8K tokens/min, 200K/day) a dev eval would not fit in a day,
  and latency goes from seconds to tens of seconds.
- Navigation choices vary from run to run, which adds eval noise.
- Building the tree needs an LLM pass (or a rule-based table-of-contents parser) over all 84 filings.

**Best fit, a mix of both:**
1. Keep vector search + filters to **choose the filing** (already 92%).
2. Use **PageIndex-style navigation inside that filing** (table of contents → section → page) to choose the page
   (today 59%).
3. Send the full statement pages to a **Python calculator** for the arithmetic.

The expensive reasoning then runs only where the data shows accuracy is lost.

## 4. What it would take to reach ~80% answer accuracy

From the v1 dev run: when the gold page reaches the LLM (~59% of questions) answers are ~73% correct; when it doesn't
(~41%), ~17%. Overall ≈ 0.59 × 0.73 + 0.41 × 0.17 ≈ **50%**, which matches the measurement. Reaching ~80% needs
**both**: the gold page in context for ~95% of questions, and ~83% correct when it is there.

| Lever | Method | Main cost |
|---|---|---|
| Retrieval | layout-aware table parsing; statement-type metadata (capex → cash flow statement) | re-index; parsing work |
| Retrieval | query decomposition: one sub-query per needed figure | +1 small LLM call per question |
| Retrieval | send whole filing sections (long context) or navigate inside the filing (PageIndex) | 3–20x tokens; not feasible on Groq's free tier |
| Retrieval | top_k 4 → 8–10; financial synonym expansion; fine-tuned embedder/reranker | ~2x tokens; upkeep; GPU hours (avoid test-set leakage) |
| Answering | Python calculator step; larger reasoning budget (an answer was truncated at 768 tokens) | +1 call on numeric questions; more output tokens |
| Answering | financial definitions glossary for judgment questions (6.5/17 correct); few-shot examples from dev | prompt tokens |
| Measurement | error taxonomy of the 23 wrong dev answers; manual audit of ~20 judge verdicts | free; decides what to build first |

The full costed list is in report §11.1. Realistically, the free-tier-friendly steps (table parsing, synonyms,
top_k, calculator) could reach roughly 58–65%. ~80% most likely needs long-context or decomposition approaches,
which need more token throughput: a paid tier, Gemini's free tier (long context, higher per-minute limits) if the
Google project is restored, or a local model for the helper steps.

## 5. How this connects to evaluation and observability

The point of this project is that it can **prove** whether any of these architectures is worth its cost:

| Already measured by the harness | New observability needs an agentic / PageIndex system would add |
|---|---|
| accuracy, faithfulness, hallucination (LLM judge + numeric match) | **trajectory evaluation:** did the agent ever *visit* the gold page ("trajectory recall")? |
| gold-page recall@k, offline and free | **steps per question:** loop depth, dead ends, backtracking |
| tokens, cost and latency per answer (Langfuse + Prometheus) | **cost per correct answer**; the accuracy / latency / cost trade-off curve |
| budget pre-flight, invalid-run marking | **per-question step and token budgets**, so one runaway loop cannot spend a day's quota |
| one trace per question | **nested traces:** each navigation step as a span, to see where an agent goes wrong |

**Recommended order:**
1. Finish the held-out test split, so the current system has its official number.
2. If one architecture experiment follows, start with **table-aware parsing**. It is the cheapest with the
   highest likely impact, it can be measured offline for free with `evals/run_retrieval.py`, and it doesn't multiply
   tokens.
3. Then consider PageIndex-style in-filing navigation, measured with the trajectory metrics above.
