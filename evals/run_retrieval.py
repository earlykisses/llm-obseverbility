"""Retrieval-only experiments: no LLM calls, no Groq tokens. Compare retrieval configs on a split.

  python -m evals.run_retrieval --split dev                 # all configs below
  python -m evals.run_retrieval --split dev --only v2-rerank-base --collection financebench_..._v2

Metrics on answerable items (gold page = doc_name + 0-based page):
  ctx_recall@4  gold page among the chunks the LLM actually sees (top_k=4) <- the metric that matters most
  page_recall@1/@3/@10, doc_recall@4, mrr@10, retrieval latency p50/p95 (GPU embed + Qdrant + rerank)
Writes evals/results/<date>_<split>_retrieval.json.
"""

import argparse
import json
import statistics
import time
from datetime import date

from app.rag.retrieval import RetrievalConfig, retrieve
from app.rag.vectorstore import qdrant
from evals.eval_data import load_items
from evals.run_experiment import RESULTS_DIR

RERANK_BASE = "BAAI/bge-reranker-base"
RERANK_M3 = "BAAI/bge-reranker-v2-m3"
CONFIGS: dict[str, RetrievalConfig] = {
    "v0-dense": RetrievalConfig(),
    "v1-dense+company": RetrievalConfig(company_filter=True),
    "v1-dense+company+year": RetrievalConfig(company_filter=True, year_filter=True),
    "v1-hybrid": RetrievalConfig(hybrid=True),
    "v1-hybrid+company+year": RetrievalConfig(hybrid=True, company_filter=True, year_filter=True),
    "v2-dense+filters+rerank-base": RetrievalConfig(company_filter=True, year_filter=True, reranker=RERANK_BASE),
    "v2-hybrid+filters+rerank-base": RetrievalConfig(
        hybrid=True, company_filter=True, year_filter=True, reranker=RERANK_BASE
    ),
    "v2-hybrid+filters+rerank-m3": RetrievalConfig(
        hybrid=True, company_filter=True, year_filter=True, reranker=RERANK_M3
    ),
    "v2-dense+filters+rerank-m3": RetrievalConfig(company_filter=True, year_filter=True, reranker=RERANK_M3),
}
EVAL_K = 10


def evaluate(cfg: RetrievalConfig, items: list[dict]) -> dict:
    answerable = [i for i in items if i["metadata"]["kind"] == "answerable"]
    unanswerable = [i for i in items if i["metadata"]["kind"] == "unanswerable"]
    top_k = cfg.top_k
    hits_at = {1: 0, 3: 0, top_k: 0, 10: 0}
    doc_at_k, rr, latencies, filters, gates = 0, [], [], {}, []
    retrieve("warm-up", cfg.with_top_k(EVAL_K))  # load models before timing
    for it in answerable:
        gold = {(e["doc_name"], e["page"]) for e in it["expected_output"]["evidence"]}
        gold_docs = {d for d, _ in gold}
        t = time.perf_counter()
        res = retrieve(it["input"]["question"], cfg.with_top_k(EVAL_K))
        latencies.append((time.perf_counter() - t) * 1000)
        got = [(h.doc_name, h.page) for h in res.hits]
        rank = next((i for i, x in enumerate(got, 1) if x in gold), None)
        for k in hits_at:
            hits_at[k] += bool(rank and rank <= k)
        doc_at_k += any(d in gold_docs for d, _ in got[:top_k])
        rr.append(1 / rank if rank else 0.0)
        filters[res.filter_used] = filters.get(res.filter_used, 0) + 1
        gates.append(res.gate_score)
    un_gates = [retrieve(i["input"]["question"], cfg.with_top_k(1)).gate_score for i in unanswerable]
    n = len(answerable)
    latencies.sort()
    return {
        "config": {k: v for k, v in cfg.__dict__.items()},
        "n_answerable": n,
        f"ctx_recall@{top_k}": round(hits_at[top_k] / n, 4),
        "page_recall@1": round(hits_at[1] / n, 4),
        "page_recall@3": round(hits_at[3] / n, 4),
        "page_recall@10": round(hits_at[10] / n, 4),
        f"doc_recall@{top_k}": round(doc_at_k / n, 4),
        "mrr@10": round(statistics.mean(rr), 4),
        "latency_ms_p50": round(statistics.median(latencies), 1),
        "latency_ms_p95": round(latencies[int(0.95 * (len(latencies) - 1))], 1),
        "filters_used": filters,
        "gate_min_answerable": round(min(gates), 4),
        "gate_unanswerable": [round(g, 3) for g in sorted(un_gates)],
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["dev", "test"], default="dev")
    ap.add_argument("--only", nargs="*", help="config names to run")
    ap.add_argument("--collection", default="", help="physical collection (e.g. a re-indexed v2) instead of the alias")
    args = ap.parse_args()
    items = load_items(args.split)
    RESULTS_DIR.mkdir(exist_ok=True)
    out = RESULTS_DIR / f"{date.today().isoformat()}_{args.split}_retrieval.json"
    results = json.loads(out.read_text(encoding="utf-8")) if out.exists() else {}
    for name, cfg in CONFIGS.items():
        if args.only and name not in args.only:
            continue
        if args.collection:
            cfg = RetrievalConfig(**{**cfg.__dict__, "collection": args.collection})
            name = f"{name}@{args.collection}"
        r = evaluate(cfg, items)
        results[name] = r
        print(
            f"{name:52} ctx@4 {r['ctx_recall@4']:.3f} | @1 {r['page_recall@1']:.3f} @10 {r['page_recall@10']:.3f} "
            f"| doc@4 {r['doc_recall@4']:.3f} | mrr {r['mrr@10']:.3f} | p50 {r['latency_ms_p50']:.0f} ms "
            f"p95 {r['latency_ms_p95']:.0f} ms",
            flush=True,
        )
        out.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")  # after EACH config: crash-safe
    qdrant().close()
    print(f"saved {out}")


if __name__ == "__main__":
    main()
