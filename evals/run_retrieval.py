"""Retrieval-only experiments: no LLM calls, no Groq tokens. Compare retrieval configs on a split.

  python -m evals.run_retrieval --split dev                 # all configs below
  python -m evals.run_retrieval --split dev --only v2-rerank-base --collection financebench_..._v2
  python -m evals.run_retrieval --split dev --only serving --fail-under ctx_recall@4=0.5   # gate in one go
  python -m evals.run_retrieval --split dev --only serving --shard 2/6 --out s2.json      # CI: one matrix job each
  python -m evals.run_retrieval --only serving --merge s*.json --fail-under ctx_recall@4=0.5  # CI: merge + gate

Metrics on answerable items (gold page = doc_name + 0-based page):
  ctx_recall@4  gold page among the chunks the LLM actually sees (top_k=4) <- the metric that matters most
  page_recall@1/@3/@10, doc_recall@4, mrr@10, retrieval latency p50/p95 (GPU embed + Qdrant + rerank)
Writes evals/results/<date>_<split>_retrieval.json.
"""

import argparse
import json
import statistics
import sys
import time
from dataclasses import replace
from datetime import date
from pathlib import Path

from app.rag.retrieval import RetrievalConfig, retrieve
from app.rag.vectorstore import qdrant
from evals.eval_data import load_items
from evals.run_experiment import RESULTS_DIR, parse_gates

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


def item_rows(cfg: RetrievalConfig, items: list[dict]) -> list[dict]:
    """One row per item; metrics are computed from rows, so shards (CI matrix jobs) merge exactly."""
    rows = []
    retrieve("warm-up", cfg.with_top_k(EVAL_K))  # load models before timing
    for it in items:
        question, meta = it["input"]["question"], it["metadata"]
        if meta["kind"] == "unanswerable":
            # Only the relevance-gate score is used, and it comes from the dense probe: skip the reranker.
            res = retrieve(question, replace(cfg, reranker=None).with_top_k(1))
            rows.append({"id": meta.get("id"), "kind": "unanswerable", "gate": round(res.gate_score, 4)})
            continue
        gold = {(e["doc_name"], e["page"]) for e in it["expected_output"]["evidence"]}
        t = time.perf_counter()
        res = retrieve(question, cfg.with_top_k(EVAL_K))
        latency = (time.perf_counter() - t) * 1000
        got = [(h.doc_name, h.page) for h in res.hits]
        rows.append(
            {
                "id": meta.get("id"),
                "kind": "answerable",
                "rank": next((i for i, x in enumerate(got, 1) if x in gold), None),
                "doc_hit": any(d in {d for d, _ in gold} for d, _ in got[: cfg.top_k]),
                "latency_ms": round(latency, 1),
                "filter": res.filter_used,
                "gate": round(res.gate_score, 4),
            }
        )
    return rows


def aggregate(rows: list[dict], cfg: dict) -> dict:
    answerable = [r for r in rows if r["kind"] == "answerable"]
    top_k, n = cfg["top_k"], len(answerable)

    def recall(k: int) -> float:
        return round(sum(1 for r in answerable if r["rank"] and r["rank"] <= k) / n, 4)

    latencies = sorted(r["latency_ms"] for r in answerable)
    filters: dict[str, int] = {}
    for r in answerable:
        filters[r["filter"]] = filters.get(r["filter"], 0) + 1
    return {
        "config": cfg,
        "n_answerable": n,
        f"ctx_recall@{top_k}": recall(top_k),
        "page_recall@1": recall(1),
        "page_recall@3": recall(3),
        "page_recall@10": recall(10),
        f"doc_recall@{top_k}": round(sum(r["doc_hit"] for r in answerable) / n, 4),
        "mrr@10": round(statistics.mean(1 / r["rank"] if r["rank"] else 0.0 for r in answerable), 4),
        "latency_ms_p50": round(statistics.median(latencies), 1),
        "latency_ms_p95": round(latencies[int(0.95 * (len(latencies) - 1))], 1),
        "filters_used": filters,
        "gate_min_answerable": min(r["gate"] for r in answerable),
        "gate_unanswerable": sorted(round(r["gate"], 3) for r in rows if r["kind"] == "unanswerable"),
        "rows": rows,
    }


def evaluate(cfg: RetrievalConfig, items: list[dict]) -> dict:
    return aggregate(item_rows(cfg, items), dict(cfg.__dict__))


def merge(paths: list[Path], name: str) -> dict:
    """Combine shard files (same config, disjoint items) into one result, as if run in one go."""
    parts = [json.loads(p.read_text(encoding="utf-8"))[name] for p in paths]
    if any(p["config"] != parts[0]["config"] for p in parts):
        raise SystemExit("shards were run with different retrieval configs")
    rows = [r for p in parts for r in p["rows"]]
    if len({r["id"] for r in rows}) != len(rows):
        raise SystemExit("shards overlap (duplicate item ids)")
    return aggregate(rows, parts[0]["config"])


def check_gates(name: str, r: dict, fail_under: list[str]) -> list[str]:
    return [f"{name}: {k}={r.get(k)} < {v}" for k, v in parse_gates(fail_under).items() if r.get(k, -1) < v]


def report(name: str, r: dict) -> None:
    print(
        f"{name:52} ctx@4 {r['ctx_recall@4']:.3f} | @1 {r['page_recall@1']:.3f} @10 {r['page_recall@10']:.3f} "
        f"| doc@4 {r['doc_recall@4']:.3f} | mrr {r['mrr@10']:.3f} | p50 {r['latency_ms_p50']:.0f} ms "
        f"p95 {r['latency_ms_p95']:.0f} ms | n={r['n_answerable']}",
        flush=True,
    )


def serving_config() -> RetrievalConfig:
    """Exactly what the API ships (settings), minus the gate skip: every answerable question is fully retrieved."""
    return replace(RetrievalConfig.from_settings(), skip_below_gate=None)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["dev", "test"], default="dev")
    ap.add_argument("--only", nargs="*", help="config names to run ('serving' = current settings)")
    ap.add_argument("--collection", default="", help="physical collection (e.g. a re-indexed v2) instead of the alias")
    ap.add_argument("--out", type=Path, help="results file (default evals/results/<date>_<split>_retrieval.json)")
    ap.add_argument(
        "--fail-under", nargs="*", default=[], metavar="METRIC=VALUE", help="CI gate, e.g. ctx_recall@4=0.5"
    )
    ap.add_argument("--shard", help="K/N: every N-th item starting at K (CI matrix jobs); combine with --merge")
    ap.add_argument("--merge", nargs="+", type=Path, metavar="FILE", help="merge shard files, then apply the gates")
    args = ap.parse_args()

    if args.merge:
        name = (args.only or ["serving"])[0]
        r = merge(args.merge, name)
        report(f"{name} (merged {len(args.merge)} shards)", r)
        if args.out:
            args.out.write_text(json.dumps({name: r}, indent=2) + "\n", encoding="utf-8")
        if failures := check_gates(name, r, args.fail_under):
            print("GATE FAILED:\n  " + "\n  ".join(failures))
            sys.exit(1)
        return

    items = load_items(args.split)
    if args.shard:
        k, n = (int(x) for x in args.shard.split("/"))
        items = items[k - 1 :: n]
    RESULTS_DIR.mkdir(exist_ok=True)
    out = args.out or RESULTS_DIR / f"{date.today().isoformat()}_{args.split}_retrieval.json"
    results = json.loads(out.read_text(encoding="utf-8")) if out.exists() else {}
    failures = []
    for name, cfg in {"serving": serving_config(), **CONFIGS}.items():
        if name == "serving" and not (args.only and "serving" in args.only):
            continue  # the serving config duplicates one of CONFIGS; run it only when asked (CI)
        if args.only and name not in args.only:
            continue
        if args.collection:
            cfg = RetrievalConfig(**{**cfg.__dict__, "collection": args.collection})
            name = f"{name}@{args.collection}"
        r = evaluate(cfg, items)
        results[name] = r
        report(name, r)
        out.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")  # after EACH config: crash-safe
        failures += check_gates(name, r, args.fail_under)
    qdrant().close()
    print(f"saved {out}")
    if failures:
        print("GATE FAILED:\n  " + "\n  ".join(failures))
        sys.exit(1)


if __name__ == "__main__":
    main()
