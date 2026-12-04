"""Merge shard result files into one result (metrics recomputed from the per-item rows).

  python -m evals.merge_results evals/results/*_test_v0-baseline_shard1of2.json evals/results/*_shard2of2.json

Refuses to merge shards with different configs, splits or labels, missing/duplicate items, or invalid shards.
"""

import argparse
import json
import sys
from pathlib import Path

from evals.evaluators import summarize
from evals.run_experiment import RESULTS_DIR

SAME = ("label", "split", "config")


def _only_answer_failures(r: dict) -> bool:
    """An invalid shard whose only problem is items that ended in llm_error (e.g. an empty, truncated completion)."""
    return all(p.startswith("LLM errors/skips: {'llm_error'") for p in r.get("problems", [])) and bool(r["problems"])


def merge(records: list[dict], count_errors_as_wrong: bool = False) -> dict:
    first = records[0]
    for r in records[1:]:
        for key in SAME:
            if r[key] != first[key]:
                raise ValueError(f"shards differ in {key!r}: {first[key]!r} vs {r[key]!r}")
    bad = [r.get("shard") for r in records if not r.get("valid")]
    accepted = [
        r.get("shard") for r in records if not r.get("valid") and count_errors_as_wrong and _only_answer_failures(r)
    ]
    if set(bad) - set(accepted):
        raise ValueError(f"invalid shard(s) {bad}: re-run them before merging (or see --count-errors-as-wrong)")
    shards = sorted(r["shard"] for r in records)
    n = int(shards[0].split("/")[1])
    if shards != [f"{k}/{n}" for k in range(1, n + 1)]:
        raise ValueError(f"need shards 1..{n}, got {shards}")
    rows = [row for r in records for row in r["item_rows"]]
    ids = [row["id"] for row in rows]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate items across shards")
    metrics = summarize(
        [
            (
                {"kind": row["kind"]},
                {
                    "status": row["status"],
                    "latency_s": row["latency_s"],
                    "route": row.get("route"),
                    "usage": row.get("usage"),
                },
                row["metrics"],
            )
            for row in rows
        ]
    )
    models = {}
    for r in records:
        for m, c in r["models_used"].items():
            models[m] = models.get(m, 0) + c
    # The router legitimately uses two models (same rule as run_experiment); anything beyond that is a silent swap.
    cfg = first["config"] if isinstance(first["config"], dict) else {}
    allowed = 2 if (cfg.get("router") or {}).get("enabled") else 1
    problems = [] if len(models) <= allowed else [f"unexpected answering models: {models}"]
    failed = sum(1 for row in rows if row["status"] == "llm_error")
    if accepted:
        problems_note = f"{failed} item(s) ended in llm_error and are scored as wrong (shards {accepted})"
    return {
        **{k: first[k] for k in SAME},
        "shard": None,
        "merged_from": [f"{r['date']} shard {r['shard']}" for r in records],
        "date": max(r["date"] for r in records),
        "items": len(rows),
        "judge": all(r["judge"] for r in records),
        "valid": not problems,
        "problems": problems,
        "errors_counted_as_wrong": problems_note if accepted else None,
        "models_used": models,
        "duration_s": round(sum(r["duration_s"] for r in records), 1),
        "metrics": metrics,
        "langfuse": [r["langfuse"] for r in records],
        "item_rows": sorted(rows, key=lambda row: row["id"]),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+", type=Path)
    ap.add_argument(
        "--count-errors-as-wrong",
        action="store_true",
        help="accept shards invalid only because some answers failed (llm_error) and score those as wrong; "
        "outages, quota skips and model swaps are still refused. Recorded in the merged file.",
    )
    args = ap.parse_args()
    merged = merge([json.loads(f.read_text(encoding="utf-8")) for f in args.files], args.count_errors_as_wrong)
    out = RESULTS_DIR / f"{merged['date']}_{merged['split']}_{merged['label']}.json"
    out.write_text(json.dumps(merged, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(merged["metrics"], indent=2))
    print(f"saved {out}")
    return 0 if merged["valid"] else 2


if __name__ == "__main__":
    sys.exit(main())
