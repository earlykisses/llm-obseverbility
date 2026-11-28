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


def merge(records: list[dict]) -> dict:
    first = records[0]
    for r in records[1:]:
        for key in SAME:
            if r[key] != first[key]:
                raise ValueError(f"shards differ in {key!r}: {first[key]!r} vs {r[key]!r}")
    bad = [r.get("shard") for r in records if not r.get("valid")]
    if bad:
        raise ValueError(f"invalid shard(s) {bad}: re-run them before merging")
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
                {"status": row["status"], "latency_s": row["latency_s"], "route": row.get("route")},
                row["metrics"],
            )
            for row in rows
        ]
    )
    models = {}
    for r in records:
        for m, c in r["models_used"].items():
            models[m] = models.get(m, 0) + c
    return {
        **{k: first[k] for k in SAME},
        "shard": None,
        "merged_from": [f"{r['date']} shard {r['shard']}" for r in records],
        "date": max(r["date"] for r in records),
        "items": len(rows),
        "judge": all(r["judge"] for r in records),
        "valid": len(models) <= 1,
        "problems": [] if len(models) <= 1 else [f"several answering models: {models}"],
        "models_used": models,
        "duration_s": round(sum(r["duration_s"] for r in records), 1),
        "metrics": metrics,
        "langfuse": [r["langfuse"] for r in records],
        "item_rows": sorted(rows, key=lambda row: row["id"]),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+", type=Path)
    args = ap.parse_args()
    merged = merge([json.loads(f.read_text(encoding="utf-8")) for f in args.files])
    out = RESULTS_DIR / f"{merged['date']}_{merged['split']}_{merged['label']}.json"
    out.write_text(json.dumps(merged, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(merged["metrics"], indent=2))
    print(f"saved {out}")
    return 0 if merged["valid"] else 2


if __name__ == "__main__":
    sys.exit(main())
