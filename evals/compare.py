"""Confidence intervals for one eval run, or a significance test between two (no LLM calls, no tokens).

  python -m evals.compare evals/results/2026-12-04_test_v2-final.json
  python -m evals.compare evals/results/2026-11-29_dev_v1-retrieval.json evals/results/2026-12-03_dev_v2-prompt.json

One file: every metric with its 95% CI. Two files on the same split: paired test over the shared questions
(bootstrap CI of B - A, exact McNemar). Different splits, or a run saved before per-item rows existed: unpaired
Newcombe interval, which is weaker. A difference counts as significant only when the bootstrap CI excludes 0
AND McNemar's p < 0.05. The method is in evals/stats.py.
"""

import argparse
import json
import sys
from pathlib import Path

from evals import stats

# name, question kind, per-item metric, invert (rate of the opposite event)
METRICS = [
    ("answer_accuracy", "answerable", "correctness", False),
    ("numeric_accuracy", "answerable", "numeric_match", False),
    ("faithfulness", "answerable", "faithfulness", False),
    ("false_refusal_rate", "answerable", "abstain_correct", True),
    ("hallucination_rate", "unanswerable", "abstain_correct", True),
    ("page_recall@5", "answerable", "page_recall@5", False),
    ("doc_recall@5", "answerable", "doc_recall@5", False),
]
N_KEY = {"answerable": "n_answerable", "unanswerable": "n_unanswerable"}


def per_item(record: dict, kind: str, key: str, invert: bool) -> dict[str, float]:
    """{question id: value} for one metric; empty when the run has no per-item rows."""
    out = {}
    for row in record.get("item_rows") or []:
        if row.get("kind") == kind and key in row.get("metrics", {}):
            v = float(row["metrics"][key])
            out[row["id"]] = 1.0 - v if invert else v
    return out


def _binary(values) -> bool:
    return all(v in (0.0, 1.0) for v in values)


def interval(record: dict, name: str, kind: str, key: str, invert: bool) -> dict | None:
    vals = per_item(record, kind, key, invert)
    if vals:
        v = list(vals.values())
        mean = sum(v) / len(v)
        if _binary(v):
            lo, hi = stats.wilson(sum(v), len(v))
            method = "Wilson"
        else:
            lo, hi = stats.bootstrap_ci(v)
            method = "bootstrap (partial credit)"
        return {"metric": name, "n": len(v), "value": mean, "lo": lo, "hi": hi, "method": method}
    if key in ("numeric_match", "faithfulness"):
        return None  # without item rows the denominator (numeric / answered questions) is unknown
    mean, n = record.get("metrics", {}).get(name), record.get("metrics", {}).get(N_KEY[kind])
    if mean is None or not n:
        return None
    lo, hi = stats.wilson(mean * n, int(n))  # approximate: no per-item rows saved for this run
    return {"metric": name, "n": int(n), "value": mean, "lo": lo, "hi": hi, "method": "Wilson, approx (no item rows)"}


def intervals(record: dict) -> list[dict]:
    return [r for m in METRICS if (r := interval(record, *m))]


def compare(a: dict, b: dict) -> list[dict]:
    paired_ok = a.get("split") == b.get("split") and a.get("item_rows") and b.get("item_rows")
    out = []
    for name, kind, key, invert in METRICS:
        va, vb = per_item(a, kind, key, invert), per_item(b, kind, key, invert)
        common = sorted(set(va) & set(vb))
        if paired_ok and common:
            xa, xb = [va[i] for i in common], [vb[i] for i in common]
            diff, lo, hi = stats.paired_bootstrap_diff(xa, xb)
            # McNemar needs right/wrong: "fully correct" for partial-credit accuracy. Lower-is-better rates were
            # inverted above, so "1" here is the event itself (a refusal, a hallucination): count either way.
            only_a = sum(1 for x, y in zip(xa, xb, strict=True) if x == 1.0 and y != 1.0)
            only_b = sum(1 for x, y in zip(xa, xb, strict=True) if y == 1.0 and x != 1.0)
            p = stats.mcnemar_exact(only_a, only_b)
            out.append(
                {
                    "metric": name,
                    "mode": "paired",
                    "n": len(common),
                    "a": sum(xa) / len(xa),
                    "b": sum(xb) / len(xb),
                    "diff": diff,
                    "lo": lo,
                    "hi": hi,
                    "only_a": only_a,
                    "only_b": only_b,
                    "p": p,
                    "significant": (lo > 0 or hi < 0) and p < 0.05,
                }
            )
            continue
        ia, ib = interval(a, name, kind, key, invert), interval(b, name, kind, key, invert)
        if not ia or not ib:
            continue
        diff, lo, hi = stats.unpaired_diff_ci(ia["value"], ia["n"], ib["value"], ib["n"])
        out.append(
            {
                "metric": name,
                "mode": "unpaired",
                "n": f"{ia['n']}/{ib['n']}",
                "a": ia["value"],
                "b": ib["value"],
                "diff": diff,
                "lo": lo,
                "hi": hi,
                "p": None,
                "significant": lo > 0 or hi < 0,
            }
        )
    return out


def _pct(x: float) -> str:
    return f"{100 * x:.1f}%"


def _name(record: dict) -> str:
    return f"{record.get('split')} {record.get('label')} ({record.get('date')})"


def render_intervals(record: dict) -> str:
    lines = [
        f"**{_name(record)}**",
        "",
        "| Metric | n | Value | 95% CI | Method |",
        "|---|---|---|---|---|",
    ]
    for r in intervals(record):
        lines.append(
            f"| {r['metric']} | {r['n']} | {_pct(r['value'])} | {_pct(r['lo'])}–{_pct(r['hi'])} | {r['method']} |"
        )
    return "\n".join(lines)


def render_compare(a: dict, b: dict) -> str:
    lines = [
        f"**A = {_name(a)}, B = {_name(b)}**",
        "",
        "| Metric | Mode | n | A | B | B − A | 95% CI of B − A | Only A / only B | McNemar p | Significant? |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in compare(a, b):
        disc = f"{r['only_a']} / {r['only_b']}" if r["mode"] == "paired" else "–"
        p = f"{r['p']:.2f}" if r["p"] is not None else "–"
        lines.append(
            f"| {r['metric']} | {r['mode']} | {r['n']} | {_pct(r['a'])} | {_pct(r['b'])} | "
            f"{100 * r['diff']:+.1f} pts | {100 * r['lo']:+.1f} to {100 * r['hi']:+.1f} | {disc} | {p} | "
            f"{'**yes**' if r['significant'] else 'no'} |"
        )
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", nargs="+", type=Path, help="one result file (intervals) or two (A then B)")
    args = ap.parse_args()
    if len(args.files) > 2:
        ap.error("give one or two result files")
    records = [json.loads(f.read_text(encoding="utf-8")) for f in args.files]
    for r, f in zip(records, args.files, strict=True):
        if not r.get("valid", True):
            print(f"warning: {f.name} is marked invalid: {r.get('problems')}", file=sys.stderr)
    print(render_intervals(records[0]) if len(records) == 1 else render_compare(*records))
    return 0


if __name__ == "__main__":
    sys.exit(main())
