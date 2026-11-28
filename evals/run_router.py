"""Offline router analysis (no LLM calls): how would the router split a split's questions, and what would it save?

  python -m evals.run_router --split dev

Reports the simple/complex share overall and per FinanceBench question type, the signals that fire most, sample
decisions to eyeball, and the expected generator cost/quota saving at Groq's per-token prices. Whether accuracy
holds is a separate, LLM-backed A/B (run_experiment with ROUTER_ENABLED=true vs false).
Writes evals/results/<date>_<split>_router.json.
"""

import argparse
import json
from collections import Counter
from datetime import date

from app.core.config import get_settings
from app.rag.query_understanding import analyze
from app.rag.router import route
from evals.eval_data import load_items
from evals.run_experiment import RESULTS_DIR
from scripts.register_model_prices import GROQ_PRICES

AVG_INPUT, AVG_OUTPUT = 1_623, 116  # measured per answer (docs/results.md token budget)


def cost_per_answer(model: str) -> float:
    price_in, price_out = GROQ_PRICES[model]
    return (AVG_INPUT * price_in + AVG_OUTPUT * price_out) / 1e6


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["dev", "test"], default="dev")
    args = ap.parse_args()
    s = get_settings()
    items = [i for i in load_items(args.split) if i["metadata"]["kind"] == "answerable"]

    by_type: dict[str, Counter] = {}
    signal_counts: Counter = Counter()
    samples = {"simple": [], "complex": []}
    for it in items:
        q = it["input"]["question"]
        r = route(q, analyze(q))
        by_type.setdefault(it["metadata"]["question_type"], Counter())[r.tier] += 1
        signal_counts.update(sig.split(":")[0] for sig in r.reasons)
        if len(samples[r.tier]) < 6:
            samples[r.tier].append({"question": q[:140], "reasons": r.reasons})

    total = Counter()
    for c in by_type.values():
        total.update(c)
    simple_share = total["simple"] / len(items)
    big, small = cost_per_answer(s.generator_model), cost_per_answer(s.router_simple_model)
    routed_cost = simple_share * small + (1 - simple_share) * big
    record = {
        "split": args.split,
        "n": len(items),
        "simple_share": round(simple_share, 4),
        "by_question_type": {t: dict(c) for t, c in sorted(by_type.items())},
        "signals": dict(signal_counts.most_common()),
        "cost_per_1k_answers_usd": {"all_big_model": round(big * 1000, 4), "routed": round(routed_cost * 1000, 4)},
        "generator_cost_saving": round(1 - routed_cost / big, 4),
        "big_model_quota_freed": round(simple_share, 4),
        "samples": samples,
    }
    print(json.dumps({k: v for k, v in record.items() if k != "samples"}, indent=2))
    for tier, rows in samples.items():
        print(f"\n{tier.upper()} examples:")
        for row in rows:
            print(f"  - {row['question']}  {row['reasons'] or ''}")
    out = RESULTS_DIR / f"{date.today().isoformat()}_{args.split}_router.json"
    out.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print(f"\nsaved {out}")


if __name__ == "__main__":
    main()
