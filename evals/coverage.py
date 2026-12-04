"""Cost per correct answer, and accuracy vs coverage as the relevance gate is raised (no LLM calls, no tokens).

  python -m evals.coverage evals/results/2026-12-04_test_v2-final.json
  python -m evals.coverage evals/results/2026-11-29_dev_v1-retrieval.json --backfill   # runs before 2026-12-04

Coverage = answerable questions answered / answerable questions. Selective accuracy = accuracy on the answered
ones. Raising the gate (MIN_RELEVANCE, today 0.57) turns low-relevance answers into "I don't know": coverage and LLM
cost fall, and selective accuracy should rise if the gate score tracks answer quality. Every threshold is simulated
exactly from the per-question results: an answer whose gate score is below the threshold becomes a refusal.
Lower thresholds can't be simulated (those questions were never answered), but no question in these runs was gated.

The gate score is retrieval relevance (unfiltered dense top-1 cosine), not a confidence that the answer is right.

Runs since 2026-12-04 record gate score, tokens and cost per question. For older runs, --backfill recomputes gate
scores locally (embedding model + Qdrant at 127.0.0.1:6333; deterministic, no tokens) and reads token usage from
Langfuse (user "eval-bot", generation "generate-answer", on the run's date), then saves both into the result file.
"""

import argparse
import json
import statistics
import sys
from collections import defaultdict
from dataclasses import replace
from datetime import date, datetime, time, timedelta
from pathlib import Path

from app.core.pricing import cost_usd

THRESHOLDS = [round(0.57 + 0.01 * i, 2) for i in range(0, 19)]  # 0.57 .. 0.75


# --------------------------------------------------------------------------- backfill (older runs)


def recompute_gate_scores(record: dict) -> int:
    """Fill item_rows[*].gate_score from the current index. Returns how many were filled."""
    from app.rag.retrieval import RetrievalConfig, retrieve
    from evals.eval_data import load_items

    questions = {it["metadata"]["id"]: it["input"]["question"] for it in load_items(record["split"])}
    cfg = replace(RetrievalConfig.from_settings(), skip_below_gate=2.0)  # stop right after the gate probe
    filled = 0
    for row in record["item_rows"]:
        if row.get("gate_score") is None and row["id"] in questions:
            row["gate_score"] = round(retrieve(questions[row["id"]], cfg).gate_score, 4)
            filled += 1
    return filled


def langfuse_usage(days: list[str]) -> dict:
    """Token usage of every eval answer generated on the given local dates (one eval run per day here)."""
    from app.core.observability import init_langfuse

    lf = init_langfuse()
    tz = datetime.now().astimezone().tzinfo  # result files are dated in local time
    by_model: dict[str, dict] = defaultdict(lambda: {"answers": 0, "tokens": 0, "cost_usd": 0.0})
    for day in days:
        start = datetime.combine(date.fromisoformat(day), time(0), tzinfo=tz)
        cursor = None
        while True:
            page = lf.api.observations.get_many(
                type="GENERATION",
                name="generate-answer",
                user_id="eval-bot",
                fields="core,basic,usage,model",
                from_start_time=start,
                to_start_time=start + timedelta(days=1),
                limit=100,
                cursor=cursor,
            )
            for o in page.data:
                u = o.dict().get("usageDetails") or {}
                uncached, cached = u.get("input", 0), u.get("input_cached_tokens", 0)
                output = u.get("output", 0) + u.get("output_reasoning_tokens", 0)  # reasoning is billed as output
                m = by_model[o.model]
                m["answers"] += 1
                m["tokens"] += uncached + cached + output
                m["cost_usd"] += cost_usd(o.model, uncached, cached, output)  # same prices as the Grafana metric
            cursor = page.meta.cursor
            if not cursor or not page.data:
                break
    return {
        "source": f"langfuse generations of user eval-bot on {', '.join(days)} (backfilled {date.today()})",
        "answers_recorded": sum(m["answers"] for m in by_model.values()),
        "tokens": sum(m["tokens"] for m in by_model.values()),
        "cost_usd": round(sum(m["cost_usd"] for m in by_model.values()), 6),
        "by_model": {k: {**v, "cost_usd": round(v["cost_usd"], 6)} for k, v in sorted(by_model.items())},
    }


# --------------------------------------------------------------------------- analysis (pure)


def llm_answered(row: dict) -> bool:
    """The LLM was called for this question (gated questions never reach it)."""
    return row.get("status") in ("ok", "llm_error")


def cost_per_answer(record: dict) -> tuple[float, float, str] | None:
    """(USD, tokens) per LLM answer, and where the numbers come from."""
    usages = [r["usage"] for r in record["item_rows"] if r.get("usage")]
    if usages:
        cost = sum(u["cost_usd"] for u in usages) / len(usages)
        tokens = sum(u["input"] + u["cached"] + u["output"] for u in usages) / len(usages)
        return cost, tokens, "per-item usage"
    b = record.get("usage_backfill")
    if b and b["answers_recorded"]:
        return b["cost_usd"] / b["answers_recorded"], b["tokens"] / b["answers_recorded"], "Langfuse backfill"
    return None


def sweep(record: dict, thresholds: list[float] = THRESHOLDS) -> list[dict]:
    rows = record["item_rows"]
    if any(r.get("gate_score") is None for r in rows if llm_answered(r)):
        raise ValueError("gate scores missing: run with --backfill (older runs) first")
    per_answer = cost_per_answer(record)
    answerable = [r for r in rows if r["kind"] == "answerable"]
    unanswerable = [r for r in rows if r["kind"] == "unanswerable" and "abstain_correct" in r["metrics"]]
    out = []
    for t in thresholds:

        def answers(r, t=t) -> bool:
            # answered = the system gave an answer (not "I don't know") and the gate at t would still let it through
            did_answer = (
                r["metrics"].get("abstain_correct") == (1.0 if r["kind"] == "answerable" else 0.0)
                or r["status"] == "llm_error"  # scored as a wrong answer (merge_results --count-errors-as-wrong)
            )
            return did_answer and (r.get("gate_score") or 0.0) >= t

        answered = [r for r in answerable if answers(r)]
        correct = sum(r["metrics"].get("correctness", 0.0) for r in answered)
        llm_calls = [r for r in rows if llm_answered(r) and r["gate_score"] >= t]
        if per_answer and all(r.get("usage") for r in llm_calls if r["status"] == "ok"):
            cost = sum(r["usage"]["cost_usd"] for r in llm_calls if r.get("usage"))
        else:
            cost = per_answer[0] * len(llm_calls) if per_answer else None
        out.append(
            {
                "threshold": t,
                "coverage": len(answered) / len(answerable),
                "selective_accuracy": correct / len(answered) if answered else None,
                "accuracy": correct / len(answerable),
                "hallucination_rate": sum(answers(r) for r in unanswerable) / len(unanswerable)
                if unanswerable
                else None,
                "llm_calls": len(llm_calls),
                "cost_usd": cost,
                "cost_per_correct_usd": cost / correct if cost is not None and correct else None,
            }
        )
    return out


def gate_profile(record: dict) -> dict:
    """Gate score by outcome: can the gate tell good answers from bad ones at all?"""
    groups: dict[str, list[float]] = defaultdict(list)
    for r in record["item_rows"]:
        if r.get("gate_score") is None:
            continue
        if r["kind"] == "unanswerable":
            groups["unanswerable"].append(r["gate_score"])
        elif r["metrics"].get("correctness") == 1.0:
            groups["answerable, correct"].append(r["gate_score"])
        else:
            groups["answerable, wrong or partial"].append(r["gate_score"])
    return {
        k: {"n": len(v), "min": min(v), "median": statistics.median(v), "max": max(v)}
        for k, v in sorted(groups.items())
    }


# --------------------------------------------------------------------------- report


def render(record: dict) -> str:
    lines = [f"**{record['split']} {record['label']} ({record['date']})**", ""]
    per = cost_per_answer(record)
    correct = sum(r["metrics"].get("correctness", 0.0) for r in record["item_rows"] if r["kind"] == "answerable")
    calls = sum(llm_answered(r) for r in record["item_rows"])
    if per:
        cost, tokens, source = per
        lines += [
            f"Cost ({source}, Groq list prices): ${cost:.6f} and {tokens:,.0f} tokens per LLM answer; "
            f"{calls} LLM answers, {correct:g} correct (partial credit counts 0.5) -> "
            f"**${cost * calls / correct:.6f} and {tokens * calls / correct:,.0f} tokens per correct answer**.",
            "",
        ]
        if b := record.get("usage_backfill"):
            lines += [f"Usage source: {b['source']}; {b['answers_recorded']} of {calls} answers found.", ""]
    lines += ["| Gate score by outcome | n | min | median | max |", "|---|---|---|---|---|"]
    for k, v in gate_profile(record).items():
        lines.append(f"| {k} | {v['n']} | {v['min']:.3f} | {v['median']:.3f} | {v['max']:.3f} |")
    lines += [
        "",
        "| Gate | Coverage | Selective accuracy | Accuracy | Hallucination | LLM calls | Cost per correct |",
        "|---|---|---|---|---|---|---|",
    ]
    for s in sweep(record):
        sel = f"{100 * s['selective_accuracy']:.1f}%" if s["selective_accuracy"] is not None else "–"
        hal = f"{100 * s['hallucination_rate']:.1f}%" if s["hallucination_rate"] is not None else "–"
        cpc = f"${s['cost_per_correct_usd']:.6f}" if s["cost_per_correct_usd"] is not None else "–"
        mark = " (current)" if s["threshold"] == record.get("config", {}).get("min_relevance") else ""
        lines.append(
            f"| {s['threshold']:.2f}{mark} | {100 * s['coverage']:.1f}% | {sel} | {100 * s['accuracy']:.1f}% | "
            f"{hal} | {s['llm_calls']} | {cpc} |"
        )
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("file", type=Path)
    ap.add_argument("--backfill", action="store_true", help="older runs: recompute gate scores + Langfuse usage")
    args = ap.parse_args()
    record = json.loads(args.file.read_text(encoding="utf-8"))
    if not record.get("item_rows"):
        print("this run has no per-item rows (saved before 2026-11-29): nothing to sweep")
        return 2
    if args.backfill:
        filled = recompute_gate_scores(record)
        if filled:
            record["gate_scores_recomputed"] = f"{filled} items on {date.today()} (same index and embedding model)"
        if not any(r.get("usage") for r in record["item_rows"]):
            days = sorted({m.split(" ")[0] for m in record.get("merged_from") or []} or {record["date"]})
            record["usage_backfill"] = langfuse_usage(days)
        args.file.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
        source = record.get("usage_backfill", {}).get("source")
        print(f"backfilled {args.file.name}: {filled} gate scores; usage: {source}")
    print(render(record))
    return 0


if __name__ == "__main__":
    sys.exit(main())
