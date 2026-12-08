"""Judge noise (roadmap item 4): grade the same saved answers again with the same judge, and measure how much the
grades move by themselves.

  python -m evals.judge_noise run evals/results/2026-12-08_dev_v2-prompt-noise1.json --dry-run
  python -m evals.judge_noise run evals/results/2026-12-08_dev_v2-prompt-noise1.json [--shard 1/2]
  python -m evals.judge_noise compare evals/results/2026-12-08_dev_v2-prompt-noise1.json

Same answers, same 4 passages (from each answer's Langfuse trace), same judge model, same prompt version, same
temperature (0) as in the run; only the call is repeated. The other half of the noise floor, regenerating the answers,
is two unchanged runs compared with `python -m evals.compare`.

Cost: one judge call per graded answer, ~2.75K tokens each (budget.AVG_JUDGE_TOKENS), so ~110K for a dev run with
~40 graded answers. Verdicts are saved after every call, so a run that stops (quota, network) resumes where it left
off; --shard splits it over two quota days.
"""

import argparse
import json
import sys
from datetime import date
from pathlib import Path

from evals import budget, stats
from evals.rejudge import MAX_CONSECUTIVE_ERRORS, SAFETY_MARGIN, fetch_passages, select_shard

AUDIT_DIR = Path(__file__).parent / "audits"


def store_file_for(result_file: Path) -> Path:
    return AUDIT_DIR / f"{result_file.stem}_judge-noise.json"


# --------------------------------------------------------------------------- pure helpers (unit-tested)


def graded_cases(cases: list[dict]) -> list[dict]:
    """The answers the judge actually graded: answered (not refused, not failed) answerable questions with a trace.
    Refusals get 0 without a judge call, so they carry no judge noise. Sorted by id (stable shards)."""
    return sorted(
        (
            c
            for c in cases
            if c["status"] == "ok" and not c["refused"] and c.get("judge_score") is not None and c.get("trace_id")
        ),
        key=lambda c: c["id"],
    )


def compare(answerable: dict[str, float], recorded: list[dict], verdicts: dict[str, dict]) -> dict:
    """answerable: {id: correctness} for every answerable question of the run (refusals and failures count 0).
    recorded: the graded cases (first judgement). verdicts: {id: second judgement}."""
    missing = [c["id"] for c in recorded if "correctness" not in verdicts.get(c["id"], {})]
    if missing:
        raise ValueError(f"{len(missing)} graded answers not re-judged yet (first: {missing[:3]})")
    first = [c["judge_score"] for c in recorded]
    second = [verdicts[c["id"]]["correctness"] for c in recorded]
    faith = [(c["faithfulness"], verdicts[c["id"]].get("faithfulness")) for c in recorded]
    faith = [(a, b) for a, b in faith if a is not None and b is not None]

    ids = sorted(answerable)
    rejudged = {**answerable, **{c["id"]: verdicts[c["id"]]["correctness"] for c in recorded}}
    a, b = [answerable[i] for i in ids], [rejudged[i] for i in ids]
    diff, lo, hi = stats.paired_bootstrap_diff(a, b)
    only_first = sum(x == 1.0 and y != 1.0 for x, y in zip(a, b, strict=True))
    only_second = sum(y == 1.0 and x != 1.0 for x, y in zip(a, b, strict=True))
    two_class = [(x == 1.0, y == 1.0) for x, y in zip(first, second, strict=True)]
    return {
        "date": date.today().isoformat(),
        "n_graded": len(recorded),
        "n_answerable": len(ids),
        "same_correctness": sum(x == y for x, y in zip(first, second, strict=True)),
        "same_faithfulness": sum(x == y for x, y in faith),
        "n_faithfulness": len(faith),
        "kappa_3class_linear": stats.cohen_kappa(first, second, "linear"),
        "kappa_3class_linear_ci": stats.kappa_ci(first, second, "linear"),
        "kappa_binary": stats.cohen_kappa([x for x, _ in two_class], [y for _, y in two_class]),
        "accuracy_first": sum(a) / len(a),
        "accuracy_second": sum(b) / len(b),
        "paired_diff": {"diff": diff, "ci": [lo, hi]},
        "mcnemar": {
            "only_first_correct": only_first,
            "only_second_correct": only_second,
            "p": stats.mcnemar_exact(only_first, only_second),
        },
        "changed": [
            {
                "id": c["id"],
                "first": c["judge_score"],
                "second": verdicts[c["id"]]["correctness"],
                "first_reason": c.get("judge_reason", ""),
                "second_reason": verdicts[c["id"]].get("reason", ""),
            }
            for c in recorded
            if verdicts[c["id"]]["correctness"] != c["judge_score"]
        ],
    }


def render(report: dict) -> str:
    n, d = report["n_graded"], report["paired_diff"]
    lo, hi = report["kappa_3class_linear_ci"]
    mc = report["mcnemar"]
    return "\n".join(
        [
            f"**Judge noise:** the same {n} answers graded twice by the same judge.",
            "",
            "| | Result |",
            "|---|---|",
            f"| Same correctness grade | {report['same_correctness']} / {n} "
            f"({100 * report['same_correctness'] / n:.1f}%) |",
            f"| Same faithfulness grade | {report['same_faithfulness']} / {report['n_faithfulness']} |",
            f"| Weighted kappa, 1 / 0.5 / 0 (95% CI) | {report['kappa_3class_linear']:.2f} ({lo:.2f}–{hi:.2f}) |",
            f"| Answer accuracy, first / second grading | {100 * report['accuracy_first']:.1f}% / "
            f"{100 * report['accuracy_second']:.1f}% (of {report['n_answerable']} answerable) |",
            f"| Paired difference (95% CI) | {100 * d['diff']:+.1f} pts ({100 * d['ci'][0]:+.1f} to "
            f"{100 * d['ci'][1]:+.1f}) |",
            f"| McNemar, fully correct | only first {mc['only_first_correct']}, only second "
            f"{mc['only_second_correct']}, p = {mc['p']:.2f} |",
        ]
    )


# --------------------------------------------------------------------------- Langfuse + judge calls


def _load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def _cases(result_file: Path, record: dict) -> list[dict]:
    """The run's answers, read back from Langfuse once and then kept in the store file (no LLM calls)."""
    from evals.audit import build_cases
    from evals.audit_langfuse import fetch_judge_reasons, fetch_traces, run_days
    from evals.eval_data import load_items

    days = run_days(record)
    return build_cases(record, load_items(record["split"]), fetch_traces(days), fetch_judge_reasons(days))


def run(result_file: Path, shard: str | None, dry_run: bool, ignore_budget: bool) -> int:
    from app.core.config import get_settings
    from app.rag.llm import LLMUnavailableError
    from evals.evaluators import judge_answer

    s = get_settings()
    record = json.loads(result_file.read_text(encoding="utf-8"))
    if not record["config"]["judge"].endswith(s.judge_model):
        print(f"NOT STARTING: the run was judged by {record['config']['judge']}, the current judge is {s.judge_model}")
        return 2
    out_path = store_file_for(result_file)
    store = _load(out_path) or {
        "result_file": result_file.name,
        "judge_model": s.judge_model,
        "judge_prompt_version": s.judge_prompt_version,
        "cases": graded_cases(_cases(result_file, record)),
        "verdicts": {},
    }
    targets = select_shard(store["cases"], shard)
    todo = [c for c in targets if "correctness" not in store["verdicts"].get(c["id"], {})]
    need = len(todo) * budget.AVG_JUDGE_TOKENS
    used = budget.used_last_24h().get(s.judge_model, 0)
    cap = int(s.groq_daily_token_cap * SAFETY_MARGIN)
    print(
        f"{len(store['cases'])} graded answers, {len(targets)} in this shard, {len(todo)} still to judge; "
        f"~{need:,} tokens of {s.judge_model}; used in 24 h: {used:,}; budget {cap:,}"
    )
    AUDIT_DIR.mkdir(exist_ok=True)
    out_path.write_text(json.dumps(store, indent=2) + "\n", encoding="utf-8")
    if dry_run or not todo:
        return 0
    if used + need > cap and not ignore_budget:
        print("NOT STARTING: the judge's daily budget would be exceeded. Use a smaller --shard or wait.")
        return 3

    errors = 0
    for i, c in enumerate(todo, 1):
        try:
            passages = fetch_passages(c["trace_id"])
            if passages is None:
                raise ValueError(f"no generate-answer input in trace {c['trace_id']}")
            verdict = judge_answer(
                c["question"],
                c["gold_answer"],
                c["gold_explanation"],
                passages,
                c["answer"],
                version=store["judge_prompt_version"],
            )
            if "correctness" not in verdict:
                raise ValueError(f"unparseable verdict: {verdict.get('raw', '')[:120]}")
        except (LLMUnavailableError, ValueError, json.JSONDecodeError) as exc:
            errors += 1
            print(f"  {c['id']}: error {str(exc)[:160]}")
            if errors >= MAX_CONSECUTIVE_ERRORS:
                print(f"{MAX_CONSECUTIVE_ERRORS} errors in a row (quota or network?): stopping; re-run to resume")
                break
            continue
        errors = 0
        store["verdicts"][c["id"]] = {
            k: verdict[k] for k in ("correctness", "faithfulness", "reason", "usage") if k in verdict
        } | {"date": date.today().isoformat(), "passages": len(passages)}
        out_path.write_text(json.dumps(store, indent=2) + "\n", encoding="utf-8")  # resume point
        print(f"  [{i}/{len(todo)}] {c['id']}: {c['judge_score']} -> {verdict['correctness']}")
    done = sum("correctness" in v for v in store["verdicts"].values())
    print(f"saved {out_path} ({done} of {len(store['cases'])} verdicts)")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="judge the run's graded answers again (resumable)")
    r.add_argument("result_file", type=Path)
    r.add_argument("--shard", help="K/N: every N-th graded answer (split the tokens over quota days)")
    r.add_argument(
        "--dry-run", action="store_true", help="read the answers back, show counts and budget, judge nothing"
    )
    r.add_argument("--ignore-budget", action="store_true")
    c = sub.add_parser("compare", help="first vs second grading of the same answers")
    c.add_argument("result_file", type=Path)
    args = ap.parse_args()

    if args.cmd == "run":
        return run(args.result_file, args.shard, args.dry_run, args.ignore_budget)
    record = json.loads(args.result_file.read_text(encoding="utf-8"))
    store = _load(store_file_for(args.result_file))
    answerable = {
        row["id"]: row["metrics"].get("correctness", 0.0) for row in record["item_rows"] if row["kind"] == "answerable"
    }
    report = compare(answerable, store["cases"], store["verdicts"])
    report |= {
        "result_file": args.result_file.name,
        "judge_model": store["judge_model"],
        "judge_prompt_version": store["judge_prompt_version"],
    }
    from evals.run_experiment import RESULTS_DIR

    stem = args.result_file.stem.split("_", 1)[1]  # dev_v2-prompt-noise1
    out = RESULTS_DIR / f"{report['date']}_{stem}_judge-noise.json"
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(render(report))
    print(f"\nsaved {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
