"""Re-grade the human-labelled answers with another judge prompt, and compare agreement (the judge rubric fix).

  python -m evals.rejudge run evals/audits/2026-12-04_test_v2-final_labels.xlsx --prompt v2 --dry-run
  python -m evals.rejudge run evals/audits/2026-12-04_test_v2-final_labels.xlsx --prompt v2 --shard 1/2
  python -m evals.rejudge run evals/audits/2026-12-04_test_v2-final_labels.xlsx --prompt v2 --shard 2/2  # next day
  python -m evals.rejudge compare evals/audits/2026-12-04_test_v2-final_labels.xlsx --prompt v2

Same answers, same passages, same judge model; only the rubric changes. The passages come back from each answer's
Langfuse trace (the `generate-answer` input), so the judge sees exactly what it saw on 2026-12-04.

Cost: one judge call per labelled answer, ~2.4K tokens with its 4 passages (measured), so ~180K for the 76: the
judge model's whole daily budget. Run it in two shards on two quota days. Verdicts are saved after every call, so a
run that stops (quota, network) resumes where it left off.

Read the result as in-sample: v2's rules were written from the disagreements in these same 76 labels, so its
agreement here is optimistic. A fresh labelled sample (e.g. the dev run) is the out-of-sample check.
"""

import argparse
import json
import re
import sys
from datetime import date
from pathlib import Path

from evals import budget, stats
from evals.audit_langfuse import user_message
from evals.audit_stats import judge_agreement
from evals.label_sheet import read_labels

SAFETY_MARGIN = budget.SAFETY_MARGIN
_PASSAGE_RE = re.compile(r"^\[(\d+)\] \(source: [^\n]*\)\n", re.M)
MAX_CONSECUTIVE_ERRORS = 3


# --------------------------------------------------------------------------- pure helpers (unit-tested)


def cases_file_for(sheet: Path) -> Path:
    return sheet.with_name(sheet.stem.removesuffix("_labels") + "_cases.json")


def verdicts_file_for(sheet: Path, prompt: str) -> Path:
    return sheet.with_name(sheet.stem.removesuffix("_labels") + f"_rejudge_{prompt}.json")


def split_passages(user_message: str) -> list[str]:
    """The passage texts from a generate-answer user message: "[1] (source: ...)\\n<text>\\n\\n[2] ...\\n\\nQuestion:".
    Splitting on the "[n] (source:" headers keeps passages that contain blank lines in one piece."""
    context = user_message.split("\n\nQuestion: ", 1)[0]
    headers = list(_PASSAGE_RE.finditer(context))
    return [
        context[h.end() : headers[i + 1].start() if i + 1 < len(headers) else len(context)].strip()
        for i, h in enumerate(headers)
    ]


def labelled_cases(cases: list[dict], labels: dict[str, dict]) -> list[dict]:
    """The answers both the old judge and the human graded, sorted by id (stable shards)."""
    return sorted((c for c in cases if c["id"] in labels and c.get("judge_score") is not None), key=lambda c: c["id"])


def select_shard(items: list[dict], shard: str | None) -> list[dict]:
    if not shard:
        return items
    k, n = (int(x) for x in shard.split("/"))
    if not 1 <= k <= n:
        raise ValueError(f"bad --shard {shard!r}")
    return items[k - 1 :: n]


def compare(cases: list[dict], labels: dict[str, dict], verdicts: dict[str, dict], prompt: str) -> dict:
    """Agreement with the human labels: the recorded v1 verdicts vs the new prompt's, on the same answers."""
    targets = labelled_cases(cases, labels)
    missing = [c["id"] for c in targets if "correctness" not in verdicts.get(c["id"], {})]
    if missing:
        raise ValueError(f"{len(missing)} labelled answers not re-judged yet (first: {missing[:3]})")
    new_cases = [{**c, "judge_score": verdicts[c["id"]]["correctness"]} for c in targets]
    old, new = judge_agreement(targets, labels), judge_agreement(new_cases, labels)
    human = {c["id"]: labels[c["id"]]["human_score"] for c in targets}
    old_ok = {c["id"]: c["judge_score"] == human[c["id"]] for c in targets}
    new_ok = {c["id"]: verdicts[c["id"]]["correctness"] == human[c["id"]] for c in targets}
    only_old = sum(old_ok[i] and not new_ok[i] for i in human)
    only_new = sum(new_ok[i] and not old_ok[i] for i in human)
    changed = [
        {
            "id": c["id"],
            "human": human[c["id"]],
            "v1": c["judge_score"],
            prompt: verdicts[c["id"]]["correctness"],
            "reason": verdicts[c["id"]].get("reason", ""),
        }
        for c in targets
        if verdicts[c["id"]]["correctness"] != c["judge_score"]
    ]
    return {
        "date": date.today().isoformat(),
        "prompt": prompt,
        "n": len(targets),
        "v1": old,
        prompt: new,
        "same_grade_as_human": {"v1": sum(old_ok.values()), prompt: sum(new_ok.values())},
        "mcnemar": {
            "only_v1_agrees": only_old,
            f"only_{prompt}_agrees": only_new,
            "p": stats.mcnemar_exact(only_old, only_new),
        },
        "changed_verdicts": changed,
        "in_sample": True,
    }


def render(report: dict) -> str:
    p, a, b = report["prompt"], report["v1"], report[report["prompt"]]
    mc = report["mcnemar"]

    def row(name: str, key: str, ci: str | None = None, pct: bool = False) -> str:
        def fmt(x: dict) -> str:
            v = x[key]
            text = f"{100 * v:.1f}%" if pct else f"{v:.2f}"
            if ci:
                lo, hi = x[ci]
                text += f" ({lo:.2f}–{hi:.2f})"
            return text

        return f"| {name} | {fmt(a)} | {fmt(b)} |"

    lines = [
        f"**Judge rubric v1 vs {p}** on the {report['n']} human-labelled test answers (in-sample: {p} was written "
        "from these disagreements).",
        "",
        f"| Agreement with the human | v1 | {p} |",
        "|---|---|---|",
        row("Same grade", "raw_agreement", pct=True),
        row("Cohen's kappa, correct vs not (95% CI)", "kappa_binary", "kappa_binary_ci"),
        row("Weighted kappa, 1 / 0.5 / 0 (95% CI)", "kappa_3class_linear", "kappa_3class_linear_ci"),
        row("Mean judge score", "judge_accuracy_on_labelled", pct=True),
        f"| Judge more lenient / stricter than the human | {len(a['judge_more_lenient'])} / "
        f"{len(a['judge_stricter'])} | {len(b['judge_more_lenient'])} / {len(b['judge_stricter'])} |",
        "",
        f"Human mean on these answers: {100 * a['human_accuracy_on_labelled']:.1f}%. Paired McNemar on 'same grade "
        f"as the human': only v1 agrees {mc['only_v1_agrees']}, only {p} agrees {mc[f'only_{p}_agrees']}, "
        f"p = {mc['p']:.2f}. Verdicts that changed: {len(report['changed_verdicts'])}.",
    ]
    return "\n".join(lines)


# --------------------------------------------------------------------------- Langfuse + judge calls


def fetch_passages(trace_id: str) -> list[str] | None:
    from app.core.observability import init_langfuse

    page = init_langfuse().api.observations.get_many(
        trace_id=trace_id, type="GENERATION", name="generate-answer", fields="core,basic,io", limit=10
    )
    for o in page.data:
        user = user_message(o.dict().get("input"))
        if "\n\nQuestion: " in user:
            return split_passages(user)
    return None


def _load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def run(sheet: Path, prompt: str, shard: str | None, dry_run: bool, ignore_budget: bool) -> int:
    from app.core.config import get_settings
    from app.rag.llm import LLMUnavailableError
    from evals.evaluators import judge_answer

    s = get_settings()
    cases = _load(cases_file_for(sheet))["cases"]
    labels = read_labels(sheet)
    out_path = verdicts_file_for(sheet, prompt)
    store = _load(out_path) or {"prompt": prompt, "judge_model": s.judge_model, "verdicts": {}}
    targets = select_shard(labelled_cases(cases, labels), shard)
    todo = [c for c in targets if "correctness" not in store["verdicts"].get(c["id"], {})]
    need = len(todo) * budget.AVG_JUDGE_TOKENS
    used = budget.used_last_24h().get(s.judge_model, 0)
    cap = int(s.groq_daily_token_cap * SAFETY_MARGIN)
    print(
        f"{len(targets)} labelled answers in this shard, {len(todo)} still to judge with {prompt}; "
        f"~{need:,} tokens of {s.judge_model}; used in 24 h: {used:,}; budget {cap:,}"
    )
    if dry_run or not todo:
        return 0
    if used + need > cap and not ignore_budget:
        print("NOT STARTING: the judge's daily budget would be exceeded. Use a smaller --shard or wait.")
        return 3

    errors = 0
    for i, c in enumerate(todo, 1):
        try:
            passages = fetch_passages(c["trace_id"]) if c.get("trace_id") else None
            if passages is None:
                raise ValueError(f"no generate-answer input in trace {c.get('trace_id')}")
            verdict = judge_answer(
                c["question"], c["gold_answer"], c["gold_explanation"], passages, c["answer"], version=prompt
            )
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
        print(f"  [{i}/{len(todo)}] {c['id']}: v1 {c['judge_score']} -> {prompt} {verdict.get('correctness')}")
    done = sum("correctness" in v for v in store["verdicts"].values())
    print(f"saved {out_path} ({done} verdicts)")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="judge the labelled answers with --prompt (resumable)")
    r.add_argument("sheet", type=Path)
    r.add_argument("--prompt", default="v2")
    r.add_argument("--shard", help="K/N: every N-th labelled answer (split the ~180K tokens over quota days)")
    r.add_argument("--dry-run", action="store_true", help="show counts and the token budget, call nothing")
    r.add_argument("--ignore-budget", action="store_true")
    c = sub.add_parser("compare", help="agreement with the human labels: v1 vs --prompt")
    c.add_argument("sheet", type=Path)
    c.add_argument("--prompt", default="v2")
    args = ap.parse_args()

    if args.cmd == "run":
        return run(args.sheet, args.prompt, args.shard, args.dry_run, args.ignore_budget)
    cases = _load(cases_file_for(args.sheet))["cases"]
    verdicts = _load(verdicts_file_for(args.sheet, args.prompt)).get("verdicts", {})
    report = compare(cases, read_labels(args.sheet), verdicts, args.prompt)
    from evals.run_experiment import RESULTS_DIR

    stem = args.sheet.stem.removesuffix("_labels").split("_", 1)[1]  # test_v2-final
    out = RESULTS_DIR / f"{report['date']}_{stem}_judge-rubric-{args.prompt}.json"
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(render(report))
    print(f"\nsaved {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
