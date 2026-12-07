"""Judge validation (Cohen's kappa) and error taxonomy from ONE human labelling pass (roadmap items 2 and 3).

  python -m evals.audit prepare evals/results/2026-12-04_test_v2-final.json
      -> evals/audits/2026-12-04_test_v2-final_labels.csv   (you fill two columns; open in Excel)
         evals/audits/2026-12-04_test_v2-final_cases.json   (answers, contexts, judge verdicts: the answer key)
  python -m evals.audit score evals/audits/2026-12-04_test_v2-final_labels.csv
      -> evals/results/<date>_<split>_judge-audit.json + a markdown summary

No LLM calls. `prepare` reads the run's answers, context sources and judge verdicts back from Langfuse (traces of
user "eval-bot" on the run's date), joined to the FinanceBench gold answers.

Labelling is BLIND: the sheet has the question, the gold answer and explanation, the gold page (and whether it was
in the 4 passages the model saw) and the system's answer, but not the judge's verdict. Grade each answer as the
judge was asked to (1 = correct, 0.5 = partly correct, 0 = wrong), and for anything below 1 pick why. Rows are in a
seeded random order, so if you stop early, the labelled rows are still an unbiased sample (aim for at least 40).

Questions that were never graded by the judge are classified automatically: refusals ("I don't know") on answerable
questions, split by whether the gold page reached the model, and answers that failed (llm_error).

This module is the CLI and the join (build_cases); the parts live in evals/audit_langfuse.py (reading the run back),
evals/label_sheet.py (the sheet) and evals/audit_stats.py (kappa, taxonomy, corrected accuracy).
"""

import argparse
import ast
import csv
import json
import sys
from datetime import date
from pathlib import Path

from evals.audit_langfuse import fetch_judge_reasons, fetch_traces, run_days
from evals.audit_stats import corrected_accuracy, judge_agreement, numeric_vs_human, taxonomy
from evals.label_sheet import CATEGORIES, SHEET_COLUMNS, labelling_rows, read_labels
from evals.run_experiment import RESULTS_DIR

AUDIT_DIR = Path(__file__).parent / "audits"


# --------------------------------------------------------------------------- prepare (reads Langfuse)


def build_cases(record: dict, items: list[dict], traces: dict[str, dict], reasons: dict[str, dict]) -> list[dict]:
    """One case per answerable question, joining the run's scores, the trace and the gold answer (pure)."""
    by_id = {it["metadata"]["id"]: it for it in items}
    cases = []
    for row in record["item_rows"]:
        if row["kind"] != "answerable" or row["id"] not in by_id:
            continue
        it = by_id[row["id"]]
        eo, question = it["expected_output"], it["input"]["question"]
        evidence = eo.get("evidence") or []
        evidence = ast.literal_eval(evidence) if isinstance(evidence, str) else evidence
        gold_pages = [f"{e['doc_name']} p.{int(e['page']) + 1}" for e in evidence]
        trace = traces.get(question.strip(), {})
        m = row["metrics"]
        refused = row["status"] == "ok" and m.get("abstain_correct") == 0.0
        cases.append(
            {
                "id": row["id"],
                "question_type": it["metadata"].get("question_type", ""),
                "question": question,
                "gold_answer": eo.get("answer", ""),
                "gold_explanation": eo.get("justification", ""),
                "gold_pages": gold_pages,
                "status": row["status"],
                "refused": refused,
                "answer": trace.get("answer", ""),
                "sources": trace.get("sources", []),
                "gold_in_context": bool(set(gold_pages) & set(trace.get("sources", []))),
                "trace_id": trace.get("trace_id"),
                "judge_score": m.get("correctness"),
                "judge_reason": reasons.get(trace.get("trace_id"), {}).get("correctness", ""),
                "faithfulness": m.get("faithfulness"),
                "numeric_match": m.get("numeric_match"),
                "route": row.get("route"),
            }
        )
    return cases


def prepare(result_file: Path) -> tuple[Path, Path]:
    from evals.eval_data import load_items

    record = json.loads(result_file.read_text(encoding="utf-8"))
    days = run_days(record)
    traces, reasons = fetch_traces(days), fetch_judge_reasons(days)
    cases = build_cases(record, load_items(record["split"]), traces, reasons)
    missing = [c["id"] for c in cases if c["status"] == "ok" and not c["trace_id"]]
    if missing:
        print(f"warning: no Langfuse trace found for {len(missing)} answered questions: {missing[:5]}")
    AUDIT_DIR.mkdir(exist_ok=True)
    stem = result_file.stem
    cases_file = AUDIT_DIR / f"{stem}_cases.json"
    cases_file.write_text(
        json.dumps({"result_file": result_file.name, "days": days, "cases": cases}, indent=2) + "\n", encoding="utf-8"
    )
    sheet = AUDIT_DIR / f"{stem}_labels.csv"
    rows = labelling_rows(cases)
    with sheet.open("w", encoding="utf-8-sig", newline="") as f:  # BOM: Excel then reads it as UTF-8
        writer = csv.DictWriter(f, fieldnames=SHEET_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    return sheet, cases_file


# --------------------------------------------------------------------------- score


def score(sheet: Path) -> dict:
    cases_file = sheet.with_name(sheet.stem.removesuffix("_labels") + "_cases.json")  # .csv or .xlsx
    meta = json.loads(cases_file.read_text(encoding="utf-8"))
    cases, labels = meta["cases"], read_labels(sheet)
    return {
        "date": date.today().isoformat(),
        "result_file": meta["result_file"],
        "labelled": len(labels),
        "gradable": sum(1 for c in cases if c["status"] == "ok" and not c["refused"]),
        "agreement": judge_agreement(cases, labels),
        "numeric_matcher_vs_human": numeric_vs_human(cases, labels),
        "accuracy": corrected_accuracy(cases, labels),
        "taxonomy": taxonomy(cases, labels),
        "labels": labels,
    }


def render(report: dict) -> str:
    a = report["agreement"]
    lo, hi = a["kappa_binary_ci"]
    lo3, hi3 = a["kappa_3class_linear_ci"]
    lines = [
        f"**Judge audit of {report['result_file']}**: {report['labelled']} of {report['gradable']} graded answers "
        "labelled blind by a human.",
        "",
        "| Agreement | Value |",
        "|---|---|",
        f"| Same grade | {100 * a['raw_agreement']:.1f}% |",
        f"| Cohen's kappa, correct vs not | {a['kappa_binary']:.2f} (95% CI {lo:.2f}–{hi:.2f}) |",
        f"| Weighted kappa, 1 / 0.5 / 0 | {a['kappa_3class_linear']:.2f} (95% CI {lo3:.2f}–{hi3:.2f}) |",
        f"| Mean score on these answers: judge vs human | {100 * a['judge_accuracy_on_labelled']:.1f}% vs "
        f"{100 * a['human_accuracy_on_labelled']:.1f}% |",
        f"| Judge more lenient / stricter than the human | {len(a['judge_more_lenient'])} / "
        f"{len(a['judge_stricter'])} |",
    ]
    if nv := report["numeric_matcher_vs_human"]:
        lines.append(
            f"| Numeric matcher agrees with the human (numeric questions) | {100 * nv['agreement']:.1f}% of {nv['n']} |"
        )
    acc = report["accuracy"]
    lines += [
        "",
        f"Test answer accuracy: judge {100 * acc['judge_only']:.1f}% -> "
        f"human-corrected {100 * acc['human_corrected']:.1f}% (n = {acc['n']}).",
        "",
        "| Confusion (judge / human) | n |",
        "|---|---|",
        *[f"| {k} | {v} |" for k, v in a["confusion_judge_vs_human"].items()],
        "",
        "| Why answers were not fully correct | n |",
        "|---|---|",
        *[f"| {k} | {v} |" for k, v in report["taxonomy"]["counts"].items()],
    ]
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prepare", help="build the blind labelling sheet from a result file")
    p.add_argument("result", type=Path)
    s = sub.add_parser("score", help="kappa + taxonomy from a filled sheet")
    s.add_argument("sheet", type=Path)
    args = ap.parse_args()
    if args.cmd == "prepare":
        sheet, cases = prepare(args.result)
        n = sum(1 for _ in csv.DictReader(sheet.read_text(encoding="utf-8-sig").splitlines()))
        print(f"labelling sheet: {sheet} ({n} answers to grade)\nanswer key (don't open while labelling): {cases}")
        print("categories for error_category:\n" + "\n".join(f"  {k}: {v}" for k, v in CATEGORIES.items()))
        return 0
    report = score(args.sheet)
    split_label = report["result_file"].removesuffix(".json").split("_", 1)[1]
    out = RESULTS_DIR / f"{report['date']}_{split_label}_judge-audit.json"
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(render(report))
    print(f"\nsaved {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
