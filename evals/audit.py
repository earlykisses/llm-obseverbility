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
"""

import argparse
import ast
import csv
import io
import json
import random
import statistics
import sys
import zipfile
from collections import Counter, defaultdict
from datetime import date, datetime, time, timedelta
from pathlib import Path
from xml.etree import ElementTree

from evals import stats
from evals.run_experiment import RESULTS_DIR

AUDIT_DIR = Path(__file__).parent / "audits"
CATEGORIES = {
    "retrieval": "the passages don't contain the needed figures (gold page missing, or needed figures elsewhere)",
    "misread": "right passage, wrong number picked (row, year, line item)",
    "reasoning": "right numbers, wrong interpretation or conclusion",
    "arithmetic": "wrong calculation from the right inputs",
    "units": "unit, scale or sign error (millions vs billions, % vs points)",
    "incomplete": "answers only part of the question",
    "gold_issue": "the gold answer itself is wrong or ambiguous",
    "other": "anything else (say what in notes)",
}
LABEL_COLUMNS = ["human_score", "error_category", "notes"]
SHEET_COLUMNS = [
    "order",
    "id",
    "question_type",
    "question",
    "gold_answer",
    "gold_explanation",
    "gold_page",
    "gold_page_in_context",
    "system_answer",
    *LABEL_COLUMNS,
]


# --------------------------------------------------------------------------- prepare (reads Langfuse)


def _run_days(record: dict) -> list[str]:
    return sorted({m.split(" ")[0] for m in record.get("merged_from") or []} or {record["date"]})


def _user_message(raw) -> str:
    msgs = json.loads(raw) if isinstance(raw, str) else raw
    return next((m.get("content", "") for m in reversed(msgs or []) if m.get("role") == "user"), "")


def fetch_traces(days: list[str]) -> dict[str, dict]:
    """{question text: {trace_id, answer, sources}} for every eval answer generated on those local dates."""
    from app.core.observability import init_langfuse

    lf = init_langfuse()
    tz = datetime.now().astimezone().tzinfo
    out: dict[str, dict] = {}
    for day in days:
        start = datetime.combine(date.fromisoformat(day), time(0), tzinfo=tz)
        cursor = None
        while True:
            page = lf.api.observations.get_many(
                type="GENERATION",
                name="generate-answer",
                user_id="eval-bot",
                fields="core,basic,io",
                from_start_time=start,
                to_start_time=start + timedelta(days=1),
                limit=100,
                cursor=cursor,
            )
            for o in page.data:
                d = o.dict()
                user = _user_message(d.get("input"))
                if "\n\nQuestion: " not in user:
                    continue
                context, question = user.split("\n\nQuestion: ", 1)
                output = d.get("output")
                output = json.loads(output) if isinstance(output, str) and output.startswith("{") else output
                answer = output.get("content", "") if isinstance(output, dict) else str(output or "")
                sources = [
                    line.split("(source: ", 1)[1].rstrip(")") for line in context.splitlines() if "(source: " in line
                ]
                out[question.strip()] = {"trace_id": d["traceId"], "answer": answer.strip(), "sources": sources}
            cursor = page.meta.cursor
            if not cursor or not page.data:
                break
    return out


def fetch_judge_reasons(days: list[str]) -> dict[str, dict[str, str]]:
    """{trace_id: {"correctness": reason, "faithfulness": reason}} from the judge's Langfuse scores."""
    from app.core.observability import init_langfuse

    lf = init_langfuse()
    tz = datetime.now().astimezone().tzinfo
    out: dict[str, dict[str, str]] = defaultdict(dict)
    for day in days:
        start = datetime.combine(date.fromisoformat(day), time(0), tzinfo=tz)
        for name in ("correctness", "faithfulness"):
            cursor = None
            while True:
                page = lf.api.scores.get_many(
                    name=name,
                    fields="core,details,subject",
                    from_timestamp=start,
                    to_timestamp=start + timedelta(days=1),
                    limit=100,
                    cursor=cursor,
                )
                for s in page.data:
                    d = s.dict()
                    trace = (d.get("subject") or {}).get("traceId")
                    if trace:
                        out[trace][name] = d.get("comment") or ""
                cursor = getattr(page.meta, "cursor", None)
                if not cursor or not page.data:
                    break
    return out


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


def labelling_rows(cases: list[dict], seed: int = 7) -> list[dict]:
    """The blind sheet: answered questions the judge graded, in a seeded random order, without the verdict."""
    graded = [c for c in cases if c["status"] == "ok" and not c["refused"] and c["answer"]]
    random.Random(seed).shuffle(graded)
    return [
        {
            "order": i,
            "id": c["id"],
            "question_type": c["question_type"],
            "question": c["question"],
            "gold_answer": c["gold_answer"],
            "gold_explanation": c["gold_explanation"],
            "gold_page": ", ".join(c["gold_pages"]),
            "gold_page_in_context": "yes" if c["gold_in_context"] else "no",
            "system_answer": c["answer"],
            "human_score": "",
            "error_category": "",
            "notes": "",
        }
        for i, c in enumerate(graded, 1)
    ]


def prepare(result_file: Path) -> tuple[Path, Path]:
    from evals.eval_data import load_items

    record = json.loads(result_file.read_text(encoding="utf-8"))
    days = _run_days(record)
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


# --------------------------------------------------------------------------- score (pure, unit-tested)


def _xlsx_rows(path: Path) -> list[dict]:
    """First worksheet of an .xlsx as dicts keyed by the header row. Standard library only: an .xlsx is a zip of
    XML parts, and adding openpyxl would mean re-locking every requirements file for one Save As."""
    ns = {"m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
    with zipfile.ZipFile(path) as z:
        shared = []
        if "xl/sharedStrings.xml" in z.namelist():
            for si in ElementTree.fromstring(z.read("xl/sharedStrings.xml")).findall("m:si", ns):
                shared.append("".join(t.text or "" for t in si.iter(f"{{{ns['m']}}}t")))
        sheet_name = sorted(n for n in z.namelist() if n.startswith("xl/worksheets/sheet"))[0]
        root = ElementTree.fromstring(z.read(sheet_name))
    table = []
    for row in root.iter(f"{{{ns['m']}}}row"):
        cells = {}
        for c in row.findall("m:c", ns):
            col = "".join(ch for ch in c.get("r", "") if ch.isalpha())
            kind, v = c.get("t"), c.find("m:v", ns)
            if kind == "s" and v is not None:
                value = shared[int(v.text)]
            elif kind == "inlineStr":
                value = "".join(t.text or "" for t in c.iter(f"{{{ns['m']}}}t"))
            else:
                value = v.text if v is not None else ""
            cells[col] = value or ""
        table.append(cells)
    if not table:
        return []
    header = {col: name for col, name in table[0].items()}
    return [{name: r.get(col, "") for col, name in header.items()} for r in table[1:]]


def _sheet_rows(sheet: Path) -> list[dict]:
    if sheet.suffix.lower() == ".xlsx":
        return _xlsx_rows(sheet)
    raw = sheet.read_bytes()
    text = raw.decode("utf-8-sig") if raw[:3] == b"\xef\xbb\xbf" else _decode(raw)
    dialect = csv.Sniffer().sniff(text.splitlines()[0], delimiters=",;\t")
    return list(csv.DictReader(io.StringIO(text, newline=""), dialect=dialect))  # answers span several lines


def read_labels(sheet: Path) -> dict[str, dict]:
    """{id: {human_score, error_category, notes}} for labelled rows. Reads the CSV as written, Excel's CSV re-saves
    (';' separators, '0,5', cp1252) and Excel workbooks (.xlsx)."""
    labels = {}
    for row in _sheet_rows(sheet):
        if not (row.get("id") or "").strip():
            continue
        score = str(row.get("human_score") or "").strip().replace(",", ".")
        if not score:
            continue
        value = float(score)
        if value not in (0.0, 0.5, 1.0):
            raise ValueError(f"{row['id']}: human_score must be 1, 0.5 or 0 (got {score!r})")
        category = (row.get("error_category") or "").strip().lower()
        if value < 1.0 and category and category not in CATEGORIES:
            raise ValueError(f"{row['id']}: unknown error_category {category!r}; use one of {sorted(CATEGORIES)}")
        labels[row["id"]] = {
            "human_score": value,
            "error_category": category,
            "notes": (row.get("notes") or "").strip(),
        }
    return labels


def _decode(raw: bytes) -> str:
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError:
        return raw.decode("cp1252")  # Excel "CSV (Comma delimited)" on Windows


def _grade(x: float) -> str:
    return {1.0: "correct", 0.5: "partial", 0.0: "wrong"}[x]


def judge_agreement(cases: list[dict], labels: dict[str, dict]) -> dict:
    pairs = [(c["judge_score"], labels[c["id"]]["human_score"], c) for c in cases if c["id"] in labels]
    pairs = [(j, h, c) for j, h, c in pairs if j is not None]
    if not pairs:
        raise ValueError("no labelled rows yet")
    judge, human = [j for j, _, _ in pairs], [h for _, h, _ in pairs]
    jb, hb = [j == 1.0 for j in judge], [h == 1.0 for h in human]
    confusion = Counter((_grade(j), _grade(h)) for j, h in zip(judge, human, strict=True))
    lenient = [c["id"] for j, h, c in pairs if j > h]
    strict = [c["id"] for j, h, c in pairs if j < h]
    return {
        "n": len(pairs),
        "raw_agreement": sum(j == h for j, h in zip(judge, human, strict=True)) / len(pairs),
        "kappa_binary": stats.cohen_kappa(jb, hb),
        "kappa_binary_ci": stats.kappa_ci(jb, hb),
        "kappa_3class_linear": stats.cohen_kappa(judge, human, "linear"),
        "kappa_3class_linear_ci": stats.kappa_ci(judge, human, "linear"),
        "judge_accuracy_on_labelled": statistics.mean(judge),
        "human_accuracy_on_labelled": statistics.mean(human),
        "confusion_judge_vs_human": {f"judge {a} / human {b}": n for (a, b), n in sorted(confusion.items())},
        "judge_more_lenient": lenient,
        "judge_stricter": strict,
    }


def numeric_vs_human(cases: list[dict], labels: dict[str, dict]) -> dict | None:
    rows = [(c["numeric_match"], labels[c["id"]]["human_score"]) for c in cases if c["id"] in labels]
    rows = [(m, h) for m, h in rows if m is not None]
    if not rows:
        return None
    return {"n": len(rows), "agreement": sum((m == 1.0) == (h == 1.0) for m, h in rows) / len(rows)}


def taxonomy(cases: list[dict], labels: dict[str, dict]) -> dict:
    """Why each answerable question was not fully correct. Human labels win; the rest is classified automatically."""
    counts: Counter = Counter()
    per_case = {}
    for c in cases:
        lab = labels.get(c["id"])
        if c["status"] != "ok":
            cat = "answer failed (llm_error, e.g. truncated)"
        elif c["refused"]:
            cat = "refused: gold page in context" if c["gold_in_context"] else "refused: gold page not retrieved"
        elif lab is not None:
            if lab["human_score"] == 1.0:
                if (c["judge_score"] or 0) < 1.0:
                    per_case[c["id"]] = "judge error: answer was right"
                    counts["judge error: answer was right"] += 1
                continue
            cat = lab["error_category"] or ("retrieval" if not c["gold_in_context"] else "unlabelled category")
        elif (c["judge_score"] or 0) == 1.0:
            continue
        else:  # judged below 1, not labelled yet
            cat = "retrieval (auto: gold page not in context)" if not c["gold_in_context"] else "not labelled yet"
        per_case[c["id"]] = cat
        counts[cat] += 1
    return {"counts": dict(counts.most_common()), "per_case": per_case}


def corrected_accuracy(cases: list[dict], labels: dict[str, dict]) -> dict:
    """Answer accuracy with human grades replacing the judge's where available (refusals and failures stay 0)."""
    scores = []
    for c in cases:
        if c["id"] in labels:
            scores.append(labels[c["id"]]["human_score"])
        else:
            scores.append(c["judge_score"] or 0.0)
    return {
        "judge_only": statistics.mean(c["judge_score"] or 0.0 for c in cases),
        "human_corrected": statistics.mean(scores),
        "n": len(cases),
    }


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
