"""Thumbs-down feedback becomes regression tests (roadmap item 9). No LLM calls.

  python -m evals.feedback queue [--days 30]       # thumbs-down answers -> review sheet in evals/feedback/
  python -m evals.feedback add <sheet.csv|.xlsx>   # reviewed rows -> evals/datasets/regression.jsonl (tracked)
  python -m evals.feedback upload                  # -> Langfuse dataset financebench-regression
  python -m evals.run_experiment --split regression --label <version>   # run it next to every dev eval

Flow:
  user clicks 👎 → Langfuse score user_feedback = 0 on the answer's trace (POST /v1/feedback)
  → queue: question, answer, status and sources from the trace, PII masked, one row per question
  → the owner reviews each row: decision add|skip, kind, and the correct answer (a human decides the gold answer;
    the model is never retrained, only the tests grow)
  → add: appended to evals/datasets/regression.jsonl → upload → its own Langfuse dataset and eval split.

Rules (docs/EVAL_OBSERVABILITY_ROADMAP.md, item 9):
- PII is masked (app.core.safety.mask_text) when the sheet is written and again when a row is added, so a value
  pasted in during review is caught too.
- The held-out test split stays untouched: a question that matches a test question is never queued or added. The
  regression set is used next to tuning runs, so a test answer inside it would leak.
- The regression set is its own split, reported separately: adding cases to dev would change every dev number and
  break comparisons with earlier runs.
"""

import argparse
import csv
import json
from collections import Counter
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

from app.core.safety import mask_text
from app.rag.cache import normalize
from evals.audit import _sheet_rows
from evals.eval_data import REGRESSION_PATH, load_items, load_regression

FEEDBACK_DIR = Path(__file__).parent / "feedback"  # review sheets: git-ignored (real users' questions)
DECISIONS = ("add", "skip")
KINDS = ("answerable", "unanswerable")
SHEET_COLUMNS = [
    "case_id",
    "trace_id",
    "date",
    "environment",
    "status",
    "question",
    "answer",
    "sources",
    "user_comment",
    "flags",
    # filled in by the reviewer:
    "decision",
    "kind",
    "gold_answer",
    "gold_doc",
    "gold_page",
    "notes",
]


# --------------------------------------------------------------------------- queue (reads Langfuse)


def _is_thumbs_down(value) -> bool:
    """BOOLEAN scores come back as True/False, numeric ones as 1.0/0.0."""
    return value is not None and not isinstance(value, str) and float(value) == 0.0


def fetch_thumbs_down(days: int) -> list[dict]:
    """[{trace_id, date, environment, comment}] for every 👎 in the last `days` days, newest first."""
    from app.core.observability import init_langfuse

    lf = init_langfuse()
    since = datetime.now(UTC) - timedelta(days=days)
    out, cursor = [], None
    while True:
        page = lf.api.scores.get_many(
            name="user_feedback", fields="core,details,subject", from_timestamp=since, limit=100, cursor=cursor
        )
        for s in page.data:
            d = s.dict()
            subject = d.get("subject") or {}
            if _is_thumbs_down(d.get("value")) and subject.get("kind") == "trace" and subject.get("id"):
                out.append(
                    {
                        "trace_id": subject["id"],
                        "date": str(d.get("timestamp") or "")[:10],
                        "environment": d.get("environment") or "",
                        "comment": d.get("comment") or "",
                    }
                )
        cursor = getattr(page.meta, "cursor", None)
        if not cursor or not page.data:
            break
    return sorted(out, key=lambda r: r["date"], reverse=True)


def _json(value):
    return json.loads(value) if isinstance(value, str) and value[:1] in "{[" else value


def parse_chat_span(span_input, span_output) -> dict:
    """What the user asked and got, from the trace's `rag-chat` span: @observe stores answer()'s arguments and
    its RagResult. That span exists for every outcome (cached, refused, blocked), unlike the LLM generation."""
    args = _json(span_input) or {}
    result = _json(span_output) or {}
    positional = args.get("args") or []
    question = positional[0] if positional else (args.get("kwargs") or {}).get("question", "")
    history = positional[1] if len(positional) > 1 else (args.get("kwargs") or {}).get("history") or []
    sources = [
        {"doc": h.get("doc_name", ""), "page": int(h.get("page", 0)) + 1}  # 1-based, as the API and UI show it
        for h in result.get("sources") or []
    ]
    return {
        "question": str(question or ""),
        "history_turns": len(history or []) // 2,
        "answer": str(result.get("answer") or ""),
        "status": str(result.get("status") or ""),
        "cache_hit": bool(result.get("cache_hit")),
        "sources": sources,
    }


def fetch_chat(trace_id: str) -> dict | None:
    from app.core.observability import init_langfuse

    lf = init_langfuse()
    for o in lf.api.observations.get_many(trace_id=trace_id, limit=50, fields="core,basic,io").data:
        d = o.dict()
        if d.get("name") == "rag-chat":
            return parse_chat_span(d.get("input"), d.get("output"))
    return None


def known_questions() -> dict[str, dict[str, str]]:
    """{normalized question: {split, id}} for dev, test and the regression set already collected."""
    known: dict[str, dict[str, str]] = {}
    for split in ("dev", "test", "regression"):
        for it in load_items(split):
            known.setdefault(normalize(it["input"]["question"]), {"split": split, "id": it["metadata"]["id"]})
    return known


def build_queue(feedback: list[dict], chats: dict[str, dict | None], known: dict[str, dict]) -> tuple[list, Counter]:
    """Review rows (pure). Held-out test questions are dropped; one row per question; PII masked."""
    rows, skipped, seen = [], Counter(), set()
    for fb in feedback:
        chat = chats.get(fb["trace_id"])
        if not chat or not chat["question"]:
            skipped["trace not found"] += 1
            continue
        key = normalize(chat["question"])
        match = known.get(key, {})
        if match.get("split") == "test":
            skipped["held-out test question (never queued)"] += 1
            continue
        if key in seen:
            skipped["same question already in this queue"] += 1
            continue
        seen.add(key)
        flags = []
        if match.get("split") == "regression":
            flags.append(f"already a regression case ({match['id']})")
        elif match.get("split") == "dev":
            flags.append(f"same as dev question {match['id']}: already tested")
        if chat["history_turns"]:
            flags.append(f"follow-up after {chat['history_turns']} turn(s): rewrite as a standalone question")
        if chat["cache_hit"]:
            flags.append("served from cache")
        rows.append(
            {
                "case_id": f"fb-{fb['trace_id'][:12]}",
                "trace_id": fb["trace_id"],
                "date": fb["date"],
                "environment": fb["environment"],
                "status": chat["status"],
                "question": mask_text(chat["question"]),
                "answer": mask_text(chat["answer"]),
                "sources": "; ".join(f"{s['doc']} p.{s['page']}" for s in chat["sources"]),
                "user_comment": mask_text(fb["comment"]),
                "flags": "; ".join(flags),
                **{c: "" for c in ("decision", "kind", "gold_answer", "gold_doc", "gold_page", "notes")},
            }
        )
    return rows, skipped


def queue(days: int) -> tuple[Path | None, list[dict], Counter]:
    feedback = fetch_thumbs_down(days)
    chats = {fb["trace_id"]: fetch_chat(fb["trace_id"]) for fb in feedback}
    rows, skipped = build_queue(feedback, chats, known_questions())
    if not rows:
        return None, rows, skipped
    FEEDBACK_DIR.mkdir(exist_ok=True)
    sheet = FEEDBACK_DIR / f"{date.today().isoformat()}_review.csv"
    with sheet.open("w", encoding="utf-8-sig", newline="") as f:  # BOM: Excel then reads it as UTF-8
        writer = csv.DictWriter(f, fieldnames=SHEET_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    return sheet, rows, skipped


# --------------------------------------------------------------------------- add (pure parts unit-tested)


def to_item(row: dict, added: str) -> dict:
    """One reviewed row -> an eval item in the same shape as the dev/test items (evals/eval_data.py)."""
    kind = (row.get("kind") or "").strip().lower()
    question = mask_text((row.get("question") or "").strip())
    gold = mask_text((row.get("gold_answer") or "").strip())
    if kind not in KINDS:
        raise ValueError(f"{row.get('case_id')}: kind must be one of {KINDS} (got {kind!r})")
    if not question:
        raise ValueError(f"{row.get('case_id')}: question is empty")
    if kind == "answerable" and not gold:
        raise ValueError(f"{row.get('case_id')}: an answerable case needs gold_answer (a human writes it)")
    evidence = []
    if doc := (row.get("gold_doc") or "").strip():
        page = str(row.get("gold_page") or "").strip()
        if not page.isdigit() or int(page) < 1:
            raise ValueError(f"{row.get('case_id')}: gold_page must be the 1-based page shown in sources")
        evidence.append({"doc_name": doc, "page": int(page) - 1})  # evals compare 0-based pages
    return {
        "input": {"question": question},
        "expected_output": {
            "answer": gold if kind == "answerable" else None,
            "justification": mask_text((row.get("notes") or "").strip()),
            "evidence": evidence,
            "should_abstain": kind == "unanswerable",
        },
        "metadata": {
            "id": row["case_id"],
            "kind": kind,
            "source": "user_feedback",
            "trace_id": row.get("trace_id") or "",
            "added": added,
        },
    }


def reviewed_items(rows: list[dict], known: dict[str, dict], added: str) -> tuple[list[dict], Counter]:
    """Rows marked `add` -> new items. Skips rows not reviewed, already-collected ids and questions; refuses
    (raises) a held-out test question, which an edit in the sheet could have introduced."""
    items, counts = [], Counter()
    for row in rows:
        decision = (row.get("decision") or "").strip().lower()
        if not (row.get("case_id") or "").strip():
            continue
        if decision not in DECISIONS:
            counts["not reviewed yet" if not decision else f"unknown decision {decision!r}"] += 1
            continue
        if decision == "skip":
            counts["skipped by the reviewer"] += 1
            continue
        item = to_item(row, added)
        match = known.get(normalize(item["input"]["question"]), {})
        if match.get("split") == "test":
            raise ValueError(f"{row['case_id']}: matches held-out test question {match['id']}; it must stay unseen")
        if match.get("split") == "regression" or any(i["metadata"]["id"] == row["case_id"] for i in items):
            counts["already in the regression set"] += 1
            continue
        items.append(item)
        counts["added"] += 1
    return items, counts


def add(sheet: Path) -> Counter:
    existing_ids = {it["metadata"]["id"] for it in load_regression()}
    items, counts = reviewed_items(_sheet_rows(sheet), known_questions(), date.today().isoformat())
    new = [it for it in items if it["metadata"]["id"] not in existing_ids]  # same case id, edited question
    if duplicates := len(items) - len(new):
        counts["already in the regression set"] += duplicates
        counts["added"] -= duplicates
    if new:
        REGRESSION_PATH.parent.mkdir(exist_ok=True)
        with REGRESSION_PATH.open("a", encoding="utf-8", newline="\n") as f:
            for it in new:
                f.write(json.dumps(it, ensure_ascii=False) + "\n")
    return counts


# --------------------------------------------------------------------------- CLI


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    q = sub.add_parser("queue", help="thumbs-down answers -> review sheet")
    q.add_argument("--days", type=int, default=30)
    a = sub.add_parser("add", help="reviewed sheet -> evals/datasets/regression.jsonl")
    a.add_argument("sheet", type=Path)
    sub.add_parser("upload", help="regression.jsonl -> Langfuse dataset financebench-regression")
    args = ap.parse_args()

    if args.cmd == "queue":
        sheet, rows, skipped = queue(args.days)
        print(f"{len(rows)} thumbs-down answers to review" + (f" -> {sheet}" if sheet else ""))
        for reason, n in skipped.items():
            print(f"  not queued: {n} ({reason})")
        if sheet:
            print("Fill decision (add|skip), kind (answerable|unanswerable), gold_answer, optionally gold_doc +")
            print(f"gold_page (1-based) and notes; then: python -m evals.feedback add {sheet}")
    elif args.cmd == "add":
        counts = add(args.sheet)
        print(", ".join(f"{k}: {v}" for k, v in counts.items()) or "nothing to add")
        print(f"regression set: {len(load_regression())} cases in {REGRESSION_PATH}")
        if counts.get("added"):
            print("Next: python -m evals.feedback upload")
    elif args.cmd == "upload":
        from evals.eval_data import upload

        active, archived = upload("regression")
        print(f"financebench-regression: {active} active, {archived} archived")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
