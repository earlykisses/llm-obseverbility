"""Reads an eval run back from Langfuse for the judge audit: the answers and contexts the model saw, and the
judge's reasons. Traces of user "eval-bot" on the run's local dates. No LLM calls.
"""

import json
from collections import defaultdict
from datetime import date, datetime, time, timedelta


def run_days(record: dict) -> list[str]:
    return sorted({m.split(" ")[0] for m in record.get("merged_from") or []} or {record["date"]})


def user_message(raw) -> str:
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
                user = user_message(d.get("input"))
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
