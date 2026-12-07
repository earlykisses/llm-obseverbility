"""Multi-turn and robustness eval (roadmap item 5): conversations replayed turn by turn through the pipeline.

  python -m evals.run_conversations --mode retrieval --label <name>   # no LLM calls: detection + retrieval only
  python -m evals.run_conversations --mode full --label <name>        # answers too (~28 answers, ~50K tokens)

The set (evals/datasets/conversations.jsonl, 18 conversations, 28 turns, built from dev filings only):
  follow_up     "And in FY2017?": the company and year carry over (app/rag/query_understanding.py)
  topic_switch  "What about 3M's capex?": the old company is dropped
  alias         "MMM", "MSFT", "Lockheed": names people use for corpus companies
  paraphrase    jargon, line-item wording, typos, "costco total assets fy21": the same number every time
  ambiguous     "What was revenue last year?": no company named, so it must not guess one

Checks per turn, no judge (each expectation is a number, a company or "don't guess"):
  understood    query understanding found exactly the expected company (after carry-over)
  retrieved     the top passage comes from that company's filings
  answer        the number is within 1% of the gold value (app/rag/numeric.py, as numeric_match)   [full mode]
  no_guess      for ambiguous turns: a refusal, or an answer without any figure                    [full mode]
Gold numbers for follow-ups come from the prior-year columns of the same statement pages as dev questions.

Retrieval mode feeds each conversation's reference answers back as history, so a wrong answer can't derail the next
turn; full mode replays the bot's own answers, as a user would see them. Like run_experiment: no cache, no fallback
model, a budget pre-flight, and runs with LLM errors are saved as *_INVALID.json. Turns are grouped per conversation in
Langfuse Sessions (session eval-mt-<label>-<id>, tags eval + multiturn).
"""

import argparse
import json
import sys
from collections import defaultdict
from datetime import date
from pathlib import Path

DATASET = Path(__file__).parent / "datasets" / "conversations.jsonl"
CATEGORIES = ("follow_up", "topic_switch", "alias", "paraphrase", "ambiguous")
CHECKS = ("understood", "retrieved", "answer", "no_guess")
OUTAGE_STATUSES = ("llm_error", "retrieval_error", "overloaded")
MAX_CONSECUTIVE_ERRORS = 3
NO_ANSWER = "I don't know based on the provided documents."


# --------------------------------------------------------------------------- pure helpers (unit-tested)


def load_conversations(path: Path = DATASET) -> list[dict]:
    with path.open(encoding="utf-8-sig") as f:
        return [json.loads(line) for line in f if line.strip()]


def reference_answer(expect: dict) -> str:
    """What a correct bot would have said: the history retrieval mode feeds into the next turn."""
    return f"{expect['number']:g} [1]." if "number" in expect else NO_ANSWER


def is_refusal(status: str | None, answer: str) -> bool:
    from evals.evaluators import is_abstain

    return is_abstain({"status": status, "answer": answer})


def check_turn(
    expect: dict, *, companies: list[str], sources: list[str], answer: str | None = None, status: str | None = None
) -> dict[str, bool]:
    """The checks that apply to this turn. answer=None: retrieval mode (no answer checks)."""
    from app.rag.numeric import numbers_match, parse_numbers

    checks: dict[str, bool] = {}
    if company := expect.get("company"):
        checks["understood"] = companies == [company]
        checks["retrieved"] = bool(sources) and sources[0] == company
    if answer is not None:
        refused = is_refusal(status, answer)
        if "number" in expect:
            checks["answer"] = not refused and numbers_match(float(expect["number"]), parse_numbers(answer))
        if expect.get("no_guess"):
            checks["no_guess"] = refused or not parse_numbers(answer)
    return checks


def summarize(rows: list[dict]) -> dict:
    """Per category and overall: turns checked, turns passed, and the pass rate of each check."""

    def block(rs: list[dict]) -> dict:
        checked = [r for r in rs if r["checks"]]
        out = {"turns": len(checked), "passed": sum(all(r["checks"].values()) for r in checked)}
        for name in CHECKS:
            vals = [r["checks"][name] for r in checked if name in r["checks"]]
            if vals:
                out[name] = f"{sum(vals)}/{len(vals)}"
        return out

    by_cat = defaultdict(list)
    for r in rows:
        by_cat[r["category"]].append(r)
    return {"overall": block(rows), **{c: block(by_cat[c]) for c in CATEGORIES if by_cat[c]}}


def leaked_questions(conversations: list[dict], test_questions: set[str]) -> list[str]:
    """Turns whose question is a held-out test question (normalized): the set must never contain one."""
    from app.rag.cache import normalize

    return [
        f"{c['id']}: {t['question']}"
        for c in conversations
        for t in c["turns"]
        if normalize(t["question"]) in test_questions
    ]


def render(summary: dict) -> str:
    lines = ["| Category | Turns passed | Understood | Retrieved | Answer | No guess |", "|---|---|---|---|---|---|"]
    for name, b in summary.items():
        cells = [b.get(c, "-") for c in CHECKS]
        lines.append(f"| {name} | {b['passed']}/{b['turns']} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


# --------------------------------------------------------------------------- the run


def _test_questions() -> set[str]:
    from app.rag.cache import normalize
    from evals.eval_data import load_items

    try:
        return {normalize(i["input"]["question"]) for i in load_items("test")}
    except FileNotFoundError:  # FinanceBench questions not downloaded (e.g. CI): nothing to compare with
        return set()


def run(conversations: list[dict], mode: str, label: str) -> dict:
    from app.rag import pipeline
    from app.rag.query_understanding import contextualize
    from app.rag.retrieval import retrieve

    rows, models, errors, consecutive = [], set(), 0, 0
    for conv in conversations:
        history: list[dict] = []
        for n, turn in enumerate(conv["turns"], 1):
            question, expect = turn["question"], turn["expect"]
            companies = contextualize(question, history)[1].companies
            row = {"conversation": conv["id"], "category": conv["category"], "turn": n, "question": question}
            if mode == "retrieval":
                hits = retrieve(question, history=history).hits
                row["sources"] = [h.doc_name for h in hits]
                row["checks"] = check_turn(expect, companies=companies, sources=[h.company for h in hits])
                answer = reference_answer(expect)
            else:
                result = pipeline.answer(
                    question,
                    history,
                    user_id="eval",
                    session_id=f"eval-mt-{label}-{conv['id']}",
                    tags=["eval", "multiturn"],
                    use_cache=False,
                )
                if result.status in OUTAGE_STATUSES:
                    errors += 1
                    consecutive += 1
                    row |= {"status": result.status, "checks": {}, "error": True}
                    rows.append(row)
                    if consecutive >= MAX_CONSECUTIVE_ERRORS:
                        print(f"{MAX_CONSECUTIVE_ERRORS} LLM/retrieval errors in a row: stopping (quota or network?)")
                        return {"rows": rows, "models": sorted(models), "errors": errors, "stopped": True}
                    break  # the rest of this conversation would build on a missing answer
                consecutive = 0
                if result.model:
                    models.add(result.model)
                answer = result.answer
                row |= {
                    "status": result.status,
                    "model": result.model,
                    "answer": answer[:300],
                    "sources": [h.doc_name for h in result.sources],
                    "trace_id": result.trace_id,
                }
                row["checks"] = check_turn(
                    expect,
                    companies=companies,
                    sources=[h.company for h in result.sources],
                    answer=answer,
                    status=result.status,
                )
            rows.append(row)
            mark = "ok " if all(row["checks"].values()) else "FAIL"
            print(f"  {mark} {conv['id']} turn {n}: {row['checks']}")
            history += [{"role": "user", "content": question}, {"role": "assistant", "content": answer}]
    return {"rows": rows, "models": sorted(models), "errors": errors, "stopped": False}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=("retrieval", "full"), default="retrieval")
    ap.add_argument("--label", required=True)
    ap.add_argument("--ignore-budget", action="store_true")
    args = ap.parse_args()

    from app.core.config import get_settings
    from evals import budget
    from evals.run_experiment import RESULTS_DIR, config_snapshot

    conversations = load_conversations()
    if leaked := leaked_questions(conversations, _test_questions()):
        print("NOT STARTING: held-out test questions in the set ->", leaked)
        return 4
    n_turns = sum(len(c["turns"]) for c in conversations)
    print(f"{len(conversations)} conversations, {n_turns} turns, mode {args.mode}")

    s = get_settings()
    if args.mode == "full":
        s.fallback_provider = ""  # generator only, like run_experiment: a mixed-model run is not a measurement
        from app.rag.query_understanding import analyze
        from app.rag.router import route

        questions = [t["question"] for c in conversations for t in c["turns"]]
        simple = sum(route(q, analyze(q)).tier == "simple" for q in questions) if s.router_enabled else 0
        problems = budget.check(n_turns, 0, judge=False, simple_items=simple)
        if problems and not args.ignore_budget:
            print("NOT STARTING: daily token budget would be exceeded ->", "; ".join(problems))
            return 3

    out = run(conversations, args.mode, args.label)
    summary = summarize(out["rows"])
    valid = out["errors"] == 0 and not out["stopped"]
    record = {
        "label": args.label,
        "split": "dev",
        "set": "conversations",
        "mode": args.mode,
        "date": date.today().isoformat(),
        "valid": valid,
        "errors": out["errors"],
        "models_used": out["models"],
        "config": config_snapshot(),
        "summary": summary,
        "rows": out["rows"],
    }
    from app.core.observability import init_langfuse

    init_langfuse().flush()
    path = RESULTS_DIR / f"{record['date']}_dev_multiturn-{args.mode}_{args.label}{'' if valid else '_INVALID'}.json"
    path.write_text(json.dumps(record, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(render(summary))
    print(f"saved {path}")
    return 0 if valid else 2


if __name__ == "__main__":
    sys.exit(main())
