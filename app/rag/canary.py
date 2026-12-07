"""Golden-question canary (roadmap item 8): the API answers 4 questions with known numeric answers through the real
pipeline every CANARY_INTERVAL_S (6 h), and records whether each answer is still right.

It catches what no request metric shows: Groq changing a model behind the same name, the wrong prompt label in
production, a broken re-index. Checks per question, cheapest first:
  outage        the pipeline returned an outage status (llm_error, retrieval_error, overloaded): other alerts own it
  fallback      answered by the fallback model: an availability signal, not the canary's question
  refused       no_context / blocked / "I don't know" for a question it answered on every dev run
  wrong_source  the gold filing is not among the 4 passages (a broken or wrong index)
  wrong_answer  the number differs from the gold answer by more than 1% (app/rag/numeric.py, as numeric_match)
  pass

No judge tokens: the answers are numbers. Cost: ~1.7K generator tokens per question, 4 runs/day ~ 27K tokens/day.
The questions are dev-split items (never test) that both recent dev runs answered fully right with the gold page in
context. Two routes each (simple -> gpt-oss-20b, complex -> gpt-oss-120b), so both models are watched.

Scheduling: the API polls every 10 min and runs when the Redis key `canary:lock` (TTL = interval) is free, so the
cadence survives restarts and two replicas never both run it. Redis down = no run (the "not running" alert fires).
Manual run (laptop, ignores the lock): python -m app.rag.canary
"""

import asyncio
import logging
import sys
import time
from dataclasses import dataclass

from starlette.concurrency import run_in_threadpool

from app.core.config import get_settings
from app.core.metrics import CANARY_CHECKS, CANARY_FAILURE_STREAK, CANARY_LAST_RUN, CANARY_PROMPT_VERSION
from app.core.observability import init_langfuse
from app.core.redis_client import RedisUnavailable, get_redis, mark_down
from app.rag import pipeline
from app.rag.numeric import numbers_match, parse_numbers
from app.rag.prompts import get_rag_prompt

log = logging.getLogger(__name__)
LOCK_KEY = "canary:lock"
POLL_S = 600
STARTUP_DELAY_S = 120  # after warm-up, outside a restart loop's first seconds
QUALITY_FAILURES = ("wrong_answer", "wrong_source", "refused")
OUTAGE_STATUSES = ("llm_error", "retrieval_error", "overloaded")


@dataclass(frozen=True)
class Golden:
    id: str  # Prometheus label: short and fixed
    source_id: str  # FinanceBench dev item
    question: str
    expected: float  # in the reference's units (USD millions, percent, ratio)
    doc: str  # gold filing


GOLDEN = (
    Golden(
        "3m_capex",
        "financebench_id_03029",
        "What is the FY2018 capital expenditure amount (in USD millions) for 3M? Give a response to the question by "
        "relying on the details shown in the cash flow statement.",
        1577.0,
        "3M_2018_10K",
    ),
    Golden(
        "costco_assets",
        "financebench_id_04209",
        "Using only the information within the balance sheet, how much total assets did Costco have at the end of "
        "FY2021? Answer in USD millions.",
        59268.0,
        "COSTCO_2021_10K",
    ),
    Golden(
        "amazon_growth",
        "financebench_id_08135",
        "What is Amazon's year-over-year change in revenue from FY2016 to FY2017 (in units of percents and round to "
        "one decimal place)? Calculate what was asked by utilizing the line items clearly shown in the statement of "
        "income.",
        30.8,
        "AMAZON_2017_10K",
    ),
    Golden(
        "lockheed_turnover",
        "financebench_id_04412",
        "We need to calculate a reasonable approximation (or exact number if possible) of a financial metric. Basing "
        "your judgment by information plainly provided in the balance sheet and the P&L statement, what is Lockheed "
        "Martin's FY2020 asset turnover ratio? Asset turnover ratio is defined as: FY2020 revenue / (average total "
        "assets between FY2019 and FY2020). Round your answer to two decimal places.",
        1.33,
        "LOCKHEEDMARTIN_2020_10K",
    ),
)
QUESTION_IDS = tuple(g.id for g in GOLDEN)


def classify(golden: Golden, result: pipeline.RagResult) -> str:
    """One outcome per answer (see the module docstring). Pure: unit-tested without an LLM."""
    if result.status in OUTAGE_STATUSES:
        return "outage"
    if result.used_fallback:
        return "fallback"
    if result.status != "ok" or result.answer.lstrip().lower().startswith("i don't know"):
        return "refused"
    if golden.doc not in {h.doc_name for h in result.sources}:
        return "wrong_source"
    if not numbers_match(golden.expected, parse_numbers(result.answer)):
        return "wrong_answer"
    return "pass"


def _record(golden: Golden, outcome: str, trace_id: str | None) -> None:
    CANARY_CHECKS.labels(golden.id, outcome).inc()
    streak = CANARY_FAILURE_STREAK.labels(golden.id)
    if outcome == "pass":
        streak.set(0)
    elif outcome in QUALITY_FAILURES:
        streak.inc()
    if trace_id and get_settings().tracing_enabled and outcome in ("pass", *QUALITY_FAILURES):
        init_langfuse().create_score(
            name="canary_pass", value=float(outcome == "pass"), data_type="BOOLEAN", trace_id=trace_id, comment=outcome
        )


def run_once() -> list[dict]:
    """Answer every golden question once (no cache) and record the outcomes. Returns one row per question."""
    prompt = get_rag_prompt()
    CANARY_PROMPT_VERSION.set(0 if getattr(prompt, "is_fallback", False) else float(getattr(prompt, "version", 0)))
    rows = []
    for golden in GOLDEN:
        started = time.perf_counter()
        result = pipeline.answer(golden.question, user_id="canary", tags=["canary"], use_cache=False)
        outcome = classify(golden, result)
        _record(golden, outcome, result.trace_id)
        rows.append(
            {
                "question": golden.id,
                "outcome": outcome,
                "expected": golden.expected,
                "answer": result.answer[:160],
                "model": result.model,
                "status": result.status,
                "trace_id": result.trace_id,
                "latency_s": round(time.perf_counter() - started, 2),
            }
        )
        log.info("canary", extra={"question": golden.id, "outcome": outcome, "trace_id": result.trace_id})
    CANARY_LAST_RUN.set(time.time())
    init_langfuse().flush()
    return rows


def reserve_slot() -> bool:
    """True when this process may run now: `canary:lock` was free and is now held for one interval."""
    s = get_settings()
    try:
        return bool(get_redis().set(LOCK_KEY, str(int(time.time())), nx=True, ex=max(60, s.canary_interval_s - POLL_S)))
    except RedisUnavailable:
        return False
    except Exception as exc:
        mark_down("canary", exc)
        return False


async def loop() -> None:
    """Started by the API's lifespan when CANARY_ENABLED. Never raises: a failed run is logged and retried later."""
    CANARY_LAST_RUN.set(time.time())  # the "not running" alert counts from here until the first run completes
    await asyncio.sleep(STARTUP_DELAY_S)
    while True:
        try:
            if await run_in_threadpool(reserve_slot):
                await run_in_threadpool(run_once)
        except asyncio.CancelledError:
            raise
        except Exception:
            log.exception("canary run failed")
        await asyncio.sleep(POLL_S)


def main() -> int:
    rows = run_once()
    for r in rows:
        print(f"{r['question']:<18} {r['outcome']:<13} expected {r['expected']:<8g} {r['model']:<26} {r['answer']!r}")
    failed = [r for r in rows if r["outcome"] != "pass"]
    print(f"{len(rows) - len(failed)}/{len(rows)} pass")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
