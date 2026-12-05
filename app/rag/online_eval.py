"""Online evaluation (roadmap item 7): an LLM judge scores a sample of live answers after they are served.

    /v1/chat → answer served → schedule(): eligible? sampled? → background task (after the response is sent):
        daily cap (Redis) → judge: groundedness + relevance (ONLINE_JUDGE_PROMPT)
        → Langfuse scores online_groundedness / online_relevance on the answer's trace
        → Prometheus rag_online_eval_score{metric} → Grafana panel + "online groundedness" alert

Offline evals need a gold answer, so they only say how the system did on 150 fixed questions. Live traffic has no
gold answer, but groundedness (is every figure in the retrieved passages?) can still be checked, so this answers the
production question: is answer quality dropping right now? It is not correctness: a grounded answer can still be
wrong if retrieval found the wrong page (72% of the test failures, docs/results.md).

Rules:
- Off the request path: the user already has the answer when the judge starts (FastAPI BackgroundTasks).
- Only fresh answers are judged: cache hits, refusals, "I don't know", blocked questions and outages are skipped,
  because there is nothing new to judge.
- Budgeted: ONLINE_EVAL_SAMPLE_RATE of eligible answers, at most ONLINE_EVAL_DAILY_CAP per UTC day (a Redis counter,
  so the cap holds across restarts). If Redis is down, nothing is judged: the cap protects the judge quota that the
  offline evals share (see config.py).
- One judgment at a time: Groq's free tier allows 8K tokens/min per model, ~3 judgments. A second sampled answer
  while one is running is skipped (counted), never queued.
- Evals never trigger it: they call pipeline.answer() directly, not the API route.
"""

import contextvars
import json
import logging
import random
import re
import threading
from datetime import UTC, datetime

from fastapi import BackgroundTasks
from langfuse import observe, propagate_attributes

from app.core.config import get_settings
from app.core.metrics import ONLINE_EVALS, ONLINE_METRICS, ONLINE_SCORE
from app.core.observability import init_langfuse
from app.core.redis_client import RedisUnavailable, get_redis, mark_down
from app.rag.llm import LLMUnavailableError, complete
from app.rag.pipeline import RagResult, format_context
from app.rag.prompts import ONLINE_JUDGE_PROMPT
from app.rag.vectorstore import Hit

log = logging.getLogger(__name__)
_busy = threading.Semaphore(1)
_JSON_RE = re.compile(r"\{.*\}", re.S)


def eligible(result: RagResult) -> bool:
    """A fresh, answered response: the only kind where a judgment says something new."""
    return (
        result.status == "ok"
        and not result.cache_hit
        and bool(result.trace_id)
        and bool(result.sources)
        and not result.answer.lstrip().lower().startswith("i don't know")
    )


def schedule(tasks: BackgroundTasks, question: str, result: RagResult, *, rand=random.random) -> bool:
    """Called by /v1/chat after the answer is built. Returns True if a judgment was scheduled."""
    s = get_settings()
    if not s.online_eval_enabled or not eligible(result):
        return False
    if rand() >= s.online_eval_sample_rate:
        ONLINE_EVALS.labels("skipped_sample").inc()
        return False
    tasks.add_task(run, question, result.answer, list(result.sources), result.trace_id, result.model)
    return True


def _reserve_daily_slot() -> bool:
    """Count this judgment against today's cap. False when the cap is reached or cannot be checked."""
    cap = get_settings().online_eval_daily_cap
    if cap <= 0:
        return False
    key = f"online_eval:{datetime.now(UTC):%Y-%m-%d}"
    try:
        r = get_redis()
        n = r.incr(key)
        if n == 1:
            r.expire(key, 2 * 24 * 3600)
    except RedisUnavailable:
        return False
    except Exception as exc:
        mark_down("online_eval", exc)
        return False
    return n <= cap


def _clamp(value) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return min(max(float(value), 0.0), 1.0)


def parse_verdict(text: str) -> dict:
    """{"groundedness": float, "relevance": float, "reason": str}; ValueError if the judge's reply is unusable."""
    match = _JSON_RE.search(text or "")
    if not match:
        raise ValueError(f"no JSON in judge reply: {text[:200]!r}")
    data = json.loads(match.group(0))
    scores = {m: _clamp(data.get(m)) for m in ONLINE_METRICS}
    if any(v is None for v in scores.values()):
        raise ValueError(f"judge reply lacks a numeric score: {match.group(0)[:200]!r}")
    return {**scores, "reason": str(data.get("reason", ""))[:500]}


@observe(name="online-eval", as_type="evaluator")
def _judge(question: str, answer: str, hits: list[Hit], source_trace_id: str, answer_model: str) -> dict:
    """Its own trace (user "online-eval"), so judge tokens never inflate the cost of the user's trace."""
    with propagate_attributes(
        user_id="online-eval",
        tags=["online-eval"],
        trace_name="online-eval",
        metadata={"source_trace_id": source_trace_id, "answer_model": answer_model or "unknown"},
    ):
        prompt = ONLINE_JUDGE_PROMPT.format(question=question, context=format_context(hits) or "(none)", answer=answer)
        resp = complete([{"role": "user", "content": prompt}], name="online-judge", role="judge", temperature=0)
        verdict = parse_verdict(resp.text)
        verdict["judge_trace_id"] = init_langfuse().get_current_trace_id()
        return verdict


def run(question: str, answer: str, hits: list[Hit], trace_id: str, model: str) -> dict | None:
    """The background task. Never raises: a judge problem must not show up as an API error."""
    if not _busy.acquire(blocking=False):
        ONLINE_EVALS.labels("skipped_busy").inc()
        return None
    try:
        if not _reserve_daily_slot():
            ONLINE_EVALS.labels("skipped_budget").inc()
            return None
        try:
            # A fresh context: the background task inherits the request's tracing context, and the first live run
            # (2026-12-05) put the judge's spans and tokens inside the user's own trace. Empty context = new trace.
            verdict = contextvars.Context().run(_judge, question, answer, hits, trace_id, model)
        except (LLMUnavailableError, ValueError) as exc:
            ONLINE_EVALS.labels("error").inc()
            log.warning("online eval failed for trace %s: %s", trace_id, exc)
            return None
        for metric in ONLINE_METRICS:
            ONLINE_SCORE.labels(metric).observe(verdict[metric])
        ONLINE_EVALS.labels("judged").inc()
        _record_scores(trace_id, verdict)
        return verdict
    except Exception:  # anything unexpected: log it, keep serving
        ONLINE_EVALS.labels("error").inc()
        log.exception("online eval crashed for trace %s", trace_id)
        return None
    finally:
        _busy.release()


def _record_scores(trace_id: str, verdict: dict) -> None:
    """Scores land on the answer's own trace, next to user feedback, so one trace shows both verdicts."""
    if not get_settings().tracing_enabled:
        return
    lf = init_langfuse()
    meta = {"judge_trace_id": verdict.get("judge_trace_id"), "judge_model": get_settings().judge_model}
    for metric in ONLINE_METRICS:
        lf.create_score(
            name=f"online_{metric}",
            value=verdict[metric],
            data_type="NUMERIC",
            trace_id=trace_id,
            comment=verdict["reason"],
            metadata=meta,
        )
