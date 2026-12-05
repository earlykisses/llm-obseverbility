"""Evaluators for FinanceBench experiments (Langfuse `run_experiment`).

Task output (see run_experiment.task):
  {"answer", "status", "contexts": [str], "sources": [[doc, page]], "retrieved": [[doc, page]] (top-20),
   "latency_s", "model"}

Item evaluators
  retrieval        page_recall@5/@10/@20, doc_recall@5, rr@10 (gold evidence page = doc_name + 0-based page)
  numeric_match    1/0 when the reference answer is a number (tolerance 1%, unit/scale aware)
  abstain_correct  1 if it abstained exactly when it should
  has_citation     answered items cite [n]
  llm_judge        correctness 1/0.5/0 vs reference + faithfulness 1/0 vs context (answerable & answered only)
Run evaluator
  summary          per-kind aggregates: answer_accuracy, hallucination_rate, false_refusal_rate, ...
"""

import json
import re
import statistics
import unicodedata

from langfuse import Evaluation

from app.core.config import get_settings
from app.rag.llm import LLMUnavailableError, complete
from app.rag.prompts import JUDGE_PROMPTS

ABSTAIN_RE = re.compile(
    r"\b(i don'?t know|i can'?t help|not (?:mentioned|available|provided|disclosed|in the (?:provided )?"
    r"(?:documents|context|passages)))",
    re.I,
)
CITATION_RE = re.compile(r"\[\d+\]")
# Infrastructure failures, not model behaviour: never scored as an answer or a refusal.
ERROR_STATUSES = frozenset({"llm_error", "retrieval_error", "overloaded", "skipped_quota"})
NUMBER_RE = re.compile(
    r"(?P<neg>-|\()?(?P<cur>\$)?\s?(?P<num>\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?)\s*"
    r"(?P<unit>%|percent|billion|bn|million|mn|thousand)?",
    re.I,
)
SCALES = {"billion": 1e9, "bn": 1e9, "million": 1e6, "mn": 1e6, "thousand": 1e3}
# A reference "1577.00" (USD millions) must match "$1.577 billion"; "15.6%" must match "0.156".
EQUIVALENT_FACTORS = [10.0**k for k in range(-9, 10, 3)] + [100.0, 0.01]
RETRIEVAL_K = (5, 10, 20)


def _norm(text: str) -> str:
    return unicodedata.normalize("NFKC", text or "").replace("‐", "-").replace("‑", "-")


def is_abstain(output: dict) -> bool:
    return output.get("status") in ("no_context", "blocked") or bool(ABSTAIN_RE.search(output.get("answer") or ""))


def parse_numbers(text: str) -> list[float]:
    """Numbers with scale applied. Citation markers ([4]) and bare years (2019) are not values:
    with scale-tolerant matching they would otherwise "match" references like 4 or 2.019."""
    values = []
    for m in NUMBER_RE.finditer(CITATION_RE.sub(" ", _norm(text))):
        raw = m.group("num")
        unit = (m.group("unit") or "").lower()
        if not m.group("cur") and not unit and raw.isdigit() and 1990 <= int(raw) <= 2039:
            continue  # a fiscal year, not an amount
        value = float(raw.replace(",", ""))
        value *= SCALES.get(unit, 1.0)
        if m.group("neg"):
            value = -value
        values.append(value)
    return values


def reference_number(answer: str | None) -> float | None:
    """The reference is 'numeric' when it is short and contains exactly one number (e.g. '$1577.00', '24.26%')."""
    if not answer or len(answer) > 40:
        return None
    nums = parse_numbers(answer)
    return nums[0] if len(nums) == 1 else None


def numbers_match(expected: float, candidates: list[float], rel_tol: float = 0.01) -> bool:
    for c in candidates:
        for f in EQUIVALENT_FACTORS:
            v = c * f
            if expected == 0:
                if abs(v) < 1e-9:
                    return True
            elif abs(v - expected) <= rel_tol * abs(expected):
                return True
    return False


# --------------------------------------------------------------------------- item evaluators


def retrieval(*, output, expected_output, **_):
    if expected_output.get("should_abstain") or not expected_output.get("evidence"):
        return []
    gold_pages = {(e["doc_name"], int(e["page"])) for e in expected_output["evidence"]}
    gold_docs = {d for d, _ in gold_pages}
    retrieved = [tuple(x) for x in output.get("retrieved", [])]
    rank = next((i for i, (d, p) in enumerate(retrieved, 1) if (d, p) in gold_pages), None)
    evals = [
        Evaluation(name=f"page_recall@{k}", value=float(any(x in gold_pages for x in retrieved[:k])))
        for k in RETRIEVAL_K
    ]
    evals.append(Evaluation(name="doc_recall@5", value=float(any(d in gold_docs for d, _ in retrieved[:5]))))
    evals.append(Evaluation(name="rr@10", value=1.0 / rank if rank and rank <= 10 else 0.0))
    return evals


def numeric_match(*, output, expected_output, **_):
    expected = reference_number(expected_output.get("answer"))
    if expected is None:
        return []
    ok = not is_abstain(output) and numbers_match(expected, parse_numbers(output.get("answer") or ""))
    return Evaluation(name="numeric_match", value=float(ok), comment=f"reference={expected:g}")


def abstain_correct(*, output, expected_output, **_):
    if output.get("status") in ERROR_STATUSES:  # an outage is neither a refusal nor a hallucination
        return []
    should, did = bool(expected_output.get("should_abstain")), is_abstain(output)
    return Evaluation(name="abstain_correct", value=float(should == did), comment=f"should={should} did={did}")


def has_citation(*, output, expected_output, **_):
    if expected_output.get("should_abstain") or is_abstain(output) or output.get("status") in ERROR_STATUSES:
        return []
    return Evaluation(name="has_citation", value=float(bool(CITATION_RE.search(output.get("answer") or ""))))


def parse_judge(text: str) -> dict:
    """{"correctness"?, "faithfulness"?, "reason"} from the judge's reply; scores clamped to [0, 1]."""
    match = re.search(r"\{.*\}", text or "", re.S)
    data = json.loads(match.group(0)) if match else {}
    out = {"reason": str(data.get("reason", ""))[:500]}
    for key in ("correctness", "faithfulness"):
        value = data.get(key)
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            out[key] = min(max(float(value), 0.0), 1.0)
    return out


def judge_answer(
    question: str, reference: str, justification: str, contexts: list[str], answer: str, version: str | None = None
) -> dict:
    """One judge call (JUDGE_PROMPTS[version], default JUDGE_PROMPT_VERSION). Raises LLMUnavailableError or
    json.JSONDecodeError; shared by the eval evaluator and evals/rejudge.py, so both grade exactly the same way."""
    version = version or get_settings().judge_prompt_version
    prompt = JUDGE_PROMPTS[version].format(
        question=question,
        reference=reference or "",
        justification=justification or "-",
        context="\n\n".join(f"[{i}] {c}" for i, c in enumerate(contexts, 1)) or "(none)",
        answer=answer or "",
    )
    resp = complete([{"role": "user", "content": prompt}], name="llm-judge", role="judge", temperature=0)
    return {**parse_judge(resp.text), "raw": resp.text[:200], "usage": resp.usage}


def llm_judge(*, input, output, expected_output, **_):
    """One judge call per answered, answerable item: correctness vs reference + faithfulness vs context."""
    if expected_output.get("should_abstain"):
        return []
    if is_abstain(output) or output.get("status") != "ok":
        return Evaluation(name="correctness", value=0.0, comment=f"no answer (status={output.get('status')})")
    try:
        verdict = judge_answer(
            input["question"],
            expected_output.get("answer") or "",
            expected_output.get("justification") or "",
            output.get("contexts", []),
            output.get("answer") or "",
        )
    except (LLMUnavailableError, json.JSONDecodeError) as exc:
        return Evaluation(name="judge_error", value=1.0, comment=str(exc)[:300])
    evals = [
        Evaluation(name=key, value=verdict[key], comment=verdict["reason"])
        for key in ("correctness", "faithfulness")
        if key in verdict
    ]
    return evals or Evaluation(name="judge_error", value=1.0, comment=f"unparseable: {verdict['raw']}")


ITEM_EVALUATORS = [retrieval, numeric_match, abstain_correct, has_citation]


# --------------------------------------------------------------------------- run evaluator


def _meta(item) -> dict:
    return (item.get("metadata") if isinstance(item, dict) else getattr(item, "metadata", None)) or {}


def summarize(rows: list[tuple[dict, dict, dict[str, float]]]) -> dict[str, float]:
    """rows = [(metadata, output, {metric: value})]. Pure function so it is unit-testable."""

    def avg(kind: str, metric: str) -> float | None:
        vals = [m[metric] for meta, _, m in rows if meta.get("kind") == kind and metric in m]
        return round(statistics.mean(vals), 4) if vals else None

    out: dict[str, float | None] = {
        "n_answerable": sum(meta.get("kind") == "answerable" for meta, _, _ in rows),
        "n_unanswerable": sum(meta.get("kind") == "unanswerable" for meta, _, _ in rows),
        "answer_accuracy": avg("answerable", "correctness"),
        "numeric_accuracy": avg("answerable", "numeric_match"),
        "faithfulness": avg("answerable", "faithfulness"),
        "citation_rate": avg("answerable", "has_citation"),
        "page_recall@5": avg("answerable", "page_recall@5"),
        "page_recall@10": avg("answerable", "page_recall@10"),
        "page_recall@20": avg("answerable", "page_recall@20"),
        "doc_recall@5": avg("answerable", "doc_recall@5"),
        "mrr@10": avg("answerable", "rr@10"),
    }
    refusal = avg("answerable", "abstain_correct")
    out["false_refusal_rate"] = round(1 - refusal, 4) if refusal is not None else None
    abstain = avg("unanswerable", "abstain_correct")
    out["hallucination_rate"] = round(1 - abstain, 4) if abstain is not None else None
    latencies = sorted(o["latency_s"] for _, o, _ in rows if isinstance(o, dict) and "latency_s" in o)
    if latencies:
        out["latency_p50_s"] = round(statistics.median(latencies), 2)
        out["latency_p95_s"] = round(latencies[min(len(latencies) - 1, int(0.95 * len(latencies)))], 2)
    # Router A/B: share of answered questions sent to the small model, and accuracy per route.
    routed = [(o.get("route"), m) for meta, o, m in rows if meta.get("kind") == "answerable" and o.get("route")]
    if routed:
        out["routed_simple_share"] = round(sum(r == "simple" for r, _ in routed) / len(routed), 4)
        for tier in ("simple", "complex"):
            vals = [m["correctness"] for r, m in routed if r == tier and "correctness" in m]
            if vals:
                out[f"answer_accuracy_{tier}"] = round(statistics.mean(vals), 4)
    # Cost per correct answer (runs since 2026-12-04 record usage per item): makes a cheaper, weaker setup (router)
    # comparable with a stronger, pricier one. Generation only; the judge is eval overhead, not serving cost.
    usages = [o["usage"] for _, o, _ in rows if isinstance(o, dict) and o.get("usage")]
    if usages:
        cost = sum(u.get("cost_usd", 0.0) for u in usages)
        tokens = sum(u.get("input", 0) + u.get("cached", 0) + u.get("output", 0) for u in usages)
        correct = sum(m.get("correctness", 0.0) for meta, _, m in rows if meta.get("kind") == "answerable")
        out["cost_usd_total"] = round(cost, 6)
        out["cost_per_answer_usd"] = round(cost / len(usages), 6)
        if correct:
            out["cost_per_correct_usd"] = round(cost / correct, 6)
            out["tokens_per_correct"] = round(tokens / correct, 1)
    out["judge_errors"] = sum(1 for _, _, m in rows if "judge_error" in m)
    out["llm_errors"] = sum(1 for _, o, _ in rows if isinstance(o, dict) and o.get("status") in ERROR_STATUSES)
    return {k: v for k, v in out.items() if v is not None}


def summary(*, item_results, **_):
    rows = [
        (_meta(r.item), r.output if isinstance(r.output, dict) else {}, {e.name: e.value for e in r.evaluations})
        for r in item_results
    ]
    return [Evaluation(name=k, value=float(v)) for k, v in summarize(rows).items()]
