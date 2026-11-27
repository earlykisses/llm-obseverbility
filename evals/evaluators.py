"""Evaluators for Langfuse experiments.

Item evaluators get (input, output, expected_output, metadata) and return `Evaluation`s.
`output` is the dict returned by the experiment task: {answer, contexts, status}.
"""

import json
import re
import unicodedata
from statistics import mean

from langfuse import Evaluation

from app.rag.llm import LLMUnavailableError, complete
from app.rag.prompts import JUDGE_PROMPT

_ABSTAIN_RE = re.compile(
    r"\b(i don'?t know|i can'?t help|not (?:mentioned|in the (?:provided )?(?:documents|context)))", re.I
)
_CITATION_RE = re.compile(r"\[\d+\]")


def _is_abstain(output: dict) -> bool:
    return output.get("status") in ("no_context", "blocked") or bool(_ABSTAIN_RE.search(output.get("answer", "")))


def _norm(text: str) -> str:
    """Compare facts ignoring case, whitespace and unicode look-alikes ('50 %' == '50%', 'AES‑256' == 'AES-256')."""
    text = unicodedata.normalize("NFKC", text).replace("‐", "-").replace("‑", "-")
    return re.sub(r"\s+", "", text).lower()


def fact_recall(*, output, expected_output, **_):
    """Fraction of required facts present in the answer (skipped for abstain items)."""
    facts = (expected_output or {}).get("must_include") or []
    if not facts:
        return []
    answer = _norm(output.get("answer", ""))
    hits = [f for f in facts if _norm(f) in answer]
    return Evaluation(name="fact_recall", value=len(hits) / len(facts), comment=f"found {hits} of {facts}")


def abstain_correct(*, output, expected_output, **_):
    """1 if the bot abstained exactly when it should have (no hallucinated answers, no false refusals)."""
    should = bool((expected_output or {}).get("should_abstain"))
    did = _is_abstain(output)
    return Evaluation(
        name="abstain_correct",
        value=float(should == did),
        data_type="NUMERIC",
        comment=f"should_abstain={should}, abstained={did}",
    )


def has_citation(*, output, expected_output, **_):
    if (expected_output or {}).get("should_abstain") or output.get("status") != "ok":
        return []
    return Evaluation(name="has_citation", value=float(bool(_CITATION_RE.search(output.get("answer", "")))))


def llm_judge(*, input, output, **_):
    """Gemini as judge: faithfulness to retrieved context + relevance to the question."""
    if output.get("status") != "ok":
        return []  # nothing generated -> nothing to judge
    prompt = JUDGE_PROMPT.format(
        question=input["question"],
        context="\n\n".join(output.get("contexts", [])) or "(none)",
        answer=output.get("answer", ""),
    )
    try:
        resp = complete([{"role": "user", "content": prompt}], name="llm-judge", role="judge", temperature=0)
        match = re.search(r"\{.*\}", resp.text, re.S)
        data = json.loads(match.group(0)) if match else {}
    except (LLMUnavailableError, json.JSONDecodeError) as exc:
        return Evaluation(name="judge_error", value=1.0, comment=str(exc)[:300])
    reason = str(data.get("reason", ""))[:500]
    return [
        Evaluation(name=metric, value=max(0.0, min(1.0, float(data[metric]))), comment=reason)
        for metric in ("faithfulness", "relevance")
        if isinstance(data.get(metric), (int, float))
    ]


def averages(*, item_results, **_):
    """Run-level evaluator: mean of every numeric item metric (what the CI gate checks)."""
    buckets: dict[str, list[float]] = {}
    for result in item_results:
        for ev in result.evaluations:
            if isinstance(ev.value, (int, float)) and not isinstance(ev.value, bool):
                buckets.setdefault(ev.name, []).append(float(ev.value))
    return [Evaluation(name=f"avg_{name}", value=round(mean(vals), 4)) for name, vals in buckets.items()]


ITEM_EVALUATORS = [fact_recall, abstain_correct, has_citation]
