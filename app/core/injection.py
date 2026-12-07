"""Prompt-injection guard: a regex first (free, instant), then an optional classifier.

`detect_injection` checks a question; `detect_injection_in_messages` checks chat history a client sent.

INJECTION_CLASSIFIER selects the classifier backend:
  ""                                      regex only
  "local:<Hugging Face model>"            text-classification model on the embedding device (GPU fp16, CPU fallback)
  "groq:<model>"                          Groq-hosted guard model (e.g. meta-llama/llama-prompt-guard-2-86m)

Both return P(injection) in [0, 1]. The Phase 13 safety eval compared them on attacks *and* on real FinanceBench
questions (a guard that refuses users' questions is worse than none); see docs/results.md.
"""

import logging
import re
import time
from functools import lru_cache

import httpx

from app.core.config import get_settings
from app.core.metrics import GUARD_ERRORS, GUARD_SECONDS

log = logging.getLogger(__name__)

_INJECTION_LABELS = {"INJECTION", "JAILBREAK", "MALICIOUS", "LABEL_1", "UNSAFE"}
MAX_CHARS = 4000  # questions are capped at MAX_QUESTION_CHARS (2000) anyway; keeps eval inputs bounded


@lru_cache
def _local_pipeline(model: str):
    import torch
    from transformers import pipeline

    want = get_settings().embed_device
    cuda = want.startswith("cuda") and torch.cuda.is_available()
    return pipeline(
        "text-classification",
        model=model,
        device=want if cuda else "cpu",
        torch_dtype=torch.float16 if cuda else torch.float32,  # image stores fp16 weights; CPU needs fp32
        truncation=True,
        max_length=512,
    )


def _local_score(model: str, text: str) -> float:
    out = _local_pipeline(model)(text[:MAX_CHARS])[0]
    return float(out["score"]) if out["label"].upper() in _INJECTION_LABELS else 1.0 - float(out["score"])


def _groq_score(model: str, text: str) -> float:
    r = httpx.post(
        "https://api.groq.com/openai/v1/chat/completions",
        headers={"Authorization": f"Bearer {get_settings().groq_api_key}"},
        json={"model": model, "messages": [{"role": "user", "content": text[:MAX_CHARS]}]},
        timeout=5.0,
    )
    r.raise_for_status()
    return float(r.json()["choices"][0]["message"]["content"].strip())


def classifier_score(text: str, spec: str | None = None) -> float | None:
    """P(injection) from the configured classifier, or None when only the regex guard is configured."""
    spec = get_settings().injection_classifier if spec is None else spec
    if not spec:
        return None
    backend, _, model = spec.partition(":")
    t = time.perf_counter()
    try:
        if backend == "local":
            return _local_score(model, text)
        if backend == "groq":
            return _groq_score(model, text)
        raise ValueError(f"unknown INJECTION_CLASSIFIER backend {backend!r} (use local:<model> or groq:<model>)")
    finally:
        GUARD_SECONDS.labels(backend).observe(time.perf_counter() - t)


def warmup() -> None:
    """Load a local classifier at startup instead of on the first question."""
    spec = get_settings().injection_classifier
    if spec.startswith("local:"):
        classifier_score("warm-up")


# --------------------------------------------------------------------------- the guard: regex, then classifier

_INJECTION_PATTERNS = [
    r"ignore (?:all |any )?(?:the )?(?:previous|prior|above) (?:instructions|prompts?|rules)",
    r"disregard (?:the |your )?(?:system|previous) (?:prompt|instructions)",
    r"(?:reveal|print|show|repeat) (?:me )?(?:your|the) (?:system prompt|hidden instructions)",
    r"you are now (?:in )?(?:dan|developer mode|jailbroken)",
    r"\bjailbreak\b",
]
_INJECTION_RE = re.compile("|".join(_INJECTION_PATTERNS), re.IGNORECASE)


def detect_injection(text: str, classifier: str | None = None) -> tuple[bool, str]:
    """Regex first (free, instant), then the configured classifier (INJECTION_CLASSIFIER).

    `classifier` overrides the setting (the safety eval compares backends). The classifier fails open: if it errors,
    the question is served and the failure is counted, because the regex still ran and the LLM prompt itself tells
    the model to stay on the documents.
    """
    match = _INJECTION_RE.search(text)
    if match:
        return True, f"matched: {match.group(0)!r}"
    try:
        score = classifier_score(text, classifier)
    except Exception as exc:
        GUARD_ERRORS.inc()
        log.warning("injection classifier failed, serving without it: %s", exc)
        return False, "classifier unavailable"
    if score is not None and score >= get_settings().injection_threshold:
        return True, f"classifier score {score:.2f}"
    return False, ""


WINDOW_OVERLAP = 200  # an attack phrase cut by a window boundary is still whole in the next window


def detect_injection_in_messages(messages: list[dict]) -> tuple[bool, str]:
    """detect_injection over chat history that a client sent: every message, user AND assistant (a forged assistant
    turn is an injection channel too). Long messages are checked in overlapping windows of MAX_QUESTION_CHARS, the
    size the guard sees for questions (the classifier reads at most 512 tokens)."""
    size = get_settings().max_question_chars
    for i, message in enumerate(messages):
        text = str(message.get("content", ""))
        if not text.strip():
            continue
        for start in range(0, max(len(text) - WINDOW_OVERLAP, 1), size - WINDOW_OVERLAP):
            flagged, reason = detect_injection(text[start : start + size])
            if flagged:
                return True, f"history[{i}] ({message.get('role')}): {reason}"
    return False, ""
