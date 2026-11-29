"""Prompt-injection classifier that runs after the regex guard (app/core/safety.py).

INJECTION_CLASSIFIER selects the backend:
  ""                                      regex only
  "local:<Hugging Face model>"            text-classification model on the embedding device (GPU fp16, CPU fallback)
  "groq:<model>"                          Groq-hosted guard model (e.g. meta-llama/llama-prompt-guard-2-86m)

Both return P(injection) in [0, 1]. The Phase 13 safety eval compared them on attacks *and* on real FinanceBench
questions (a guard that refuses users' questions is worse than none); see docs/results.md.
"""

import time
from functools import lru_cache

import httpx

from app.core.config import get_settings
from app.core.metrics import GUARD_SECONDS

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
