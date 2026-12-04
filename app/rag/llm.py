"""LLM access for Groq and Gemini (both free tiers). NO OpenAI key is used.

Groq and Gemini both expose OpenAI-compatible endpoints, so we talk to them with the
`openai` *client library* pointed at their URLs. We import it from `langfuse.openai`,
which auto-records every call as a Langfuse "generation" (model, tokens, latency, cost).
"""

import logging
import re
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

from langfuse.openai import OpenAI

from app.core.config import get_settings
from app.core.metrics import LLM_COST, LLM_FALLBACKS, LLM_INFLIGHT, LLM_LATENCY, LLM_REQUESTS, LLM_TOKENS
from app.core.pricing import cost_usd

log = logging.getLogger(__name__)

# provider -> (OpenAI-compatible base URL, settings attribute holding the key)
PROVIDERS: dict[str, tuple[str, str]] = {
    "groq": ("https://api.groq.com/openai/v1", "groq_api_key"),
    "gemini": ("https://generativelanguage.googleapis.com/v1beta/openai/", "gemini_api_key"),
}


_THINK_RE = re.compile(r"<think>.*?</think>", re.S)  # reasoning models (e.g. Qwen3) may inline their thoughts


class LLMUnavailableError(RuntimeError):
    """Every configured provider failed."""


class LLMOverloadedError(RuntimeError):
    """Every LLM slot stayed busy longer than LLM_QUEUE_TIMEOUT_S."""


@lru_cache
def _slots() -> threading.BoundedSemaphore:
    return threading.BoundedSemaphore(max(1, get_settings().llm_max_concurrency))


@contextmanager
def llm_slot():
    """Bulkhead around answer generation: at most LLM_MAX_CONCURRENCY calls in flight.

    Without it, a cold cache or a Redis outage turns every request into an LLM call. They all queue on the
    provider's rate limit, the thread pool fills up, and even cheap paths slow down: p50 14 s in the Phase 10
    Redis drill. With it, excess requests wait at most LLM_QUEUE_TIMEOUT_S and then get a fast 503.
    """
    s = get_settings()
    if s.llm_max_concurrency <= 0:  # 0 = unlimited
        yield
        return
    if not _slots().acquire(timeout=s.llm_queue_timeout_s):
        raise LLMOverloadedError(f"{s.llm_max_concurrency} LLM calls already in flight")
    LLM_INFLIGHT.inc()
    try:
        yield
    finally:
        LLM_INFLIGHT.dec()
        _slots().release()


@dataclass
class LLMResponse:
    text: str
    provider: str
    model: str
    used_fallback: bool
    # input (uncached), cached, output (incl. reasoning), reasoning tokens + cost_usd; evals record it per answer
    usage: dict | None = None


@lru_cache
def _client(provider: str) -> OpenAI:
    if provider not in PROVIDERS:
        raise ValueError(f"Unknown provider {provider!r}; expected one of {list(PROVIDERS)}")
    base_url, key_attr = PROVIDERS[provider]
    s = get_settings()
    api_key = getattr(s, key_attr)
    if not api_key:
        raise LLMUnavailableError(f"{key_attr.upper()} is not set")
    # max_retries uses the SDK's exponential backoff, which covers 429 rate limits and connection errors.
    return OpenAI(base_url=base_url, api_key=api_key, max_retries=s.llm_max_retries, timeout=s.llm_timeout_s)


def _targets(role: str, primary: tuple[str, str] | None = None) -> list[tuple[str, str]]:
    """Ordered (provider, model) attempts. A routed request starts at `primary`; its fallback is the other
    generation model (big <-> small), so an outage of one pool is covered by the other."""
    s = get_settings()
    if role == "judge":
        return [(s.judge_provider, s.judge_model)]
    first = primary or (s.generator_provider, s.generator_model)
    targets = [first]
    if s.fallback_provider:  # empty = fallback disabled (evals)
        for candidate in ((s.generator_provider, s.generator_model), (s.fallback_provider, s.fallback_model)):
            if candidate != first:
                targets.append(candidate)
                break
    return targets


def complete(
    messages: list[dict[str, str]],
    *,
    name: str,
    role: str = "generator",
    prompt: Any = None,
    temperature: float | None = None,
    max_tokens: int | None = None,
    primary: tuple[str, str] | None = None,
) -> LLMResponse:
    """Chat completion with automatic fallback. `primary` = (provider, model) chosen by the router."""
    s = get_settings()
    errors: list[str] = []
    attempts = _targets(role, primary)
    for i, (provider, model) in enumerate(attempts):
        started = time.perf_counter()
        try:
            resp = _client(provider).chat.completions.create(
                model=model,
                messages=messages,
                temperature=s.temperature if temperature is None else temperature,
                max_tokens=max_tokens or s.max_tokens,
                # Langfuse-only kwargs (stripped before the HTTP request):
                name=name,
                langfuse_prompt=prompt,  # links this generation to the prompt version
                metadata={"provider": provider, "fallback": str(i > 0)},
            )
            text = _THINK_RE.sub("", resp.choices[0].message.content or "").strip()
            if not text:
                raise ValueError(f"empty completion (finish_reason={resp.choices[0].finish_reason})")
            usage = _record_success(role, model, time.perf_counter() - started, getattr(resp, "usage", None))
            if i > 0:
                LLM_FALLBACKS.labels(attempts[0][1], model).inc()
            return LLMResponse(
                text=text,
                provider=provider,
                model=model,
                used_fallback=i > 0,
                usage=usage,
            )
        except Exception as exc:  # provider down, bad key, rate limited after retries...
            LLM_REQUESTS.labels(role, model, "error").inc()
            LLM_LATENCY.labels(role, model).observe(time.perf_counter() - started)
            log.warning("LLM call failed on %s/%s: %s", provider, model, exc)
            errors.append(f"{provider}/{model}: {exc}")
    raise LLMUnavailableError(" | ".join(errors))


def _record_success(role: str, model: str, seconds: float, usage) -> dict | None:
    LLM_REQUESTS.labels(role, model, "ok").inc()
    LLM_LATENCY.labels(role, model).observe(seconds)
    if usage is None:
        return None
    prompt = getattr(usage, "prompt_tokens", 0) or 0
    completion = getattr(usage, "completion_tokens", 0) or 0  # includes hidden reasoning (billed as output)
    cached = getattr(getattr(usage, "prompt_tokens_details", None), "cached_tokens", 0) or 0
    reasoning = getattr(getattr(usage, "completion_tokens_details", None), "reasoning_tokens", 0) or 0
    for kind, n in (
        ("input", prompt - cached),
        ("cached", cached),
        ("output", completion - reasoning),
        ("reasoning", reasoning),
    ):
        if n > 0:
            LLM_TOKENS.labels(model, kind).inc(n)
    cost = cost_usd(model, prompt - cached, cached, completion)
    LLM_COST.labels(model).inc(cost)
    return {"input": prompt - cached, "cached": cached, "output": completion, "reasoning": reasoning, "cost_usd": cost}
