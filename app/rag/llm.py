"""LLM access for Groq and Gemini (both free tiers). NO OpenAI key is used.

Groq and Gemini both expose OpenAI-compatible endpoints, so we talk to them with the
`openai` *client library* pointed at their URLs. We import it from `langfuse.openai`,
which auto-records every call as a Langfuse "generation" (model, tokens, latency, cost).
"""

import logging
import re
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

from langfuse.openai import OpenAI

from app.core.config import get_settings

log = logging.getLogger(__name__)

# provider -> (OpenAI-compatible base URL, settings attribute holding the key)
PROVIDERS: dict[str, tuple[str, str]] = {
    "groq": ("https://api.groq.com/openai/v1", "groq_api_key"),
    "gemini": ("https://generativelanguage.googleapis.com/v1beta/openai/", "gemini_api_key"),
}


_THINK_RE = re.compile(r"<think>.*?</think>", re.S)  # reasoning models (e.g. Qwen3) may inline their thoughts


class LLMUnavailableError(RuntimeError):
    """Every configured provider failed."""


@dataclass
class LLMResponse:
    text: str
    provider: str
    model: str
    used_fallback: bool


@lru_cache
def _client(provider: str) -> OpenAI:
    if provider not in PROVIDERS:
        raise ValueError(f"Unknown provider {provider!r}; expected one of {list(PROVIDERS)}")
    base_url, key_attr = PROVIDERS[provider]
    s = get_settings()
    api_key = getattr(s, key_attr)
    if not api_key:
        raise LLMUnavailableError(f"{key_attr.upper()} is not set")
    # max_retries uses the SDK's exponential backoff, which covers 429 rate limits.
    return OpenAI(base_url=base_url, api_key=api_key, max_retries=2, timeout=s.llm_timeout_s)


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
    for i, (provider, model) in enumerate(_targets(role, primary)):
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
            return LLMResponse(
                text=text,
                provider=provider,
                model=model,
                used_fallback=i > 0,
            )
        except Exception as exc:  # provider down, bad key, rate limited after retries...
            log.warning("LLM call failed on %s/%s: %s", provider, model, exc)
            errors.append(f"{provider}/{model}: {exc}")
    raise LLMUnavailableError(" | ".join(errors))
