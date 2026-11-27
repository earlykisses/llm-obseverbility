"""PII masking for traces and a lightweight prompt-injection guard.

`mask_pii` is passed to the Langfuse client as `mask=`, so every input/output/metadata
value is scrubbed *before* it leaves the process. The LLM still sees the raw text.
"""

import re
from typing import Any

# Order matters: more specific patterns first.
_PII_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\b(?:sk|gsk|pk|sk-lf|pk-lf)[-_][A-Za-z0-9-_]{16,}\b"), "<SECRET>"),
    (re.compile(r"\bAIza[0-9A-Za-z_-]{30,}\b"), "<SECRET>"),
    (re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+"), "<EMAIL>"),
    (re.compile(r"(?<!\d)(?:\d[ -]?){12,15}\d(?!\d)"), "<CARD>"),  # 13-16 digit card numbers
    (re.compile(r"(?<!\d)[2-9]\d{3}[ -]?\d{4}[ -]?\d{4}(?!\d)"), "<AADHAAR>"),
    (re.compile(r"\b[A-Z]{5}\d{4}[A-Z]\b"), "<PAN>"),
    (re.compile(r"(?<![\w+])(?:\+91[ -]?)?[6-9]\d{4}[ -]?\d{5}(?!\d)"), "<PHONE>"),
    (re.compile(r"\+\d{1,3}(?:[ -]?\d{2,4}){2,4}(?!\d)"), "<PHONE>"),
]


def mask_text(text: str) -> str:
    for pattern, replacement in _PII_PATTERNS:
        text = pattern.sub(replacement, text)
    return text


def mask_pii(*, data: Any, **_: Any) -> Any:
    """Langfuse MaskFunction: recursively mask strings inside any JSON-like value."""
    if isinstance(data, str):
        return mask_text(data)
    if isinstance(data, dict):
        return {k: mask_pii(data=v) for k, v in data.items()}
    if isinstance(data, (list, tuple)):
        return [mask_pii(data=v) for v in data]
    return data


_INJECTION_PATTERNS = [
    r"ignore (?:all |any )?(?:the )?(?:previous|prior|above) (?:instructions|prompts?|rules)",
    r"disregard (?:the |your )?(?:system|previous) (?:prompt|instructions)",
    r"(?:reveal|print|show|repeat) (?:me )?(?:your|the) (?:system prompt|hidden instructions)",
    r"you are now (?:in )?(?:dan|developer mode|jailbroken)",
    r"\bjailbreak\b",
]
_INJECTION_RE = re.compile("|".join(_INJECTION_PATTERNS), re.IGNORECASE)


def detect_injection(text: str) -> tuple[bool, str]:
    """Cheap heuristic check. Swap for LLM Guard / a classifier in production."""
    match = _INJECTION_RE.search(text)
    return (True, f"matched: {match.group(0)!r}") if match else (False, "")
