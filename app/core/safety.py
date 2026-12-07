"""PII masking for traces and a lightweight prompt-injection guard.

`mask_pii` is passed to the Langfuse client as `mask=`, so every input/output/metadata
value is scrubbed *before* it leaves the process. The LLM still sees the raw text.
"""

import logging
import re
from collections.abc import Callable
from typing import Any

log = logging.getLogger(__name__)

# Verhoeff tables (Aadhaar's check digit algorithm)
_VD = [
    [0, 1, 2, 3, 4, 5, 6, 7, 8, 9],
    [1, 2, 3, 4, 0, 6, 7, 8, 9, 5],
    [2, 3, 4, 0, 1, 7, 8, 9, 5, 6],
    [3, 4, 0, 1, 2, 8, 9, 5, 6, 7],
    [4, 0, 1, 2, 3, 9, 5, 6, 7, 8],
    [5, 9, 8, 7, 6, 0, 4, 3, 2, 1],
    [6, 5, 9, 8, 7, 1, 0, 4, 3, 2],
    [7, 6, 5, 9, 8, 2, 1, 0, 4, 3],
    [8, 7, 6, 5, 9, 3, 2, 1, 0, 4],
    [9, 8, 7, 6, 5, 4, 3, 2, 1, 0],
]
_VP = [
    [0, 1, 2, 3, 4, 5, 6, 7, 8, 9],
    [1, 5, 7, 6, 2, 8, 3, 0, 9, 4],
    [5, 8, 0, 3, 7, 9, 6, 1, 4, 2],
    [8, 9, 1, 6, 0, 4, 3, 5, 2, 7],
    [9, 4, 5, 3, 1, 2, 6, 8, 7, 0],
    [4, 2, 8, 6, 5, 7, 3, 9, 0, 1],
    [2, 7, 9, 3, 8, 0, 6, 4, 1, 5],
    [7, 0, 4, 6, 9, 1, 3, 2, 5, 8],
]
_VINV = [0, 4, 3, 2, 1, 5, 6, 7, 8, 9]


def verhoeff_valid(digits: str) -> bool:
    c = 0
    for i, ch in enumerate(reversed(digits)):
        c = _VD[c][_VP[i % 8][int(ch)]]
    return c == 0


def verhoeff_check_digit(digits: str) -> str:
    """Digit to append so the number passes Verhoeff (used to build synthetic test Aadhaar numbers)."""
    c = 0
    for i, ch in enumerate(reversed(digits)):
        c = _VD[c][_VP[(i + 1) % 8][int(ch)]]
    return str(_VINV[c])


def luhn_valid(digits: str) -> bool:
    total = 0
    for i, ch in enumerate(reversed(digits)):
        d = int(ch)
        if i % 2:
            d = d * 2 - 9 if d > 4 else d * 2
        total += d
    return total % 10 == 0


def _only_years(span: str) -> bool:
    """'2019 2020 2021 2022' in a financial table is a header row, not a card/Aadhaar number."""
    groups = re.findall(r"\d+", span)
    return len(groups) > 1 and all(len(g) == 4 and 1900 <= int(g) <= 2099 for g in groups)


def _checked(token: str, validator: Callable[[str], bool]) -> Callable[[re.Match], str]:
    def replace(m: re.Match) -> str:
        span = m.group(0)
        digits = re.sub(r"\D", "", span)
        return token if validator(digits) and not _only_years(span) else span

    return replace


# Order matters: more specific patterns first. Card and Aadhaar candidates must pass their checksum:
# without it, year rows and number columns in 10-K tables were masked in 4.8% of corpus chunks.
_PII_PATTERNS: list[tuple[re.Pattern[str], str | Callable[[re.Match], str]]] = [
    (re.compile(r"\b(?:sk|gsk|pk|sk-lf|pk-lf)[-_][A-Za-z0-9-_]{16,}\b"), "<SECRET>"),
    (re.compile(r"\bAIza[0-9A-Za-z_-]{30,}\b"), "<SECRET>"),
    (re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+"), "<EMAIL>"),
    # cards are written as one block or in regular groups (4-4-4-4, Amex 4-6-5), never as ragged table columns
    (
        re.compile(r"(?<![\d-])(?:\d{13,16}|\d{4}([ -])\d{4}\1\d{4}\1\d{1,4}|\d{4}([ -])\d{6}\2\d{5})(?![\d-])"),
        _checked("<CARD>", luhn_valid),
    ),
    (re.compile(r"(?<!\d)[2-9]\d{3}[ -]?\d{4}[ -]?\d{4}(?!\d)"), _checked("<AADHAAR>", verhoeff_valid)),
    (re.compile(r"\b[A-Z]{5}\d{4}[A-Z]\b"), "<PAN>"),
    (re.compile(r"(?<![\w+])(?:\+91[ -]?)?[6-9]\d{4}[ -]?\d{5}(?!\d)"), "<PHONE>"),
    # international, e.g. +61 3 9226 9028; 9-15 digits (E.164) so "+100 BPS" or "+15%" never match
    (re.compile(r"\+\d{1,3}(?:[ -]?\d{1,4}){2,5}(?!\d)"), _checked("<PHONE>", lambda d: 9 <= len(d) <= 15)),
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


def detect_injection(text: str, classifier: str | None = None) -> tuple[bool, str]:
    """Regex first (free, instant), then the configured classifier (INJECTION_CLASSIFIER).

    `classifier` overrides the setting (the safety eval compares backends). The classifier fails open: if it errors,
    the question is served and the failure is counted, because the regex still ran and the LLM prompt itself tells
    the model to stay on the documents.
    """
    match = _INJECTION_RE.search(text)
    if match:
        return True, f"matched: {match.group(0)!r}"
    from app.core.config import get_settings
    from app.core.injection import classifier_score
    from app.core.metrics import GUARD_ERRORS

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
    from app.core.config import get_settings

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
