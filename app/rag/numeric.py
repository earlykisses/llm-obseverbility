"""Numbers in answers: parse them (unit and scale aware) and compare them with a reference within a tolerance.

Shared by the offline `numeric_match` evaluator (evals/evaluators.py) and the golden-question canary
(app/rag/canary.py), so both judge "the same number" the same way. Pure functions, no LLM.
"""

import re
import unicodedata

CITATION_RE = re.compile(r"\[\d+\]")
NUMBER_RE = re.compile(
    r"(?P<neg>-|\()?(?P<cur>\$)?\s?(?P<num>\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?)\s*"
    r"(?P<unit>%|percent|billion|bn|million|mn|thousand)?",
    re.I,
)
SCALES = {"billion": 1e9, "bn": 1e9, "million": 1e6, "mn": 1e6, "thousand": 1e3}
# A reference "1577.00" (USD millions) must match "$1.577 billion"; "15.6%" must match "0.156".
EQUIVALENT_FACTORS = [10.0**k for k in range(-9, 10, 3)] + [100.0, 0.01]


def normalize_text(text: str) -> str:
    return unicodedata.normalize("NFKC", text or "").replace("‐", "-").replace("‑", "-")


def parse_numbers(text: str) -> list[float]:
    """Numbers with scale applied. Citation markers ([4]) and bare years (2019) are not values:
    with scale-tolerant matching they would otherwise "match" references like 4 or 2.019."""
    values = []
    for m in NUMBER_RE.finditer(CITATION_RE.sub(" ", normalize_text(text))):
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
