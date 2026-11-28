"""Model router: plain lookups go to the small model, anything needing reasoning to the big one.

Rules, not an LLM call: instant, free, deterministic and explainable (every decision carries its reasons and is
recorded on the trace). Fail-safe direction: when in doubt, route to the big model.

Why it matters here:
- cost: gpt-oss-20b costs half of gpt-oss-120b per token on Groq;
- capacity: each Groq model has its own daily token pool, so routed traffic stretches the free-tier quota.
Whether accuracy holds is measured by the dev A/B experiment (docs/results.md), not assumed.
"""

import re
from dataclasses import dataclass, field

from app.core.config import get_settings
from app.rag.query_understanding import QueryInfo

CALCULATION = re.compile(
    r"%|\b(ratio|margin|growth|grow|cagr|rate|turnover|average|avg|percent(age)?|yoy|year[- ]over[- ]year|"
    r"calculat\w*|compute\w*|derive\w*|per share|multiple|times|change[ds]?|increase[ds]?|decrease[ds]?|"
    r"difference|delta|net of|excluding|adjusted|dso|dpo|dio|roa|roe|roic|ebitda|leverage|coverage|"
    r"conversion|intensity|intensive|liquidity|solvency)\b",
    re.I,
)
COMPARISON = re.compile(r"\b(compare[ds]?|comparison|versus|vs\.?|relative to|than|between|trend|historically)\b", re.I)
JUDGMENT = re.compile(
    r"\b(why|explain|assess|evaluate|is it|is \w+ a|does \w+ have|should|healthy|consistent|improving|"
    r"deteriorat\w*|risk[sy]?|drivers?|reasons?|primary|mainly|outlook|guidance|expect\w*|implications?)\b",
    re.I,
)
LONG_QUESTION_WORDS = 40


@dataclass
class Route:
    tier: str  # "simple" | "complex"
    provider: str
    model: str
    reasons: list[str] = field(default_factory=list)

    @property
    def reason(self) -> str:
        return ", ".join(self.reasons) or "plain lookup"


def signals(question: str, info: QueryInfo) -> list[str]:
    found = []
    if m := CALCULATION.search(question):
        found.append(f"calculation:{m.group(0).lower()}")
    if m := COMPARISON.search(question):
        found.append(f"comparison:{m.group(0).lower()}")
    if m := JUDGMENT.search(question):
        found.append(f"judgment:{m.group(0).lower()}")
    if len(info.years) > 1:
        found.append(f"multi-year:{len(info.years)}")
    if len(info.companies) > 1:
        found.append(f"multi-company:{len(info.companies)}")
    if len(question.split()) > LONG_QUESTION_WORDS:
        found.append("long-question")
    return found


def route(question: str, info: QueryInfo) -> Route:
    s = get_settings()
    found = signals(question, info)
    if found:
        return Route("complex", s.generator_provider, s.generator_model, found)
    return Route("simple", s.router_simple_provider, s.router_simple_model, [])
