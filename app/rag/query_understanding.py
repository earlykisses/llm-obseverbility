"""Which company and fiscal year is a question about? Rule-based, instant, no LLM call.

Companies come from data/manifest.json (exactly the strings stored in the Qdrant payload), plus aliases.
Measured on the dev split before use (evals/run_retrieval.py): the filter must help recall, not just look smart.
"""

import json
import re
from dataclasses import dataclass, field
from functools import lru_cache

from app.core.config import get_settings

# Extra names people use. Case-sensitive entries are short or ordinary words ("Block", "AES") that would
# otherwise match normal English ("a block of shares").
ALIASES: dict[str, list[str]] = {
    "3M": ["3M", "MMM"],
    "Activision Blizzard": ["Activision Blizzard", "Activision"],
    "AES Corporation": ["AES Corporation", "AES Corp"],
    "American Express": ["American Express", "AmEx"],
    "Amazon": ["Amazon", "AMZN"],
    "AMD": ["Advanced Micro Devices"],
    "Block": ["Block, Inc", "Block Inc", "Square, Inc"],
    "Coca-Cola": ["Coca-Cola", "Coca Cola", "CocaCola"],
    "CVS Health": ["CVS Health", "CVS"],
    "Johnson & Johnson": ["Johnson & Johnson", "Johnson and Johnson", "J&J", "JnJ", "JNJ"],
    "JPMorgan": ["JPMorgan", "JP Morgan", "J.P. Morgan", "JPMorgan Chase", "JPM"],
    "MGM Resorts": ["MGM Resorts", "MGM"],
    "Paypal": ["PayPal", "Paypal"],
    "PepsiCo": ["PepsiCo", "Pepsi"],
    "Ulta Beauty": ["Ulta Beauty", "Ulta"],
}
CASE_SENSITIVE = {"AES", "AMD", "Block", "MGM", "CVS", "MMM", "JNJ", "JnJ", "JPM", "AMZN"}

YEAR_RE = re.compile(r"\b(?:FY\s?'?|fiscal(?: year)?\s+)?((?:19|20)\d{2})\b|\bFY\s?'?(\d{2})\b", re.I)


@dataclass
class QueryInfo:
    companies: list[str] = field(default_factory=list)
    years: list[int] = field(default_factory=list)
    carried_over: bool = False  # company/years inherited from an earlier turn of the conversation


@lru_cache
def _company_patterns() -> list[tuple[str, re.Pattern]]:
    manifest = json.loads((get_settings().data_dir / "manifest.json").read_text(encoding="utf-8"))
    companies = sorted({d["company"] for d in manifest["documents"].values()})
    patterns = []
    for company in companies:
        names = {company, *ALIASES.get(company, [])}
        for name in sorted(names, key=len, reverse=True):
            flags = 0 if name in CASE_SENSITIVE else re.I
            patterns.append((company, re.compile(rf"(?<![\w&]){re.escape(name)}(?![\w&])", flags)))
    return patterns


def analyze(question: str) -> QueryInfo:
    found: list[str] = []
    for company, pattern in _company_patterns():
        if company not in found and pattern.search(question):
            found.append(company)
    years = set()
    for m in YEAR_RE.finditer(question):
        if m.group(1):
            years.add(int(m.group(1)))
        elif m.group(2):
            years.add(2000 + int(m.group(2)))
    return QueryInfo(companies=found, years=sorted(years))


def contextualize(question: str, history: list[dict] | None) -> tuple[str, QueryInfo]:
    """Make a follow-up searchable on its own: (retrieval query, query info).

    A question that names a company stands alone. One that doesn't ("And how did that compare to FY2018?")
    inherits the company of the most recent earlier user turn that named one, plus that turn's years (the
    latest filing then holds both years' figures), and is searched together with that turn's text so the
    embedding and reranker know the topic. The LLM still receives the original question and the history.
    """
    info = analyze(question)
    if info.companies or not history:
        return question, info
    for turn in reversed(history):
        if turn.get("role") != "user":
            continue
        previous = analyze(str(turn.get("content", "")))
        if previous.companies:
            merged = QueryInfo(
                companies=previous.companies,
                years=sorted(set(previous.years) | set(info.years)),
                carried_over=True,
            )
            return f"{turn['content']} {question}", merged
    return question, info
