"""The RAG pipeline. One call to `answer()` = one Langfuse trace:

rag-chat (chain)
├── guardrail        prompt-injection check
├── retrieve         vector search, top score recorded
└── generate-answer  LLM generation (auto-traced: model, tokens, cost, latency, prompt version)

Trace-level scores written here: retrieval_top_score, prompt_injection.
User feedback (from the UI) and LLM-judge scores attach to the same trace later.
"""

import logging
import re
import unicodedata
from dataclasses import dataclass, field

from langfuse import observe, propagate_attributes

from app.core.config import get_settings
from app.core.observability import init_langfuse
from app.core.safety import detect_injection
from app.rag.llm import LLMUnavailableError, complete
from app.rag.prompts import get_rag_prompt
from app.rag.query_understanding import QueryInfo
from app.rag.retrieval import RetrievalResult, retrieve
from app.rag.router import Route, route
from app.rag.vectorstore import Hit

log = logging.getLogger(__name__)
langfuse = init_langfuse()

NO_ANSWER = "I don't know based on the provided documents."
REFUSAL = "I can't help with that request. Please ask a question about the documents."
UNAVAILABLE = "The language model is temporarily unavailable. Please try again in a moment."
_CITE_RE = re.compile(r"【\s*(\d+)[^】]*】")  # gpt-oss cites as 【1】 or 【1†L1-L3】 -> [1]


def clean_answer(text: str) -> str:
    """Normalize model typography: NFKC (narrow/no-break spaces -> ' '), ASCII hyphens, [n] citations."""
    text = unicodedata.normalize("NFKC", text).replace("‐", "-").replace("‑", "-")
    return _CITE_RE.sub(r"[\1]", text).strip()


@dataclass
class RagResult:
    answer: str
    sources: list[Hit] = field(default_factory=list)
    trace_id: str | None = None
    status: str = "ok"  # ok | no_context | blocked | llm_error
    model: str = ""
    used_fallback: bool = False
    route: str = ""  # simple | complex when the router is on


def format_context(hits: list[Hit]) -> str:
    return "\n\n".join(f"[{i}] (source: {h.source})\n{h.text}" for i, h in enumerate(hits, 1))


def build_messages(prompt, question: str, hits: list[Hit], history: list[dict] | None) -> list[dict]:
    """Compiled prompt = [system, user]; recent chat history goes between them."""
    compiled = prompt.compile(context=format_context(hits), question=question)
    turns = get_settings().history_turns * 2
    recent = (
        [
            {"role": m["role"], "content": str(m["content"])}
            for m in (history or [])[-turns:]
            if m.get("role") in ("user", "assistant") and m.get("content")
        ]
        if turns
        else []
    )
    return [*compiled[:-1], *recent, compiled[-1]]


def _score(name: str, value: float, **kwargs) -> None:
    if get_settings().tracing_enabled:
        langfuse.score_current_trace(name=name, value=value, **kwargs)


def _mark(level: str, message: str) -> None:
    if get_settings().tracing_enabled:
        langfuse.update_current_span(level=level, status_message=message[:500])


@observe(name="guardrail", as_type="guardrail")
def _guard(question: str) -> dict:
    flagged, reason = detect_injection(question)
    return {"flagged": flagged, "reason": reason}


@observe(name="retrieve", as_type="retriever")
def _retrieve(question: str) -> RetrievalResult:
    res = retrieve(question)
    if get_settings().tracing_enabled:
        langfuse.update_current_span(
            output=[{"doc": h.doc_name, "page": h.page + 1, "score": round(h.score, 4)} for h in res.hits],
            metadata={
                "k": len(res.hits),
                "gate_score": round(res.gate_score, 4),
                "companies": res.query.companies,
                "years": res.query.years,
                "filter": res.filter_used,
                "timings_ms": res.timings_ms,
            },
        )
    return res


@observe(name="route")
def _route(question: str, info: QueryInfo) -> Route:
    chosen = route(question, info)
    if get_settings().tracing_enabled:
        langfuse.update_current_span(
            output={"tier": chosen.tier, "model": chosen.model},
            metadata={"reasons": chosen.reasons},
        )
    _score("routed_small", float(chosen.tier == "simple"), data_type="BOOLEAN", comment=chosen.reason)
    return chosen


@observe(name="rag-chat", as_type="chain")
def answer(
    question: str,
    history: list[dict] | None = None,
    *,
    user_id: str = "anonymous",
    session_id: str | None = None,
    tags: list[str] | None = None,
    request_id: str | None = None,
) -> RagResult:
    s = get_settings()
    metadata = {"generator_model": s.generator_model, "embedding_model": s.embedding_model}
    if request_id:  # correlates API logs (request_id) with this trace
        metadata["request_id"] = request_id
    with propagate_attributes(
        user_id=user_id,
        session_id=session_id,
        tags=["rag", *(tags or [])],
        trace_name="rag-chat",
        metadata=metadata,
    ):
        trace_id = langfuse.get_current_trace_id()

        guard = _guard(question)
        _score("prompt_injection", float(guard["flagged"]), data_type="BOOLEAN")
        if guard["flagged"]:
            _mark("WARNING", guard["reason"])
            return RagResult(REFUSAL, trace_id=trace_id, status="blocked")

        res = _retrieve(question)
        hits = res.hits
        top = res.gate_score  # unfiltered dense cosine: comparable across retrieval configs
        _score("retrieval_top_score", round(top, 4))
        if top < s.min_relevance:
            # Don't pay for an LLM call that can only hallucinate.
            _mark("WARNING", f"low relevance {top:.3f}")
            return RagResult(NO_ANSWER, sources=hits, trace_id=trace_id, status="no_context")

        prompt = get_rag_prompt()
        messages = build_messages(prompt, question, hits, history)
        chosen = _route(question, res.query) if s.router_enabled else None
        try:
            resp = complete(
                messages,
                name="generate-answer",
                prompt=prompt,
                primary=(chosen.provider, chosen.model) if chosen else None,
            )
        except LLMUnavailableError as exc:
            log.error("All LLM providers failed: %s", exc)
            _mark("ERROR", str(exc))
            return RagResult(UNAVAILABLE, sources=hits, trace_id=trace_id, status="llm_error")

        if resp.used_fallback:
            _mark("WARNING", f"fallback to {resp.provider}/{resp.model}")
        return RagResult(
            answer=clean_answer(resp.text),
            sources=hits,
            trace_id=trace_id,
            model=f"{resp.provider}/{resp.model}",
            used_fallback=resp.used_fallback,
            route=chosen.tier if chosen else "",
        )
