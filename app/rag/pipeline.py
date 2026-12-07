"""The RAG pipeline. One call to `answer()` = one Langfuse trace:

rag-chat (chain)
├── guardrail        prompt-injection check (blocked questions are never cached)
├── cache-lookup     first turns only, versioned key; a hit returns here
├── retrieve         company/year filter -> dense search -> reranker
├── route            only when ROUTER_ENABLED
└── generate-answer  LLM generation (auto-traced: model, tokens, cost, latency, prompt version)

Trace-level scores written here: prompt_injection, cache_hit, retrieval_top_score, routed_small.
User feedback (from the UI) and LLM-judge scores attach to the same trace later.
"""

import logging
import re
import time
import unicodedata
from dataclasses import asdict, dataclass, field

from langfuse import observe, propagate_attributes

from app.core.breaker import DependencyUnavailable
from app.core.config import get_settings
from app.core.injection import detect_injection, detect_injection_in_messages
from app.core.metrics import CACHE_REQUESTS, GATE_SCORE, RETRIEVAL_STAGE
from app.core.observability import init_langfuse
from app.rag import cache
from app.rag.llm import LLMOverloadedError, LLMUnavailableError, complete, llm_slot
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
RETRIEVAL_UNAVAILABLE = "Document search is temporarily unavailable. Please try again in a moment."
OVERLOADED = "The service is busy right now. Please try again in a few seconds."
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
    status: str = "ok"  # ok | no_context | blocked | llm_error | retrieval_error | overloaded
    model: str = ""
    used_fallback: bool = False
    route: str = ""  # simple | complex when the router is on
    cache_hit: bool = False
    gate_score: float | None = None  # relevance gate input; evals record it for the accuracy-vs-coverage sweep
    usage: dict | None = None  # tokens + cost_usd of the answer generation (None: no LLM call)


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
def _guard(question: str, untrusted_history: list[dict] | None = None) -> dict:
    """The question, plus any history the client sent. History kept by the server is not re-checked: each of its
    questions passed this guard when it was asked (blocked turns are never stored), and its answers are our own."""
    flagged, reason = detect_injection(question)
    if not flagged and untrusted_history:
        flagged, reason = detect_injection_in_messages(untrusted_history)
    return {"flagged": flagged, "reason": reason, "history_checked": len(untrusted_history or [])}


@observe(name="retrieve", as_type="retriever")
def _retrieve(question: str, history: list[dict] | None = None) -> RetrievalResult:
    res = retrieve(question, history=history)
    for stage, ms in res.timings_ms.items():
        RETRIEVAL_STAGE.labels(stage).observe(ms / 1000)
    GATE_SCORE.observe(res.gate_score)
    if get_settings().tracing_enabled:
        langfuse.update_current_span(
            output=[{"doc": h.doc_name, "page": h.page + 1, "score": round(h.score, 4)} for h in res.hits],
            metadata={
                "k": len(res.hits),
                "gate_score": round(res.gate_score, 4),
                "companies": res.query.companies,
                "years": res.query.years,
                "filter": res.filter_used,
                "carried_over": res.query.carried_over,  # follow-up: company/years taken from an earlier turn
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


def _cache_key(question: str, prompt) -> str | None:
    try:
        version = "fallback" if getattr(prompt, "is_fallback", False) else str(getattr(prompt, "version", "?"))
        return cache.cache_key(question, version)
    except Exception as exc:  # e.g. Qdrant alias lookup failed: just don't cache this request
        log.warning("cache key unavailable: %s", exc)
        return None


@observe(name="cache-lookup")
def _cache_lookup(key: str) -> dict | None:
    hit = cache.get(key)
    if get_settings().tracing_enabled:
        langfuse.update_current_span(output={"hit": bool(hit)}, metadata={"key": key[-12:]})
    return hit


def _cache_store(key: str | None, result: RagResult) -> None:
    if key:
        cache.put(
            key,
            {
                "answer": result.answer,
                "status": result.status,
                "sources": [asdict(h) for h in result.sources],
                "model": result.model,
                "route": result.route,
                "source_trace_id": result.trace_id,  # the trace that actually generated this answer
                "cached_at": int(time.time()),
            },
        )


@observe(name="rag-chat", as_type="chain")
def answer(
    question: str,
    history: list[dict] | None = None,
    *,
    user_id: str = "anonymous",
    session_id: str | None = None,
    tags: list[str] | None = None,
    request_id: str | None = None,
    use_cache: bool = False,
    history_trusted: bool = True,
) -> RagResult:
    """use_cache: the API turns it on for first turns; evals leave it off so every item is really answered.
    history_trusted=False: the history came from the client (not from the server's Redis), so the guard checks it."""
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

        guard = _guard(question, None if history_trusted else history)
        _score("prompt_injection", float(guard["flagged"]), data_type="BOOLEAN")
        if guard["flagged"]:
            _mark("WARNING", guard["reason"])
            return RagResult(REFUSAL, trace_id=trace_id, status="blocked")

        prompt = get_rag_prompt()  # before the cache: its version is part of the cache key
        key = None
        if use_cache and s.cache_enabled and not history:
            key = _cache_key(question, prompt)
            if key and (hit := _cache_lookup(key)):
                _score("cache_hit", 1.0, data_type="BOOLEAN")
                return RagResult(
                    answer=hit["answer"],
                    sources=[Hit(**h) for h in hit["sources"]],
                    trace_id=trace_id,
                    status=hit["status"],
                    model=hit.get("model", ""),
                    route=hit.get("route", ""),
                    cache_hit=True,
                )
            _score("cache_hit", 0.0, data_type="BOOLEAN")
        elif use_cache:
            CACHE_REQUESTS.labels("bypass").inc()  # follow-up turn or cache disabled

        try:
            res = _retrieve(question, history)
        except DependencyUnavailable as exc:  # Qdrant down: an outage, answered as 503 by the API (not a 500)
            log.error("Retrieval unavailable: %s", exc)
            _mark("ERROR", str(exc))
            return RagResult(RETRIEVAL_UNAVAILABLE, trace_id=trace_id, status="retrieval_error")
        hits = res.hits
        top = res.gate_score  # unfiltered dense cosine: comparable across retrieval configs
        _score("retrieval_top_score", round(top, 4))
        if top < s.min_relevance:
            # Don't pay for an LLM call that can only hallucinate.
            _mark("WARNING", f"low relevance {top:.3f}")
            result = RagResult(NO_ANSWER, sources=hits, trace_id=trace_id, status="no_context", gate_score=top)
            _cache_store(key, result)
            return result

        messages = build_messages(prompt, question, hits, history)
        chosen = _route(question, res.query) if s.router_enabled else None
        try:
            with llm_slot():  # bulkhead: shed load with a fast 503 instead of queueing on the provider
                resp = complete(
                    messages,
                    name="generate-answer",
                    prompt=prompt,
                    primary=(chosen.provider, chosen.model) if chosen else None,
                )
        except LLMOverloadedError as exc:
            log.warning("LLM concurrency limit reached: %s", exc)
            _mark("WARNING", str(exc))
            return RagResult(OVERLOADED, sources=hits, trace_id=trace_id, status="overloaded", gate_score=top)
        except LLMUnavailableError as exc:
            log.error("All LLM providers failed: %s", exc)
            _mark("ERROR", str(exc))
            return RagResult(UNAVAILABLE, sources=hits, trace_id=trace_id, status="llm_error", gate_score=top)

        if resp.used_fallback:
            _mark("WARNING", f"fallback to {resp.provider}/{resp.model}")
        result = RagResult(
            answer=clean_answer(resp.text),
            sources=hits,
            trace_id=trace_id,
            model=f"{resp.provider}/{resp.model}",
            used_fallback=resp.used_fallback,
            route=chosen.tier if chosen else "",
            gate_score=top,
            usage=resp.usage,
        )
        if not resp.used_fallback:  # a degraded (fallback) answer is served, but not frozen into the cache
            _cache_store(key, result)
        return result
