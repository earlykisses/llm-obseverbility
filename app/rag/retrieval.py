"""Retrieval: query understanding -> (filtered) dense or hybrid search -> optional cross-encoder rerank.

Each technique is a switch in RetrievalConfig so evals/run_retrieval.py can measure them one at a time on the
dev split without spending LLM tokens. The serving defaults come from settings (chosen from those numbers).
"""

import time
from dataclasses import dataclass, field, replace

from qdrant_client import models

from app.core.config import get_settings
from app.rag import embeddings
from app.rag.query_understanding import QueryInfo, contextualize
from app.rag.vectorstore import Hit, breaker, guarded, qdrant


@dataclass(frozen=True)
class RetrievalConfig:
    hybrid: bool = False  # dense + BM25 fused with reciprocal rank fusion
    company_filter: bool = False  # restrict to the companies named in the question
    year_filter: bool = False  # ...and to filings of the latest fiscal year named (falls back if empty)
    reranker: str = ""  # cross-encoder model name; "" = no reranking
    candidates: int = 30  # how many to fetch before reranking / fusion
    top_k: int = 4  # chunks handed to the LLM
    collection: str = ""  # "" = the serving alias
    # Serving: when the relevance gate will say "I don't know" anyway, skip the filtered search and the
    # reranker (~600 ms of GPU work on off-topic questions). None = always retrieve fully (retrieval evals).
    skip_below_gate: float | None = None

    @classmethod
    def from_settings(cls) -> "RetrievalConfig":
        s = get_settings()
        return cls(
            hybrid=s.retrieval_hybrid,
            company_filter=s.retrieval_company_filter,
            year_filter=s.retrieval_year_filter,
            reranker=s.reranker_model,
            candidates=s.retrieval_candidates,
            top_k=s.top_k,
            skip_below_gate=s.min_relevance,
        )

    def with_top_k(self, k: int) -> "RetrievalConfig":
        return replace(self, top_k=k)


@dataclass
class RetrievalResult:
    hits: list[Hit]
    gate_score: float  # unfiltered dense top-1 cosine: "is this about anything in the corpus at all?"
    query: QueryInfo
    filter_used: str  # none | company | company+year | company (year fallback)
    timings_ms: dict = field(default_factory=dict)


def _filter(info: QueryInfo, cfg: RetrievalConfig, with_year: bool) -> models.Filter | None:
    must = []
    if cfg.company_filter and info.companies:
        must.append(models.FieldCondition(key="company", match=models.MatchAny(any=info.companies)))
        if with_year and cfg.year_filter and info.years:
            must.append(models.FieldCondition(key="fiscal_year", match=models.MatchValue(value=max(info.years))))
    return models.Filter(must=must) if must else None


def _to_hits(points) -> list[Hit]:
    return [
        Hit(
            text=p.payload["text"],
            doc_name=p.payload["doc_name"],
            page=int(p.payload["page"]),
            score=float(p.score),
            company=p.payload.get("company", ""),
        )
        for p in points
    ]


def _search(question, dense, cfg: RetrievalConfig, flt, limit: int) -> list[Hit]:
    client = qdrant()
    collection = cfg.collection or get_settings().collection
    if cfg.hybrid:
        idx, vals = embeddings.embed_sparse_query(question)
        result = client.query_points(
            collection,
            prefetch=[
                models.Prefetch(query=dense, using="dense", limit=cfg.candidates, filter=flt),
                models.Prefetch(
                    query=models.SparseVector(indices=idx, values=vals), using="bm25", limit=cfg.candidates, filter=flt
                ),
            ],
            query=models.FusionQuery(fusion=models.Fusion.RRF),
            limit=limit,
            with_payload=True,
        )
    else:
        result = client.query_points(
            collection, query=dense, using="dense", query_filter=flt, limit=limit, with_payload=True
        )
    return _to_hits(result.points)


def retrieve(question: str, cfg: RetrievalConfig | None = None, history: list[dict] | None = None) -> RetrievalResult:
    """history: earlier turns of the conversation; follow-ups inherit the company/years and topic from them."""
    cfg = cfg or RetrievalConfig.from_settings()
    breaker.check()  # Qdrant known down: fail now (DependencyUnavailable), before spending GPU time on the query
    timings = {}
    t = time.perf_counter()
    query, info = contextualize(question, history)
    dense = embeddings.embed_query(query)
    timings["embed"] = (time.perf_counter() - t) * 1000

    t = time.perf_counter()
    collection = cfg.collection or get_settings().collection
    top = guarded(
        "search", lambda: qdrant().query_points(collection, query=dense, using="dense", limit=1, with_payload=False)
    ).points
    gate_score = float(top[0].score) if top else 0.0
    if cfg.skip_below_gate is not None and gate_score < cfg.skip_below_gate:
        timings["search"] = (time.perf_counter() - t) * 1000
        return RetrievalResult(
            hits=[],
            gate_score=gate_score,
            query=info,
            filter_used="skipped (below relevance gate)",
            timings_ms={k: round(v, 1) for k, v in timings.items()},
        )

    fetch = max(cfg.candidates, cfg.top_k) if cfg.reranker else cfg.top_k
    flt = _filter(info, cfg, with_year=True)
    hits = guarded("search", lambda: _search(query, dense, cfg, flt, fetch))
    used = "none" if flt is None else ("company+year" if len(flt.must) == 2 else "company")
    if not hits and flt is not None and len(flt.must) == 2:  # no filing for that year: keep the company filter only
        flt = _filter(info, cfg, with_year=False)
        hits = guarded("search", lambda: _search(query, dense, cfg, flt, fetch))
        used = "company (year fallback)"
    timings["search"] = (time.perf_counter() - t) * 1000

    if cfg.reranker and hits:
        t = time.perf_counter()
        scores = embeddings.rerank_scores(cfg.reranker, query, [h.text for h in hits])
        for h, s in zip(hits, scores, strict=True):
            h.score = s
        hits.sort(key=lambda h: h.score, reverse=True)
        timings["rerank"] = (time.perf_counter() - t) * 1000

    return RetrievalResult(
        hits=hits[: cfg.top_k],
        gate_score=gate_score,
        query=info,
        filter_used=used,
        timings_ms={k: round(v, 1) for k, v in timings.items()},
    )
