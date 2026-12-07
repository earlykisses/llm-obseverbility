"""HTTP routes: /v1/chat, /v1/feedback (API key required); /health, /ready, /metrics (unauthenticated, local)."""

import logging
import time

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, Request, Response, status

from app.api import health, trace_owner
from app.api.metrics import RAG_ABSTENTIONS, RAG_ANSWERS, RAG_FEEDBACK, RAG_ROUTES, render
from app.api.ratelimit import limit_ip, limit_key
from app.api.schemas import ChatRequest, ChatResponse, ErrorResponse, FeedbackRequest, Source
from app.api.security import require_api_key
from app.core.observability import init_langfuse, trace_url
from app.core.redis_client import RedisUnavailable
from app.rag import history, online_eval, pipeline

log = logging.getLogger(__name__)
router = APIRouter()

AUTH_ERRORS = {
    401: {"model": ErrorResponse},
    422: {"model": ErrorResponse},
    429: {"model": ErrorResponse},
    503: {"model": ErrorResponse},
}
# Pipeline outcomes that are outages: 503 + Retry-After. Groq quota windows are long; a Qdrant restart is quick.
OUTAGE_RETRY_AFTER_S = {"llm_error": 30, "retrieval_error": 10, "overloaded": 5}


@router.post(
    "/v1/chat", response_model=ChatResponse, responses=AUTH_ERRORS, tags=["rag"], dependencies=[Depends(limit_ip)]
)
def chat(
    body: ChatRequest,
    request: Request,
    response: Response,
    background_tasks: BackgroundTasks,
    key_id: str = Depends(limit_key),
):
    """Answer a question from the indexed filings. Plain `def`: FastAPI runs it in a worker thread, so the
    blocking GPU/Qdrant/LLM/Redis calls never block the event loop.

    Dependencies run in order: per-IP limit, API key, per-key limit. Chat history comes from the request if the
    client sends it, otherwise from Redis by session_id (stateless API). First turns may be served from cache.
    A sample of fresh answers is judged after the response is sent (online evaluation, app/rag/online_eval.py)."""
    started = time.perf_counter()
    request_id = request.state.request_id
    if body.history:
        turns = [m.model_dump() for m in body.history]
    elif body.session_id:
        turns = history.load(key_id, body.session_id)
    else:
        turns = []
    # A client's user_id lives under its key: an API caller can never pose as "eval-bot", "canary" or another key's
    # users, which the eval tools and analytics rely on (security review 2026-12-04).
    user_id = f"key:{key_id}:{body.user_id}" if body.user_id else f"key:{key_id}"
    result = pipeline.answer(
        body.question,
        turns,
        user_id=user_id,
        session_id=body.session_id,
        tags=["api"],
        request_id=request_id,
        use_cache=True,
        history_trusted=not body.history,  # client-sent history is checked by the injection guard
    )
    if body.session_id and result.status in ("ok", "no_context"):
        history.append(key_id, body.session_id, body.question, result.answer)
    response.headers["X-Cache"] = "HIT" if result.cache_hit else ("BYPASS" if turns else "MISS")
    RAG_ANSWERS.labels(result.status).inc()
    if result.status == "no_context":
        RAG_ABSTENTIONS.labels("gate").inc()
    elif result.status == "ok" and result.answer.lstrip().lower().startswith("i don't know"):
        RAG_ABSTENTIONS.labels("model").inc()
    if result.route:
        RAG_ROUTES.labels(result.route, result.model or "none").inc()
    if result.trace_id:
        response.headers["X-Trace-Id"] = result.trace_id
        trace_owner.remember(result.trace_id, key_id)  # only this key may rate the answer (/v1/feedback)
    if retry_after := OUTAGE_RETRY_AFTER_S.get(result.status):  # an outage, not an answer: clients/LBs must see it
        response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
        response.headers["Retry-After"] = str(retry_after)
    log.info("chat", extra={"rag_status": result.status, "key_id": key_id, "trace_id": result.trace_id})
    online_eval.schedule(background_tasks, body.question, result)
    return ChatResponse(
        answer=result.answer,
        status=result.status,
        sources=[
            Source(
                doc_name=h.doc_name, page=h.page + 1, company=h.company, score=round(h.score, 4), snippet=h.text[:300]
            )
            for h in result.sources
        ],
        model=result.model or None,
        cached=result.cache_hit,
        trace_id=result.trace_id,
        trace_url=trace_url(result.trace_id),
        request_id=request_id,
        latency_ms=round((time.perf_counter() - started) * 1000),
    )


@router.post("/v1/feedback", status_code=204, responses=AUTH_ERRORS, tags=["rag"], dependencies=[Depends(limit_ip)])
def feedback(body: FeedbackRequest, key_id: str = Depends(require_api_key)) -> Response:
    """Attach a thumbs up/down to the trace of an earlier answer (Langfuse score `user_feedback`).
    A thumbs-down is a candidate regression test: `python -m evals.feedback queue` collects them for review.
    Only the key that received the answer may rate it, within FEEDBACK_WINDOW_S; any other trace id is a 404 (the
    same answer whether it exists or not, so trace ids can't be probed)."""
    try:
        if trace_owner.owner(body.trace_id) != key_id:
            raise HTTPException(status.HTTP_404_NOT_FOUND, "no answer with this trace id for this API key")
    except RedisUnavailable as exc:
        raise HTTPException(
            status.HTTP_503_SERVICE_UNAVAILABLE, "feedback is unavailable right now", headers={"Retry-After": "5"}
        ) from exc
    RAG_FEEDBACK.labels("up" if body.value else "down").inc()
    init_langfuse().create_score(
        name="user_feedback",
        value=float(body.value),
        data_type="BOOLEAN",
        trace_id=body.trace_id,
        comment=body.comment,
        metadata={"key_id": key_id},
    )
    return Response(status_code=204)


@router.get("/health", tags=["ops"])
def health_check() -> dict:
    """Liveness: the process is up. Never touches dependencies (a slow DB must not restart the pod)."""
    return {"status": "ok"}


@router.get("/ready", tags=["ops"])
def ready(response: Response) -> dict:
    """Readiness: can this instance serve traffic right now? 503 if a critical dependency is down."""
    report = health.readiness()
    if not report["ready"]:
        response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
    return report


@router.get("/metrics", include_in_schema=False)
def metrics(request: Request) -> Response:
    body, content_type = render(request.headers.get("accept"))
    return Response(body, media_type=content_type)
