"""FastAPI application: the RAG service. The Gradio UI is mounted at /ui as one client of this API.

python -m app.api            # http://127.0.0.1:8000  (UI: /ui, docs: /docs)
"""

import asyncio
import logging
from contextlib import asynccontextmanager

import gradio as gr
from fastapi import FastAPI, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import RedirectResponse
from starlette.concurrency import run_in_threadpool

from app.api import errors, health
from app.api.metrics import init_series
from app.api.middleware import RequestContextMiddleware
from app.api.ratelimit import LoginRateLimitMiddleware
from app.api.routes import router
from app.core.config import get_settings
from app.core.logging_setup import setup_logging
from app.core.observability import init_langfuse
from app.rag import canary
from app.rag.vectorstore import qdrant

log = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    s = get_settings()
    init_langfuse()
    if s.api_warmup:
        try:
            timings = await run_in_threadpool(health.warmup)
            log.info("warm-up done %s", timings)
        except Exception:
            # Start anyway: /ready reports 503 until dependencies recover, instead of a crash loop.
            log.exception("warm-up failed; serving with /ready = 503 until dependencies recover")
    canary_task = asyncio.create_task(canary.loop()) if s.canary_enabled else None  # golden questions, every 6 h
    yield
    if canary_task:
        canary_task.cancel()
    try:
        init_langfuse().flush()  # don't lose the last traces on shutdown
        qdrant().close()
    except Exception:
        log.exception("shutdown cleanup failed")


def create_app() -> FastAPI:
    s = get_settings()
    setup_logging(json_logs=s.log_json, log_file=s.log_file)
    production = s.app_env == "production"
    app = FastAPI(
        title="FinanceBench RAG API",
        version=s.app_release,
        lifespan=lifespan,
        docs_url=None if production else "/docs",
        redoc_url=None,
        openapi_url=None if production else "/openapi.json",
    )
    errors.install(app)
    init_series()  # every known metric series starts at 0, so first events show up in rate()/alerts
    app.include_router(router)

    @app.get("/", include_in_schema=False)
    def root() -> RedirectResponse:
        return RedirectResponse("/ui")

    if s.cors_origin_list:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=s.cors_origin_list,
            allow_methods=["GET", "POST"],
            allow_headers=["Content-Type", "X-API-Key", "X-Request-ID"],
            expose_headers=["X-Request-ID", "X-Trace-Id"],
        )
    app.add_middleware(LoginRateLimitMiddleware)  # inside the request context, so a 429 carries the request id
    app.add_middleware(RequestContextMiddleware)  # added last = outermost: wraps CORS, routes and /ui

    if not s.ui_password:
        # Fail closed: the UI uses the server's API key, so without a login it would hand the API to anyone.
        log.warning("UI_PASSWORD is not set: the chat UI at /ui is disabled")

        @app.api_route("/ui", methods=["GET", "POST"], include_in_schema=False)
        @app.api_route("/ui/{path:path}", methods=["GET", "POST"], include_in_schema=False)
        def ui_disabled(path: str = "") -> None:
            raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, "the chat UI is disabled: set UI_PASSWORD in .env")

        return app

    from app.ui.gradio_app import build_ui, check_login  # imported late: the UI is an API client, not the API core

    return gr.mount_gradio_app(
        app, build_ui(), path="/ui", auth=check_login, auth_message="FinanceBench RAG: log in with UI_USERNAME"
    )


app = create_app()
