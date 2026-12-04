"""Request context middleware (pure ASGI, so it also wraps the mounted Gradio app and streaming responses).

Per request: accept or create an X-Request-ID, echo it on the response, time the request, record Prometheus
metrics by route template (latency with the Langfuse trace id as an exemplar), and write one JSON access-log line
(metadata only, no bodies).
"""

import logging
import re
import time
import uuid

from starlette.datastructures import MutableHeaders
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from app.api.metrics import HTTP_IN_PROGRESS, HTTP_LATENCY, HTTP_REQUESTS
from app.core.logging_setup import request_id_var

log = logging.getLogger("app.access")
REQUEST_ID_RE = re.compile(r"^[A-Za-z0-9._-]{1,64}$")  # client-supplied ids are accepted only if they look sane
QUIET_PATHS = ("/health", "/ready", "/metrics")  # polled constantly: debug level, not info


def _route_template(scope: Scope) -> str:
    # The mounted Gradio app has its own routes ("/assets/{path:path}", ...): count all of it as one "/ui".
    if scope.get("path", "").startswith("/ui"):
        return "/ui"
    path = getattr(scope.get("route"), "path", None)
    return path or "unmatched"


class RequestContextMiddleware:
    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        headers = {k.decode("latin-1").lower(): v.decode("latin-1") for k, v in scope.get("headers", [])}
        supplied = headers.get("x-request-id", "")
        request_id = supplied if REQUEST_ID_RE.match(supplied) else uuid.uuid4().hex
        scope.setdefault("state", {})["request_id"] = request_id  # readable as request.state.request_id
        token = request_id_var.set(request_id)

        status, trace_id = 500, None
        start = time.perf_counter()

        async def send_wrapper(message: Message) -> None:
            nonlocal status, trace_id
            if message["type"] == "http.response.start":
                status = message["status"]
                response_headers = MutableHeaders(scope=message)
                response_headers["X-Request-ID"] = request_id
                trace_id = response_headers.get("X-Trace-Id")
            await send(message)

        HTTP_IN_PROGRESS.inc()
        try:
            await self.app(scope, receive, send_wrapper)
        finally:
            HTTP_IN_PROGRESS.dec()
            duration = time.perf_counter() - start
            route = _route_template(scope)
            method = scope.get("method", "")
            HTTP_REQUESTS.labels(method, route, str(status)).inc()
            # Exemplar: a slow dot on the Grafana latency panel links to this request's Langfuse trace (roadmap item
            # 11). It is not a label, so it adds no series: Prometheus keeps a small ring buffer of them.
            exemplar = {"trace_id": trace_id} if trace_id and REQUEST_ID_RE.match(trace_id) else None
            HTTP_LATENCY.labels(method, route).observe(duration, exemplar=exemplar)
            path = scope.get("path", "")
            level = logging.DEBUG if path in QUIET_PATHS or (route == "/ui" and status < 400) else logging.INFO
            log.log(
                level,
                "request",
                extra={
                    "method": method,
                    "path": path,
                    "route": route,
                    "status": status,
                    "duration_ms": round(duration * 1000, 1),
                    "trace_id": trace_id,
                    "client": (scope.get("client") or ("", 0))[0],
                },
            )
            request_id_var.reset(token)
