"""Structured logging: one JSON object per line, with the request id attached automatically.

Never log request bodies (questions can contain PII); the access log carries only metadata.

LOG_FILE (roadmap item 13): the same JSON lines are also written to a rotated file, which Grafana Alloy tails into
Loki (compose: the api_logs volume, mounted read-only into the alloy service). A file instead of the Docker socket:
the collector then needs no access to the Docker API, which would be root on the host.
"""

import json
import logging
import sys
from contextvars import ContextVar
from datetime import UTC, datetime
from logging.handlers import RotatingFileHandler

request_id_var: ContextVar[str | None] = ContextVar("request_id", default=None)

SERVICE = "rag-api"
EXTRA_FIELDS = (
    "method",
    "path",
    "route",
    "status",
    "duration_ms",
    "trace_id",
    "client",
    "key_id",
    "rag_status",
    "check",  # canary question id (a fixed label, never question text)
    "outcome",
)
LOG_FILE_BYTES = 10 * 2**20  # x LOG_FILE_BACKUPS + 1 = at most 40 MB on disk; Loki keeps the history
LOG_FILE_BACKUPS = 3


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload = {
            "ts": datetime.fromtimestamp(record.created, UTC).isoformat(timespec="milliseconds"),
            "level": record.levelname,
            "service": SERVICE,
            "logger": record.name,
            "msg": record.getMessage(),
        }
        if rid := request_id_var.get():
            payload["request_id"] = rid
        for field in EXTRA_FIELDS:
            if hasattr(record, field):
                payload[field] = getattr(record, field)
        if record.exc_info:
            payload["exc"] = self.formatException(record.exc_info)
        return json.dumps(payload, ensure_ascii=False, default=str)


def setup_logging(json_logs: bool = True, level: int = logging.INFO, log_file: str = "") -> None:
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(JsonFormatter() if json_logs else logging.Formatter("%(levelname)s %(name)s %(message)s"))
    handlers: list[logging.Handler] = [handler]
    if log_file:  # always JSON: it is read by a machine (Alloy -> Loki)
        file_handler = RotatingFileHandler(
            log_file, maxBytes=LOG_FILE_BYTES, backupCount=LOG_FILE_BACKUPS, encoding="utf-8", delay=True
        )
        file_handler.setFormatter(JsonFormatter())
        handlers.append(file_handler)
    root = logging.getLogger()
    root.handlers[:] = handlers
    root.setLevel(level)
    for noisy in ("httpx", "httpx2", "httpcore", "urllib3", "uvicorn.access", "pdfminer", "pypdf"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
