"""Structured logs (roadmap item 13): JSON lines with service, request id and trace id, written to stdout and, with
LOG_FILE, to a rotated file that Alloy tails into Loki. No question text ever."""

import json
import logging

from app.core import logging_setup


def test_log_file_gets_json_lines_with_the_trace_id(tmp_path):
    path = tmp_path / "api.log"
    logging_setup.setup_logging(json_logs=False, log_file=str(path))  # stdout plain text, the file still JSON
    token = logging_setup.request_id_var.set("req-1")
    try:
        logging.getLogger("app.api.routes").info("chat", extra={"trace_id": "a" * 32, "rag_status": "ok"})
    finally:
        logging_setup.request_id_var.reset(token)
        for handler in logging.getLogger().handlers:
            handler.flush()
    line = json.loads(path.read_text(encoding="utf-8").splitlines()[-1])
    assert line["service"] == "rag-api" and line["level"] == "INFO" and line["msg"] == "chat"
    assert line["request_id"] == "req-1" and line["trace_id"] == "a" * 32 and line["rag_status"] == "ok"
    file_handler = logging.getLogger().handlers[1]
    assert file_handler.maxBytes == logging_setup.LOG_FILE_BYTES and file_handler.backupCount == 3
    logging_setup.setup_logging(json_logs=False)  # back to stdout only for the other tests
    assert len(logging.getLogger().handlers) == 1


def test_unknown_extra_fields_are_dropped():
    record = logging.LogRecord("x", logging.INFO, __file__, 1, "chat", None, None)
    record.question = "What was 3M's revenue?"  # never a known field: question text must not reach the logs
    record.check, record.outcome = "3m_capex", "pass"
    payload = json.loads(logging_setup.JsonFormatter().format(record))
    assert "question" not in payload and payload["check"] == "3m_capex" and payload["outcome"] == "pass"
