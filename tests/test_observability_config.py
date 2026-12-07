"""Monitoring as code: exemplars on /metrics (roadmap item 11), SLO alert rules (item 10), and that every alert's
runbook link resolves. No network: rules and dashboards are parsed from the provisioning files."""

import json
import re
from pathlib import Path

import pytest
import yaml
from fastapi.testclient import TestClient

from app.api import routes
from app.api.main import create_app
from app.rag.pipeline import RagResult

ROOT = Path(__file__).resolve().parents[1]
GRAFANA = ROOT / "docker" / "grafana"
TRACE = "0123456789abcdef0123456789abcdef"
OPENMETRICS = "application/openmetrics-text; version=1.0.0; charset=utf-8"


def _rules() -> list[dict]:
    rules = []
    for f in sorted((GRAFANA / "provisioning" / "alerting").glob("*.yaml")):
        for group in yaml.safe_load(f.read_text(encoding="utf-8"))["groups"]:
            rules += group["rules"]
    return rules


def _anchor(heading: str) -> str:
    """GitHub's heading slug: lowercase, drop punctuation except '-', spaces -> '-'."""
    return re.sub(r"[^\w\- ]", "", heading.strip().lower()).replace(" ", "-")


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(routes.pipeline, "answer", lambda *a, **k: RagResult(answer="a", trace_id=TRACE, model="m"))
    monkeypatch.setattr(routes, "trace_url", lambda tid: None)
    with TestClient(create_app(), raise_server_exceptions=False) as c:
        yield c


def test_latency_exemplar_carries_the_langfuse_trace_id(client):
    assert client.post("/v1/chat", headers={"X-API-Key": "test-key"}, json={"question": "q"}).status_code == 200
    om = client.get("/metrics", headers={"Accept": OPENMETRICS})
    assert om.headers["content-type"].startswith("application/openmetrics-text")
    chat_buckets = [
        line
        for line in om.text.splitlines()
        if line.startswith("http_request_duration_seconds_bucket") and 'route="/v1/chat"' in line
    ]
    assert any(f'# {{trace_id="{TRACE}"}}' in line for line in chat_buckets)  # the clickable link in Grafana
    plain = client.get("/metrics")  # text format (curl, older scrapers): same series, no exemplars
    assert plain.headers["content-type"].startswith("text/plain") and "trace_id=" not in plain.text


def test_requests_without_a_trace_get_no_exemplar(client):
    om = client.get("/metrics", headers={"Accept": OPENMETRICS})  # /metrics itself has no trace
    lines = [line for line in om.text.splitlines() if 'route="/metrics"' in line and "_bucket" in line]
    assert lines and not any("trace_id" in line for line in lines)


def test_every_alert_links_to_an_existing_runbook_section():
    anchors = {
        _anchor(line[3:])
        for line in (ROOT / "docs" / "runbook.md").read_text(encoding="utf-8").splitlines()
        if line.startswith("## ")
    }
    rules = _rules()
    assert len(rules) == 19
    linked = [r for r in rules if r["annotations"]["runbook"].startswith("docs/runbook.md#")]
    assert len(linked) == 16  # every app rule; the 3 infrastructure rules carry their one-line fix inline
    for rule in linked:
        link = rule["annotations"]["runbook"]
        assert link.split("#", 1)[1] in anchors, f"{rule['title']}: runbook anchor {link} not found"


def test_slo_rules_use_multiwindow_burn_rates_with_a_traffic_floor():
    slo = {r["uid"]: r for r in _rules() if r["labels"].get("slo")}
    assert set(slo) == {
        "rag-slo-availability-fast-burn",
        "rag-slo-availability-slow-burn",
        "rag-slo-latency-fast-burn",
        "rag-slo-latency-slow-burn",
    }
    for uid, rule in slo.items():
        expr = rule["data"][0]["model"]["expr"]
        long_w, short_w, factor = ("1h", "5m", 14.4) if "fast" in uid else ("6h", "30m", 6)
        assert f"[{long_w}]" in expr and f"[{short_w}]" in expr and f"> {factor:g}" in expr
        assert ">= 20" in expr  # a quiet laptop never pages
        threshold = rule["data"][1]["model"]["conditions"][0]["evaluator"]["params"][0]
        assert threshold == factor
        assert ("/ 0.01" in expr) == ("availability" in uid) and ("/ 0.05" in expr) == ("latency" in uid)


def test_grafana_trace_link_escapes_its_own_variable():
    ds = (GRAFANA / "provisioning" / "datasources" / "prometheus.yaml").read_text(encoding="utf-8")
    # Grafana expands $VARS in provisioning files: ${__value.raw} must be written $${__value.raw}.
    assert "$${__value.raw}" in ds and "$LANGFUSE_PROJECT_ID" in ds
    dash = json.loads((GRAFANA / "dashboards" / "rag-service.json").read_text(encoding="utf-8"))
    latency = next(p for p in dash["panels"] if p["title"].startswith("/v1/chat latency"))
    assert any(t.get("exemplar") for t in latency["targets"])


def test_loki_log_lines_link_to_the_same_langfuse_trace():
    loki = yaml.safe_load((GRAFANA / "provisioning" / "datasources" / "loki.yaml").read_text(encoding="utf-8"))
    ds = loki["datasources"][0]
    assert ds["uid"] == "loki" and ds["url"] == "http://loki:3100"
    field = ds["jsonData"]["derivedFields"][0]
    line = json.dumps({"msg": "chat", "trace_id": "0123456789abcdef0123456789abcdef"})  # as JsonFormatter writes it
    assert re.search(field["matcherRegex"], line).group(1) == "0123456789abcdef0123456789abcdef"
    prom = yaml.safe_load((GRAFANA / "provisioning" / "datasources" / "prometheus.yaml").read_text(encoding="utf-8"))
    assert field["url"] == prom["datasources"][0]["jsonData"]["exemplarTraceIdDestinations"][0]["url"]
    dash = json.loads((GRAFANA / "dashboards" / "rag-service.json").read_text(encoding="utf-8"))
    assert any(p.get("datasource", {}).get("uid") == "loki" and p["type"] == "logs" for p in dash["panels"])
