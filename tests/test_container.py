"""Static guard rails for the API image and compose file (no Docker needed)."""

import re
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
DOCKERFILE = (ROOT / "docker" / "api" / "Dockerfile").read_text(encoding="utf-8")
DOCKERIGNORE = (ROOT / ".dockerignore").read_text(encoding="utf-8").splitlines()
COMPOSE = yaml.safe_load((ROOT / "compose.yaml").read_text(encoding="utf-8"))


def runtime_stage() -> str:
    return DOCKERFILE.split("AS runtime", 1)[1]


def test_image_runs_as_non_root_with_a_healthcheck():
    stage = runtime_stage()
    assert re.search(r"^USER app$", stage, re.M)
    assert "HEALTHCHECK" in stage and "/ready" in stage


def test_image_never_needs_the_internet_or_secrets_at_runtime():
    stage = runtime_stage()
    assert "HF_HUB_OFFLINE=1" in stage  # models are baked in
    copies = re.findall(r"^COPY (?!--from).*$", stage, re.M)
    assert copies and not any(".env" in c for c in copies)
    assert ".env" in DOCKERIGNORE and ".env.*" in DOCKERIGNORE  # never even sent to the Docker daemon


def test_api_service_reserves_gpu0_and_binds_localhost_only():
    api = COMPOSE["services"]["api"]
    device = api["deploy"]["resources"]["reservations"]["devices"][0]
    assert device["driver"] == "nvidia" and device["device_ids"] == ["0"] and "gpu" in device["capabilities"]
    assert "memory" in api["deploy"]["resources"]["limits"]
    for service in COMPOSE["services"].values():
        for port in service.get("ports", []):
            assert str(port).startswith("127.0.0.1:"), f"port exposed beyond localhost: {port}"


def test_api_container_gets_no_secrets_it_does_not_use():
    env = COMPOSE["services"]["api"]["environment"]
    for unused in ("GRAFANA_ADMIN_USER", "GRAFANA_ADMIN_PASSWORD", "GEMINI_API_KEY"):
        assert env[unused] == "", f"{unused} reaches the api container via env_file"


def test_prometheus_lifecycle_endpoints_stay_off():
    assert not any("enable-lifecycle" in arg for arg in COMPOSE["services"]["prometheus"]["command"])


def test_logs_reach_loki_without_the_docker_socket():
    services = COMPOSE["services"]
    assert services["api"]["environment"]["LOG_FILE"] == "/var/log/rag/api.log"
    assert "api_logs:/var/log/rag" in services["api"]["volumes"]
    assert "api_logs:/var/log/rag:ro" in services["alloy"]["volumes"]  # the collector only reads
    for service in services.values():
        assert not any("docker.sock" in str(v) for v in service.get("volumes", [])), "no service gets the Docker API"
    assert "memory" in services["loki"]["deploy"]["resources"]["limits"]
    assert re.search(r"mkdir -p /var/log/rag && chown app:app /var/log/rag", runtime_stage())


def test_api_uses_in_network_addresses():
    env = COMPOSE["services"]["api"]["environment"]
    assert env["QDRANT_URL"] == "http://qdrant:6333" and env["REDIS_URL"].startswith("redis://redis:6379")
    assert env["API_HOST"] == "0.0.0.0"  # inside the container; the host port stays on 127.0.0.1
    deps = COMPOSE["services"]["api"]["depends_on"]
    assert deps["qdrant"]["condition"] == deps["redis"]["condition"] == "service_healthy"
