"""CI must test what we ship: same Qdrant version, same index, same dependency pins (minus the GPU wheels)."""

import json
import re
from pathlib import Path

import yaml

from app.core.config import Settings
from scripts.lock_ci import GPU_ONLY, runner_pins

ROOT = Path(__file__).resolve().parents[1]
META = json.loads((ROOT / "evals" / "datasets" / "qdrant_snapshot.json").read_text(encoding="utf-8"))


def test_snapshot_matches_the_serving_index():
    s = Settings(_env_file=None)
    assert META["alias"] == s.collection
    assert META["collection"] == s.collection_name  # re-indexed? re-run scripts.qdrant_snapshot and publish it
    assert META["embedding_model"] == s.embedding_model
    assert re.fullmatch(r"[0-9a-f]{64}", META["sha256"]) and META["points"] > 0


def test_ci_qdrant_matches_compose_and_snapshot():
    compose = yaml.safe_load((ROOT / "compose.yaml").read_text(encoding="utf-8"))
    version = compose["services"]["qdrant"]["image"].split(":v")[-1]
    assert version == META["qdrant_version"]  # snapshots are only guaranteed to load on the version that wrote them
    for wf in ("eval.yml", "llm-eval.yml"):
        job = next(
            iter(yaml.safe_load((ROOT / ".github" / "workflows" / wf).read_text(encoding="utf-8"))["jobs"].values())
        )
        assert job["services"]["qdrant"]["image"] == f"qdrant/qdrant:v{version}", wf


def test_ci_lock_is_dev_lock_without_gpu_wheels():
    dev, ci = runner_pins(ROOT / "requirements" / "dev.txt"), runner_pins(ROOT / "requirements" / "ci.txt")
    assert ci["torch"].endswith("+cpu") and not any(GPU_ONLY.match(p) for p in ci)
    assert dev["torch"].split("+")[0] == ci["torch"].split("+")[0]
    drift = {p: (v, ci.get(p)) for p, v in dev.items() if not GPU_ONLY.match(p) and p != "torch" and ci.get(p) != v}
    assert not drift, f"run `python -m scripts.lock_ci`: {drift}"
