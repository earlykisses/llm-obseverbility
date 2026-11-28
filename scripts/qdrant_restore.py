"""Restore the serving collection from a snapshot file and point the serving alias at it (CI, a new machine).

  python -m scripts.qdrant_restore data/snapshots/<file>.snapshot

Checks the file against evals/datasets/qdrant_snapshot.json first (sha256 + size), so CI never evaluates against a
corrupted or different index, then checks the restored point count.
"""

import argparse
import json
import sys
from pathlib import Path

import httpx

from app.core.config import get_settings
from app.rag.vectorstore import point_alias, qdrant
from scripts.qdrant_snapshot import META_PATH, sha256


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("snapshot", type=Path)
    args = ap.parse_args()
    meta = json.loads(META_PATH.read_text(encoding="utf-8"))
    s = get_settings()

    size, digest = args.snapshot.stat().st_size, sha256(args.snapshot)
    if (size, digest) != (meta["bytes"], meta["sha256"]):
        sys.exit(
            f"snapshot mismatch: {size} B sha256 {digest[:12]}… vs expected {meta['bytes']} B {meta['sha256'][:12]}…"
        )

    headers = {"api-key": s.qdrant_api_key} if s.qdrant_api_key else {}
    with args.snapshot.open("rb") as f:  # httpx streams the file: a 200+ MB snapshot is never loaded into memory
        r = httpx.post(
            f"{s.qdrant_url.rstrip('/')}/collections/{meta['collection']}/snapshots/upload",
            params={"priority": "snapshot", "wait": "true"},
            files={"snapshot": (args.snapshot.name, f, "application/octet-stream")},
            headers=headers,
            timeout=900,
        )
    r.raise_for_status()
    point_alias(meta["alias"], meta["collection"])
    points = qdrant().count(meta["alias"], exact=True).count
    if points != meta["points"]:
        sys.exit(f"restored {points} points, expected {meta['points']}")
    print(f"restored {meta['collection']} ({points} points) behind alias {meta['alias']!r}")


if __name__ == "__main__":
    main()
