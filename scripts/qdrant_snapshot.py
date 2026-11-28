"""Create a Qdrant snapshot of the serving collection, download it, and record what CI needs to trust it.

  python -m scripts.qdrant_snapshot    # -> data/snapshots/<collection>.snapshot + evals/datasets/qdrant_snapshot.json

The snapshot carries the vectors, so CI and other machines never re-embed the corpus. Publish the file as a GitHub
Release asset (tag in qdrant_snapshot.json); the eval workflow downloads it, checks the sha256 and restores it with
scripts/qdrant_restore.py. Re-run this after every re-index and commit the updated JSON.
"""

import hashlib
import json
import shutil
import urllib.request
from datetime import date
from pathlib import Path

from app.core.config import get_settings
from app.rag.vectorstore import qdrant

META_PATH = Path(__file__).resolve().parents[1] / "evals" / "datasets" / "qdrant_snapshot.json"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main() -> None:
    s = get_settings()
    client = qdrant()
    collection = s.collection_name
    snap = client.create_snapshot(collection, wait=True)
    url = f"{s.qdrant_url.rstrip('/')}/collections/{collection}/snapshots/{snap.name}"
    out_dir = s.data_dir / "snapshots"
    out_dir.mkdir(parents=True, exist_ok=True)
    dest = out_dir / f"{collection}.snapshot"
    req = urllib.request.Request(url, headers={"api-key": s.qdrant_api_key})
    with urllib.request.urlopen(req, timeout=600) as resp, dest.open("wb") as f:
        shutil.copyfileobj(resp, f)
    client.delete_snapshot(collection, snap.name, wait=True)  # keep the server volume small; the file is local now
    info = client.get_collection(collection)
    version = urllib.request.urlopen(urllib.request.Request(s.qdrant_url, headers={"api-key": s.qdrant_api_key}))
    meta = {
        "collection": collection,
        "alias": s.collection,
        "file": dest.name,
        "bytes": dest.stat().st_size,
        "sha256": sha256(dest),
        "points": info.points_count,
        "embedding_model": s.embedding_model,
        "qdrant_version": json.loads(version.read())["version"],
        "created": date.today().isoformat(),
        "release_tag": f"snapshot-{collection}",  # GitHub Release that holds the file
    }
    META_PATH.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(
        f"{dest} {meta['bytes'] / 2**20:.0f} MB, {meta['points']} points, sha256 {meta['sha256'][:12]}… -> {META_PATH}"
    )


if __name__ == "__main__":
    main()
