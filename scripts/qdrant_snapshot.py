"""Create a Qdrant snapshot of the serving collection and download it (CI restores it in Phase 11).

  python -m scripts.qdrant_snapshot          # -> data/snapshots/<collection>.snapshot

The snapshot carries the vectors, so CI/other machines never have to re-embed the corpus.
"""

import shutil
import urllib.request

from app.core.config import get_settings
from app.rag.vectorstore import qdrant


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
    print(f"{dest} {dest.stat().st_size / 2**20:.0f} MB (points: {client.get_collection(collection).points_count})")


if __name__ == "__main__":
    main()
