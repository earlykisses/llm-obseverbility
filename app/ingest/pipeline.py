"""Load documents -> chunk -> embed -> store in Qdrant.

Usage:  python -m app.ingest.pipeline            (add/update docs from data/docs)
        python -m app.ingest.pipeline --reset    (wipe the collection first)
        python -m app.ingest.pipeline --dir path/to/docs
Targets the Qdrant server from docker compose (QDRANT_URL). Without QDRANT_URL it falls back to
embedded local Qdrant, which only one process can open at a time.
"""

import argparse
import logging
from pathlib import Path

from langfuse import observe

from app.core.config import get_settings
from app.core.observability import init_langfuse
from app.ingest.chunking import chunk_text
from app.ingest.loaders import SUPPORTED, read_file
from app.rag.vectorstore import Chunk, qdrant, reset_collection, upsert

log = logging.getLogger(__name__)


@observe(name="ingest-documents")
def ingest(docs_dir: Path, reset: bool = False) -> dict:
    s = get_settings()
    if reset:
        reset_collection()
    files = sorted(p for p in docs_dir.rglob("*") if p.suffix.lower() in SUPPORTED)
    chunks: list[Chunk] = []
    for path in files:
        source = path.relative_to(docs_dir).as_posix()
        for i, text in enumerate(chunk_text(read_file(path), s.chunk_size, s.chunk_overlap)):
            chunks.append(Chunk(text=text, source=source, chunk_index=i))
    count = upsert(chunks) if chunks else 0
    return {"files": len(files), "chunks": count, "collection": s.collection}


def main() -> None:
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dir", type=Path, default=get_settings().docs_dir)
    parser.add_argument("--reset", action="store_true")
    args = parser.parse_args()
    langfuse = init_langfuse()
    stats = ingest(args.dir, reset=args.reset)
    langfuse.flush()
    qdrant().close()
    print(f"Ingested {stats['chunks']} chunks from {stats['files']} files into '{stats['collection']}'.")


if __name__ == "__main__":
    main()
