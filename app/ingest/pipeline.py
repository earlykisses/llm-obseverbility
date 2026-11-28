"""FinanceBench ingestion: manifest -> parse pages -> chunk -> embed (cuda:0) -> Qdrant -> switch alias.

  python -m app.ingest.financebench                 # first: download questions + PDFs + manifest
  python -m app.ingest.pipeline                     # index into financebench_<model>_<version>, point alias
  python -m app.ingest.pipeline --force             # re-embed every document
  python -m app.ingest.pipeline --no-alias          # build the collection without switching traffic to it

Incremental: a document whose checksum is already indexed is skipped; a changed one is replaced.
Stats go to data/processed/ingest_stats.json and to a Langfuse trace.
"""

import argparse
import json
import logging
import time

from langfuse import observe

from app.core.config import get_settings
from app.core.observability import init_langfuse
from app.ingest.chunking import chunk_page
from app.ingest.financebench import MANIFEST_PATH, PDF_DIR, save_manifest
from app.ingest.pdf_parse import parse_document, parse_many
from app.rag import embeddings
from app.rag.vectorstore import (
    Chunk,
    delete_document,
    document_status,
    ensure_collection,
    point_alias,
    qdrant,
    upsert_chunks,
)

log = logging.getLogger(__name__)
STATS_PATH = get_settings().data_dir / "processed" / "ingest_stats.json"


def header(meta: dict, doc_name: str, page: int) -> str:
    return f"{meta['company']} | {meta['doc_type'].upper()} {meta['doc_period']} | {doc_name} | page {page + 1}"


def build_chunks(doc_name: str, meta: dict, pages: list[str]) -> list[Chunk]:
    s = get_settings()
    payload_meta = {
        "company": meta["company"],
        "doc_type": meta["doc_type"],
        "fiscal_year": meta["doc_period"],
        "gics_sector": meta["gics_sector"],
        "sha256": meta["sha256"],
    }
    chunks: list[Chunk] = []
    for page_no, text in enumerate(pages):
        for i, piece in enumerate(chunk_page(text, embeddings.count_tokens, s.chunk_tokens, s.chunk_overlap_tokens)):
            body = f"{header(meta, doc_name, page_no)}\n{piece}" if s.chunk_header else piece
            chunks.append(Chunk(text=body, doc_name=doc_name, page=page_no, chunk_index=i, meta=payload_meta))
    return chunks


@observe(name="ingest-financebench", capture_input=False)
def ingest(force: bool = False, switch_alias: bool = True, replace_legacy: bool = False) -> dict:
    s = get_settings()
    t_start = time.perf_counter()
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    docs = manifest["documents"]
    collection = s.collection_name

    exists = qdrant().collection_exists(collection)
    status = {
        name: "forced" if force else (document_status(collection, name, meta["sha256"]) if exists else "new")
        for name, meta in docs.items()
    }
    todo = [name for name, st in status.items() if st != "unchanged"]

    # Parse BEFORE loading the embedding model: parse workers and the model compete for RAM.
    t0 = time.perf_counter()
    page_counts = parse_many([(PDF_DIR / f"{n}.pdf", n, docs[n]["sha256"]) for n in todo], s.pdf_parser) if todo else {}
    parse_s = time.perf_counter() - t0
    for name, n_pages in page_counts.items():
        docs[name]["pages"] = n_pages

    ensure_collection(collection, embeddings.dimension())

    t0 = time.perf_counter()
    chunks: list[Chunk] = []
    for name in todo:
        pages = parse_document(PDF_DIR / f"{name}.pdf", name, docs[name]["sha256"], s.pdf_parser)
        chunks += build_chunks(name, docs[name], pages)
    chunk_s = time.perf_counter() - t0

    t0 = time.perf_counter()
    dense = embeddings.embed_passages([c.text for c in chunks]).tolist() if chunks else []
    embed_s = time.perf_counter() - t0
    t0 = time.perf_counter()
    sparse = embeddings.embed_sparse([c.text for c in chunks]) if chunks else []
    sparse_s = time.perf_counter() - t0

    t0 = time.perf_counter()
    for name in todo:
        if status[name] in ("changed", "forced"):
            delete_document(collection, name)
    upsert_chunks(collection, chunks, dense, sparse)
    upsert_s = time.perf_counter() - t0

    previous = None
    if switch_alias:
        is_alias = s.collection in {a.alias_name for a in qdrant().get_aliases().aliases}
        if replace_legacy and not is_alias and qdrant().collection_exists(s.collection):
            qdrant().delete_collection(s.collection)  # a real collection squatting on the alias name
        previous = point_alias(s.collection, collection)
    save_manifest(manifest)

    info = qdrant().get_collection(collection)
    stats = {
        "collection": collection,
        "alias": s.collection if switch_alias else None,
        "alias_previous_target": previous,
        "embedding_model": s.embedding_model,
        "device": embeddings.device(),
        "parser": s.pdf_parser,
        "documents": len(docs),
        "documents_processed": len(todo),
        "documents_skipped": len(docs) - len(todo),
        "pages_processed": sum(page_counts.values()),
        "chunks_processed": len(chunks),
        "points_in_collection": info.points_count,
        "seconds": {
            "parse": round(parse_s, 1),
            "chunk": round(chunk_s, 1),
            "embed_dense": round(embed_s, 1),
            "embed_sparse": round(sparse_s, 1),
            "upsert": round(upsert_s, 1),
            "total": round(time.perf_counter() - t_start, 1),
        },
        "dense_chunks_per_s": round(len(chunks) / embed_s, 1) if embed_s else None,
    }
    STATS_PATH.parent.mkdir(parents=True, exist_ok=True)
    STATS_PATH.write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    return stats


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--force", action="store_true", help="re-embed every document")
    parser.add_argument("--no-alias", action="store_true", help="don't point the serving alias at this collection")
    parser.add_argument(
        "--replace-legacy-collection",
        action="store_true",
        help="delete a real collection that has the alias name (the old sample data) so the alias can take it",
    )
    args = parser.parse_args()
    langfuse = init_langfuse()
    stats = ingest(force=args.force, switch_alias=not args.no_alias, replace_legacy=args.replace_legacy_collection)
    langfuse.flush()
    qdrant().close()
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
