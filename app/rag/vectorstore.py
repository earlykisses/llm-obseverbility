"""Qdrant access: versioned collections behind an alias, incremental per-document updates, search.

Physical collection: financebench_<model>_<version> (dense "dense" + sparse "bm25" vectors).
The app always searches the alias (settings.collection = "docs"); ingestion switches the alias atomically,
so a re-index into a new version goes live with no downtime and can be rolled back by pointing it back.
"""

import uuid
import warnings
from dataclasses import dataclass, field
from functools import lru_cache
from urllib.parse import urlparse

import httpx
from qdrant_client import QdrantClient, models
from qdrant_client.http.exceptions import ResponseHandlingException

from app.core.breaker import Breaker, DependencyUnavailable
from app.core.config import get_settings
from app.core.metrics import QDRANT_ERRORS
from app.rag.embeddings import embed_query

LOCAL_HOSTS = {"127.0.0.1", "localhost", "qdrant"}  # laptop + compose network: plain HTTP is acceptable
KEYWORD_FIELDS = ("doc_name", "company", "doc_type", "sha256")
INTEGER_FIELDS = ("fiscal_year", "page")


@dataclass
class Chunk:
    text: str
    doc_name: str
    page: int  # 0-based, as in FinanceBench evidence_page_num
    chunk_index: int
    meta: dict = field(default_factory=dict)  # company, doc_type, fiscal_year, gics_sector, sha256

    @property
    def id(self) -> str:  # deterministic: re-ingesting a document overwrites its points
        return str(uuid.uuid5(uuid.NAMESPACE_URL, f"{self.doc_name}#{self.page}#{self.chunk_index}"))


@dataclass
class Hit:
    text: str
    doc_name: str
    page: int
    score: float
    company: str = ""

    @property
    def source(self) -> str:
        return f"{self.doc_name} p.{self.page + 1}"  # humans count pages from 1


@lru_cache
def qdrant() -> QdrantClient:
    s = get_settings()
    if s.qdrant_url:
        # Plain HTTP on localhost/compose network; the API key would be sent unencrypted
        # anywhere else, so put TLS in front before exposing Qdrant beyond this machine.
        host = urlparse(s.qdrant_url).hostname
        if host in LOCAL_HOSTS:
            warnings.filterwarnings("ignore", message="Api key is used with an insecure connection")
        return QdrantClient(url=s.qdrant_url, api_key=s.qdrant_api_key or None, https=False, timeout=s.qdrant_timeout_s)
    s.qdrant_path.mkdir(parents=True, exist_ok=True)
    return QdrantClient(path=str(s.qdrant_path))


# Serving path only (retrieval, readiness, cache versioning): a stopped Qdrant fails fast instead of every request
# waiting out DNS + timeouts. Ingestion and evals call qdrant() directly and see the real errors.
TRANSPORT_ERRORS = (ResponseHandlingException, httpx.TransportError, ConnectionError, TimeoutError)
breaker = Breaker("qdrant", probe=lambda: qdrant().get_collections())


def guarded(op: str, fn):
    """Run a Qdrant call behind the breaker: DependencyUnavailable instantly while Qdrant is known to be down."""
    breaker.check()
    try:
        return fn()
    except TRANSPORT_ERRORS as exc:
        QDRANT_ERRORS.labels(op).inc()
        breaker.trip(op, exc)
        raise DependencyUnavailable(f"qdrant unavailable: {type(exc).__name__}") from exc


def ensure_collection(name: str, dim: int) -> None:
    client = qdrant()
    if client.collection_exists(name):
        return
    client.create_collection(
        name,
        vectors_config={"dense": models.VectorParams(size=dim, distance=models.Distance.COSINE)},
        sparse_vectors_config={"bm25": models.SparseVectorParams(modifier=models.Modifier.IDF)},
    )
    for f in KEYWORD_FIELDS:
        client.create_payload_index(name, f, models.PayloadSchemaType.KEYWORD)
    for f in INTEGER_FIELDS:
        client.create_payload_index(name, f, models.PayloadSchemaType.INTEGER)


def _match(**conds) -> models.Filter:
    return models.Filter(
        must=[models.FieldCondition(key=k, match=models.MatchValue(value=v)) for k, v in conds.items()]
    )


def document_status(collection: str, doc_name: str, sha256: str) -> str:
    """'unchanged' (same checksum indexed), 'changed' (older version indexed) or 'new'."""
    client = qdrant()
    if client.count(collection, count_filter=_match(doc_name=doc_name, sha256=sha256), exact=True).count:
        return "unchanged"
    return "changed" if client.count(collection, count_filter=_match(doc_name=doc_name), exact=True).count else "new"


def delete_document(collection: str, doc_name: str) -> None:
    qdrant().delete(collection, points_selector=models.FilterSelector(filter=_match(doc_name=doc_name)), wait=True)


def upsert_chunks(
    collection: str,
    chunks: list[Chunk],
    dense: list[list[float]],
    sparse: list[tuple[list[int], list[float]]],
    batch_size: int = 256,
) -> None:
    client = qdrant()
    for start in range(0, len(chunks), batch_size):
        end = start + batch_size
        points = [
            models.PointStruct(
                id=c.id,
                vector={"dense": d, "bm25": models.SparseVector(indices=sp[0], values=sp[1])},
                payload={
                    "text": c.text,
                    "doc_name": c.doc_name,
                    "page": c.page,
                    "chunk_index": c.chunk_index,
                    **c.meta,
                },
            )
            for c, d, sp in zip(chunks[start:end], dense[start:end], sparse[start:end], strict=True)
        ]
        client.upsert(collection, points=points, wait=True)


def point_alias(alias: str, collection: str) -> str | None:
    """Atomically point `alias` at `collection`. Returns the collection it pointed to before."""
    client = qdrant()
    existing = {a.alias_name: a.collection_name for a in client.get_aliases().aliases}
    if alias not in existing and client.collection_exists(alias):
        raise RuntimeError(
            f"A real collection named {alias!r} exists, so it can't become an alias. "
            f"Re-run with --replace-legacy-collection to delete it (it holds the old sample data)."
        )
    ops: list = []
    if alias in existing:
        ops.append(models.DeleteAliasOperation(delete_alias=models.DeleteAlias(alias_name=alias)))
    ops.append(
        models.CreateAliasOperation(create_alias=models.CreateAlias(collection_name=collection, alias_name=alias))
    )
    client.update_collection_aliases(change_aliases_operations=ops)
    return existing.get(alias)


def search(query: str, k: int | None = None) -> list[Hit]:
    s = get_settings()
    client = qdrant()
    if not client.collection_exists(s.collection):  # resolves aliases too
        return []
    result = client.query_points(
        s.collection, query=embed_query(query), using="dense", limit=k or s.top_k, with_payload=True
    )
    return [
        Hit(
            text=p.payload["text"],
            doc_name=p.payload["doc_name"],
            page=int(p.payload["page"]),
            score=float(p.score),
            company=p.payload.get("company", ""),
        )
        for p in result.points
    ]
