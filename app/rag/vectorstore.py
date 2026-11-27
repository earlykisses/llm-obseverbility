"""Embeddings (local, free: fastembed/ONNX) + Qdrant vector store."""

import uuid
from dataclasses import dataclass
from functools import lru_cache

from fastembed import TextEmbedding
from qdrant_client import QdrantClient, models

from app.core.config import get_settings


@dataclass
class Chunk:
    text: str
    source: str
    chunk_index: int

    @property
    def id(self) -> str:  # deterministic -> re-ingesting the same file overwrites, no duplicates
        return str(uuid.uuid5(uuid.NAMESPACE_URL, f"{self.source}#{self.chunk_index}"))


@dataclass
class Hit:
    text: str
    source: str
    score: float


@lru_cache
def embedder() -> TextEmbedding:
    return TextEmbedding(get_settings().embedding_model)


@lru_cache
def qdrant() -> QdrantClient:
    s = get_settings()
    if s.qdrant_url:
        # Plain HTTP on localhost/compose network; the API key would be sent unencrypted
        # anywhere else, so put TLS in front before exposing Qdrant beyond this machine.
        return QdrantClient(url=s.qdrant_url, api_key=s.qdrant_api_key or None, https=False)
    s.qdrant_path.mkdir(parents=True, exist_ok=True)
    return QdrantClient(path=str(s.qdrant_path))


def embed_passages(texts: list[str]) -> list[list[float]]:
    return [v.tolist() for v in embedder().passage_embed(texts)]


def embed_query(text: str) -> list[float]:
    return next(iter(embedder().query_embed(text))).tolist()


def reset_collection() -> None:
    client, name = qdrant(), get_settings().collection
    if client.collection_exists(name):
        client.delete_collection(name)


def upsert(chunks: list[Chunk], batch_size: int = 64) -> int:
    client, name = qdrant(), get_settings().collection
    for start in range(0, len(chunks), batch_size):
        batch = chunks[start : start + batch_size]
        vectors = embed_passages([c.text for c in batch])
        if not client.collection_exists(name):
            client.create_collection(
                name,
                vectors_config=models.VectorParams(size=len(vectors[0]), distance=models.Distance.COSINE),
            )
        client.upsert(
            name,
            points=[
                models.PointStruct(
                    id=c.id,
                    vector=v,
                    payload={"text": c.text, "source": c.source, "chunk_index": c.chunk_index},
                )
                for c, v in zip(batch, vectors, strict=True)
            ],
        )
    return len(chunks)


def search(query: str, k: int | None = None) -> list[Hit]:
    client, s = qdrant(), get_settings()
    if not client.collection_exists(s.collection):
        return []
    result = client.query_points(s.collection, query=embed_query(query), limit=k or s.top_k)
    return [Hit(text=p.payload["text"], source=p.payload["source"], score=float(p.score)) for p in result.points]
