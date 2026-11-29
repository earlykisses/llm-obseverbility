"""Dense + sparse embeddings.

Dense: sentence-transformers (BAAI/bge-base-en-v1.5) on cuda:0 in fp16, CPU fp32 fallback.
The SAME model and library embed passages (ingestion) and queries (serving), so vectors are compatible;
tests/test_embeddings.py checks GPU vs CPU vectors agree (cosine >= 0.999).
Sparse: BM25 via fastembed (CPU; it is word counting, a GPU would not help). Used for hybrid search in Phase 5.
"""

import logging
from functools import lru_cache

import numpy as np

from app.core.config import CACHE_DIR, get_settings

log = logging.getLogger(__name__)
SPARSE_MODEL = "Qdrant/bm25"


@lru_cache
def device() -> str:
    import torch

    wanted = get_settings().embed_device
    if wanted.startswith("cuda") and not torch.cuda.is_available():
        log.warning("CUDA not available: embeddings run on CPU (slower, same vectors)")
        return "cpu"
    return wanted


@lru_cache
def dense_model():
    from sentence_transformers import SentenceTransformer

    dev = device()
    model = SentenceTransformer(get_settings().embedding_model, device=dev)
    if dev.startswith("cuda"):
        model.half()  # fp16: ~2x throughput and half the VRAM on the RTX 4050
    else:
        model.float()  # the API image stores fp16 weights and transformers 5 keeps the stored dtype; CPU needs fp32
    return model


def dimension() -> int:
    return dense_model().get_embedding_dimension()


def count_tokens(texts: list[str]) -> list[int]:
    """Token counts with the embedding model's own tokenizer (what actually limits a chunk)."""
    if not texts:
        return []
    ids = dense_model().tokenizer(texts, add_special_tokens=False, verbose=False)["input_ids"]
    return [len(x) for x in ids]


def embed_passages(texts: list[str], batch_size: int | None = None) -> np.ndarray:
    return (
        dense_model()
        .encode(
            texts,
            batch_size=batch_size or get_settings().embed_batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=len(texts) >= 2000,
        )
        .astype(np.float32)
    )


def embed_query(text: str) -> list[float]:
    vec = dense_model().encode(
        get_settings().query_instruction + text, normalize_embeddings=True, convert_to_numpy=True
    )
    return vec.astype(np.float32).tolist()


@lru_cache
def sparse_model():
    from fastembed import SparseTextEmbedding

    return SparseTextEmbedding(SPARSE_MODEL, cache_dir=str(CACHE_DIR / "fastembed"))


def embed_sparse(texts: list[str]) -> list[tuple[list[int], list[float]]]:
    return [(e.indices.tolist(), e.values.tolist()) for e in sparse_model().embed(texts, batch_size=256)]


def embed_sparse_query(text: str) -> tuple[list[int], list[float]]:
    e = next(iter(sparse_model().query_embed(text)))
    return e.indices.tolist(), e.values.tolist()


@lru_cache
def reranker(model_name: str):
    """Cross-encoder on the same device as the embeddings (fp16 on CUDA)."""
    import torch
    from sentence_transformers import CrossEncoder

    dev = device()
    # explicit both ways: the API image stores fp16 weights, and CPU inference must run in fp32
    kwargs = {"torch_dtype": torch.float16 if dev.startswith("cuda") else torch.float32}
    return CrossEncoder(model_name, device=dev, max_length=512, model_kwargs=kwargs)


def rerank_scores(model_name: str, question: str, passages: list[str]) -> list[float]:
    if not passages:
        return []
    scores = reranker(model_name).predict([(question, p) for p in passages], batch_size=32, show_progress_bar=False)
    return [float(s) for s in scores]
