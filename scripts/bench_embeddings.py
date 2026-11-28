"""GPU vs CPU embedding benchmark + vector consistency check on real FinanceBench chunks.

  python -m scripts.bench_embeddings [--n-gpu 2000] [--n-cpu 300]

Reports chunks/s on cuda:0 (fp16) and CPU (fp32), single-query latency, and cosine similarity between
GPU and CPU vectors of the same texts (must be >= 0.999 so GPU-built indexes work with CPU queries, e.g. CI).
"""

import argparse
import json
import statistics
import time

import numpy as np
import torch
from sentence_transformers import SentenceTransformer

from app.core.config import get_settings
from app.rag.vectorstore import qdrant


def sample_texts(n: int) -> list[str]:
    points, _ = qdrant().scroll(get_settings().collection, limit=n, with_payload=["text"], with_vectors=False)
    return [p.payload["text"] for p in points]


def throughput(model: SentenceTransformer, texts: list[str], batch: int) -> tuple[float, np.ndarray]:
    model.encode(texts[:batch], batch_size=batch)  # warm-up (CUDA kernels, allocator)
    if model.device.type == "cuda":
        torch.cuda.synchronize()
    t = time.perf_counter()
    vecs = model.encode(texts, batch_size=batch, normalize_embeddings=True, convert_to_numpy=True)
    if model.device.type == "cuda":
        torch.cuda.synchronize()
    return len(texts) / (time.perf_counter() - t), vecs


def query_latency_ms(model: SentenceTransformer, n: int = 30) -> float:
    q = get_settings().query_instruction + "What was the FY2022 operating margin?"
    model.encode(q)
    times = []
    for _ in range(n):
        t = time.perf_counter()
        model.encode(q, normalize_embeddings=True)
        times.append((time.perf_counter() - t) * 1000)
    return statistics.median(times)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-gpu", type=int, default=2000)
    ap.add_argument("--n-cpu", type=int, default=300)
    args = ap.parse_args()
    s = get_settings()
    texts = sample_texts(args.n_gpu)
    result = {"model": s.embedding_model, "chunks_sampled": len(texts)}

    cpu = SentenceTransformer(s.embedding_model, device="cpu")
    cpu_rate, cpu_vecs = throughput(cpu, texts[: args.n_cpu], batch=32)
    result["cpu_fp32_chunks_per_s"] = round(cpu_rate, 1)
    result["cpu_query_ms_p50"] = round(query_latency_ms(cpu), 1)

    if torch.cuda.is_available():
        gpu = SentenceTransformer(s.embedding_model, device=s.embed_device).half()
        gpu_rate, gpu_vecs = throughput(gpu, texts, batch=s.embed_batch_size)
        result["gpu"] = torch.cuda.get_device_name(0)
        result["gpu_fp16_chunks_per_s"] = round(gpu_rate, 1)
        result["gpu_query_ms_p50"] = round(query_latency_ms(gpu), 1)
        result["gpu_speedup_x"] = round(gpu_rate / cpu_rate, 1)
        result["gpu_peak_vram_mb"] = round(torch.cuda.max_memory_allocated() / 2**20)
        cos = np.sum(gpu_vecs[: args.n_cpu] * cpu_vecs, axis=1)  # both normalized -> dot = cosine
        result["gpu_vs_cpu_cosine_min"] = round(float(cos.min()), 5)
        result["gpu_vs_cpu_cosine_mean"] = round(float(cos.mean()), 5)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
