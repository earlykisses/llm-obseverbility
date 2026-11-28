"""GPU-built index must work with CPU-embedded queries (CI has no GPU). Skipped without CUDA."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")

TEXTS = [
    "Total revenue for fiscal 2022 was $17.6 billion, up 15% year over year.",
    "Purchases of property, plant and equipment (PP&E) | (1,577) | (1,699)",
    "Represent this sentence for searching relevant passages: What was 3M's FY2018 capex?",
]


def test_gpu_fp16_and_cpu_fp32_vectors_agree():
    from sentence_transformers import SentenceTransformer

    from app.core.config import get_settings

    name = get_settings().embedding_model
    gpu = SentenceTransformer(name, device="cuda:0").half().encode(TEXTS, normalize_embeddings=True)
    cpu = SentenceTransformer(name, device="cpu").encode(TEXTS, normalize_embeddings=True)
    cosine = np.sum(gpu.astype(np.float32) * cpu, axis=1)
    assert cosine.min() >= 0.999, cosine
