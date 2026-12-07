# syntax=docker/dockerfile:1
# RAG API image: FastAPI + Gradio UI, embeddings and reranker on the GPU (CUDA 13.2 PyTorch; host driver >= 13.2).
#   docker compose build api      docker compose up -d api
# No nvidia/cuda base needed: the cu132 PyTorch wheels ship the CUDA libraries, the host provides the driver
# through Docker's GPU support (deploy.resources.reservations.devices in compose.yaml).

ARG PYTHON_IMAGE=python:3.11-slim-bookworm

# ---------------------------------------------------------------------------- deps: virtualenv with serving deps
FROM ${PYTHON_IMAGE} AS deps
ENV UV_LINK_MODE=copy UV_COMPILE_BYTECODE=1 UV_PYTHON_DOWNLOADS=never
RUN pip install --no-cache-dir uv==0.13.10 && python -m venv /opt/venv
COPY requirements/base.txt /tmp/base.txt
# Serving deps only (requirements/base.txt): no ingestion/dev tooling in the image.
RUN --mount=type=cache,target=/root/.cache/uv \
    uv pip install --python /opt/venv/bin/python -r /tmp/base.txt --torch-backend cu132
# Slimming (Phase 13), each removal checked against what this app loads:
# - triton (~1 GB): only used by torch.compile, which the API never calls; `import torch` does not load it.
# - CUDA libraries that libtorch does not link and single-GPU inference never dlopens: the multi-GPU solver,
#   profiler (nvperf), BLAS shim, FFTW wrapper and static archives (~160 MB). libtorch_cuda's NEEDED list
#   (nccl, nvshmem, cusparseLt, cufft, cufile, cupti, cudnn, cublas, ...) stays: removing those breaks import.
# - pip / setuptools: the runtime never installs packages.
RUN set -eux; sp=/opt/venv/lib/python3.11/site-packages; cu=$sp/nvidia/cu13/lib; \
    rm -rf $sp/triton $sp/triton-*.dist-info $sp/pip $sp/pip-*.dist-info $sp/setuptools $sp/setuptools-*.dist-info \
           $cu/libcusolverMg.so.* $cu/libnvperf_host.so $cu/libnvperf_target.so $cu/libnvblas.so.* \
           $cu/libcufftw.so.* $cu/*.a; \
    /opt/venv/bin/python -c "import torch, sentence_transformers, transformers, fastapi, gradio; print('imports ok', torch.__version__)"

# ---------------------------------------------------------------------------- models: baked in, offline at runtime
FROM deps AS models
ENV HF_HOME=/opt/hf HF_HUB_DISABLE_TELEMETRY=1
ARG EMBEDDING_MODEL=BAAI/bge-base-en-v1.5
ARG RERANKER_MODEL=BAAI/bge-reranker-v2-m3
ARG INJECTION_MODEL=protectai/deberta-v3-base-prompt-injection-v2
# safetensors weights + tokenizer/config only (skip duplicate .bin / onnx exports)
RUN /opt/venv/bin/python -c "\
from huggingface_hub import snapshot_download; \
skip = ['*.bin', '*.onnx', 'onnx/*', '*.h5', '*.msgpack', '*.ot', 'imgs/*']; \
[snapshot_download(m, ignore_patterns=skip) for m in ('${EMBEDDING_MODEL}', '${RERANKER_MODEL}', '${INJECTION_MODEL}')]"
# Store the weights in fp16 (~2.6 GB -> ~1.3 GB). The API runs both models in fp16 on the GPU anyway, and casting
# here is the same rounding as casting at load time (fingerprint check in docs/results.md, Phase 13).
# app/rag/embeddings.py casts back to fp32 on the CPU fallback.
RUN /opt/venv/bin/python - <<'EOF'
import glob, os
from safetensors.torch import load_file, save_file
for path in glob.glob("/opt/hf/hub/models--*/snapshots/*/*.safetensors"):
    real = os.path.realpath(path)
    tensors = {k: (v.half() if v.is_floating_point() else v) for k, v in load_file(real).items()}
    save_file(tensors, real, metadata={"format": "pt"})
    print(f"fp16: {path.split('/models--')[1].split('/')[0]} {os.path.getsize(real) / 2**20:.0f} MB")
EOF

# ---------------------------------------------------------------------------- runtime
FROM ${PYTHON_IMAGE} AS runtime
ARG APP_RELEASE=dev
ENV PATH=/opt/venv/bin:$PATH \
    PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 \
    HF_HOME=/opt/hf HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 \
    FASTEMBED_CACHE_PATH=/tmp/fastembed GRADIO_TEMP_DIR=/tmp/gradio GRADIO_ANALYTICS_ENABLED=False \
    RAG_DATA_DIR=/app/data API_HOST=0.0.0.0 API_PORT=8000 APP_RELEASE=${APP_RELEASE}
RUN useradd --system --uid 10001 --create-home --home-dir /home/app app
COPY --from=deps /opt/venv /opt/venv
COPY --from=models --chown=app:app /opt/hf /opt/hf
WORKDIR /app
# Only what the API needs at runtime: code + the corpus manifest (company list for query understanding).
COPY --chown=app:app app/ /app/app/
COPY --chown=app:app data/manifest.json /app/data/manifest.json
# LOG_FILE target (roadmap item 13). A named volume mounted here starts with this owner, so the non-root user can write.
RUN mkdir -p /var/log/rag && chown app:app /var/log/rag
USER app
EXPOSE 8000
# Healthy = ready to serve (models loaded on the GPU, Qdrant reachable). First start takes ~1-2 min.
HEALTHCHECK --interval=15s --timeout=5s --start-period=180s --retries=4 \
  CMD python -c "import sys, urllib.request; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/ready', timeout=4).status == 200 else 1)"
CMD ["python", "-m", "app.api"]
