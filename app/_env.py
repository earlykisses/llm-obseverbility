"""Process-wide environment defaults. Imported by app/__init__.py, i.e. before ANY app module and before the
libraries those modules import: huggingface_hub reads its settings once, at import time, and qdrant_client
imports it early, so setting these later (e.g. in config.py) silently has no effect. Real env vars win.
"""

import os
from pathlib import Path

CACHE_DIR = Path(__file__).resolve().parents[1] / ".cache"

DEFAULTS = {
    # keep model/dataset caches on the project drive (the system drive is nearly full)
    "HF_HOME": str(CACHE_DIR / "huggingface"),
    "FASTEMBED_CACHE_PATH": str(CACHE_DIR / "fastembed"),
    # Xet downloads stage files in the system temp dir (full C: drive): "not enough space on the disk"
    "HF_HUB_DISABLE_XET": "1",
    "HF_HUB_DISABLE_SYMLINKS_WARNING": "1",  # Windows without Developer Mode: copies instead of symlinks
    "GRADIO_ANALYTICS_ENABLED": "False",  # no usage telemetry from the UI
}

for key, value in DEFAULTS.items():
    os.environ.setdefault(key, value)
