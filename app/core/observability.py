"""Single place where the Langfuse client is configured.

Call `init_langfuse()` before any traced code runs. `@observe`, `langfuse.openai` and
`get_client()` all reuse this instance, so masking/environment/release apply everywhere.
"""

import logging

from langfuse import Langfuse

from app.core.config import get_settings
from app.core.safety import mask_pii

log = logging.getLogger(__name__)
_client: Langfuse | None = None


def init_langfuse() -> Langfuse:
    global _client
    if _client is None:
        s = get_settings()
        if not s.tracing_enabled:
            log.warning("Langfuse keys not set: tracing is disabled (app still works).")
        _client = Langfuse(
            public_key=s.langfuse_public_key or None,
            secret_key=s.langfuse_secret_key or None,
            base_url=s.langfuse_base_url,
            environment=s.app_env,
            release=s.app_release,
            tracing_enabled=s.tracing_enabled,
            mask=mask_pii,
        )
    return _client


def trace_url(trace_id: str | None) -> str | None:
    if not trace_id or not get_settings().tracing_enabled:
        return None
    try:
        return init_langfuse().get_trace_url(trace_id=trace_id)
    except Exception:  # URL is a convenience; never break the request for it
        return None
