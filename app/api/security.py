"""API-key auth for /v1/*. Fails closed: with no keys configured the API answers 503, never runs open."""

import hashlib
import hmac

from fastapi import HTTPException, Security, status
from fastapi.security import APIKeyHeader

from app.core.config import get_settings

api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False, description="API key from API_KEYS")


def key_fingerprint(key: str) -> str:
    """Short, non-reversible id for logs/analytics (never log the key itself)."""
    return hashlib.sha256(key.encode()).hexdigest()[:8]


def require_api_key(key: str | None = Security(api_key_header)) -> str:
    keys = get_settings().api_key_list
    if not keys:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, "API keys are not configured on the server")
    if not key or not any(hmac.compare_digest(key.encode(), k.encode()) for k in keys):  # constant-time
        raise HTTPException(
            status.HTTP_401_UNAUTHORIZED, "missing or invalid API key", headers={"WWW-Authenticate": "ApiKey"}
        )
    return key_fingerprint(key)
