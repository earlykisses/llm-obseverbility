"""python -m app.api  -> serve the API (+ UI at /ui) with uvicorn.

One worker: each worker would load its own copy of the embedding model onto the 6 GB GPU. Blocking work runs
in FastAPI's thread pool, so one worker still serves concurrent requests.
"""

import uvicorn

from app.core.config import get_settings


def main() -> None:
    s = get_settings()
    uvicorn.run(
        "app.api.main:app",
        host=s.api_host,
        port=s.api_port,
        workers=1,
        log_config=None,  # keep our JSON logging; uvicorn's own access log is replaced by the middleware's
        access_log=False,
        proxy_headers=False,
    )


if __name__ == "__main__":
    main()
