"""Answer every POOL question once so the load test's popular questions are served from the cache.

  python -m loadtest.prewarm [--host http://127.0.0.1:8000]

Spaced out to respect the Groq free tier (8K tokens/min). Answers that came from a fallback model are not cached
by design, so the script reports them; re-run it once the primary model has quota again.
"""

import argparse
import time

import httpx

from loadtest.locustfile import POOL, api_key


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="http://127.0.0.1:8000")
    ap.add_argument("--pause", type=float, default=15.0, help="seconds between uncached questions")
    args = ap.parse_args()
    client = httpx.Client(base_url=args.host, headers={"X-API-Key": api_key()}, timeout=120)
    for q in POOL:
        r = client.post("/v1/chat", json={"question": q})
        body = r.json()
        cache = r.headers.get("X-Cache")
        print(f"{cache:6} HTTP {r.status_code} {body.get('status'):10} {body.get('model') or '-':28} {q}")
        if cache != "HIT":
            time.sleep(args.pause)
    misses = [q for q in POOL if client.post("/v1/chat", json={"question": q}).headers.get("X-Cache") != "HIT"]
    print(f"cached now: {len(POOL) - len(misses)}/{len(POOL)}" + (f" | not cached: {misses}" if misses else ""))


if __name__ == "__main__":
    main()
