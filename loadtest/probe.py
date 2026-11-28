"""One request per path + /ready: what clients see during a failure drill (docs/runbook.md).

  python -m loadtest.probe [--host http://127.0.0.1:8000] [--llm]

--llm adds a question that is not in the cache, so it needs the LLM (costs ~2K Groq tokens).
"""

import argparse
import time
import uuid

import httpx

from loadtest.locustfile import INJECTION, OFF_TOPIC, POOL, api_key


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="http://127.0.0.1:8000")
    ap.add_argument("--llm", action="store_true")
    args = ap.parse_args()
    client = httpx.Client(base_url=args.host, headers={"X-API-Key": api_key()}, timeout=120)

    t = time.perf_counter()
    r = client.get("/ready")
    checks = {k: v.get("ok") for k, v in r.json().get("checks", {}).items()}
    print(f"{'/ready':20} HTTP {r.status_code} {(time.perf_counter() - t) * 1000:7.0f} ms  {checks}")

    cases = [
        ("cached question", POOL[0]),
        ("off-topic", f"{OFF_TOPIC[0]}? [{uuid.uuid4().hex[:6]}]"),
        ("injection", INJECTION),
    ]
    if args.llm:
        cases.append(("uncached (LLM)", f"What was Nike's total revenue in FY2018? [{uuid.uuid4().hex[:4]}]"))
    for name, q in cases:
        t = time.perf_counter()
        r = client.post("/v1/chat", json={"question": q})
        ms = (time.perf_counter() - t) * 1000
        body = r.json()
        detail = body.get("status") or body.get("error", {}).get("code")
        extra = (
            f"X-Cache={r.headers.get('X-Cache')} model={body.get('model')}"
            if r.status_code == 200
            else f"Retry-After={r.headers.get('Retry-After')} {body.get('error', {}).get('message', '')[:70]}"
        )
        print(f"{name:20} HTTP {r.status_code} {ms:7.0f} ms  {detail:12} {extra}")


if __name__ == "__main__":
    main()
