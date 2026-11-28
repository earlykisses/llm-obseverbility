"""Circuit breaker with a background health probe, shared by the API's network dependencies (Redis, Qdrant).

closed (normal): calls go through. The first failed call `trip()`s the breaker:
open: callers skip the dependency instantly (no network I/O, no timeout, no DNS lookup) and one daemon thread
      probes it every `every_s` seconds; the first successful probe closes the breaker again.

Why not "skip for N seconds, then try a real request": when a compose service is stopped, Docker's DNS takes
~4 s to fail the name lookup and socket timeouts don't cover name resolution, so every window expiry made a
real request (and everything in flight with it) pay 4 s. Measured in the Phase 10 drills (docs/results.md).
"""

import logging
import threading
import time
from collections.abc import Callable

from app.core.metrics import BREAKER_OPEN

log = logging.getLogger(__name__)


class DependencyUnavailable(RuntimeError):
    """The breaker is open: the dependency is known to be down."""


class Breaker:
    def __init__(self, name: str, probe: Callable[[], object], every_s: float = 1.0):
        self.name = name
        self.every_s = every_s
        self._probe_fn = probe
        self._lock = threading.Lock()
        self._down = False
        self._since = 0.0
        self._error = ""
        self._generation = 0
        BREAKER_OPEN.labels(name).set(0)

    @property
    def is_open(self) -> bool:
        return self._down

    def check(self) -> None:
        if self._down:
            raise DependencyUnavailable(f"{self.name} is down ({self._error})")

    def trip(self, op: str, exc: BaseException) -> None:
        with self._lock:
            self._error = f"{type(exc).__name__}: {exc}"[:200]
            if self._down:
                return
            self._down, self._since = True, time.monotonic()
            BREAKER_OPEN.labels(self.name).set(1)
            log.warning(
                "%s unavailable during %s: %s (skipping it until the health probe succeeds)", self.name, op, exc
            )
            threading.Thread(
                target=self._probe, args=(self._generation,), name=f"{self.name}-probe", daemon=True
            ).start()

    def _probe(self, generation: int) -> None:
        while self._generation == generation:
            time.sleep(self.every_s)
            try:
                self._probe_fn()
            except Exception as exc:
                self._error = f"{type(exc).__name__}: {exc}"[:200]
                continue
            with self._lock:
                if self._generation == generation:
                    log.info("%s is back after %.1f s", self.name, time.monotonic() - self._since)
                    self._down = False
                    BREAKER_OPEN.labels(self.name).set(0)
            return

    def status(self) -> dict:
        if not self._down:
            return {"down": False}
        return {"down": True, "down_for_s": round(time.monotonic() - self._since, 1), "error": self._error}

    def reset(self) -> None:
        """For tests: close the breaker and stop a running probe."""
        with self._lock:
            self._down, self._since, self._error = False, 0.0, ""
            self._generation += 1
            BREAKER_OPEN.labels(self.name).set(0)
