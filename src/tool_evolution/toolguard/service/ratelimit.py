"""In-process sliding-window rate limiting for the HTTP adapter.

Only the HTTP ``/v1/*`` routes are limited; ``/healthz`` and ``/metrics`` are exempt and the
MCP stdio transport is never limited.  With ``limit_per_minute <= 0`` the limiter is
disabled and every request is allowed — that is the default, so existing deployments keep
the old behaviour.

State lives in the process: with several uvicorn workers every worker enforces its own
window, so the effective limit is ``limit_per_minute x workers``.  A shared counter store
would need a new dependency; this increment deliberately keeps zero new dependencies.
"""

from __future__ import annotations

import threading
import time
from collections import OrderedDict, deque
from typing import Callable

ANONYMOUS_KEY = "anonymous"
_MAX_TRACKED_KEYS = 4096


class RateLimiter:
    """Allow at most ``limit_per_minute`` requests per client key per sliding window.

    Memory is bounded by ``_MAX_TRACKED_KEYS``: when the table is full even after expired
    keys are dropped, the least recently allowed key is evicted to make room.  Eviction is a
    best-effort memory cap, not a fairness guarantee — an evicted client simply gets a fresh
    window.  It also does not prevent evasion: with auth disabled the client key is the
    ``X-API-Key`` header itself, so rotating it still bypasses per-client limiting.
    """

    def __init__(
        self,
        limit_per_minute: int,
        window_seconds: float = 60.0,
        now: Callable[[], float] = time.monotonic,
    ) -> None:
        self.limit_per_minute = limit_per_minute
        self.window_seconds = window_seconds
        self._now = now
        self._lock = threading.Lock()
        self._hits: OrderedDict[str, deque[float]] = OrderedDict()

    @property
    def enabled(self) -> bool:
        return self.limit_per_minute > 0

    def allow(self, client_key: str) -> bool:
        """Return ``True`` when the request fits in the window, ``False`` when throttled."""
        if not self.enabled:
            return True
        key = client_key or ANONYMOUS_KEY
        now = self._now()
        cutoff = now - self.window_seconds
        with self._lock:
            hits = self._hits.get(key)
            if hits is None:
                if len(self._hits) >= _MAX_TRACKED_KEYS:
                    self._forget_expired(cutoff)
                if len(self._hits) >= _MAX_TRACKED_KEYS:
                    # Every tracked key is still active: evict the least recently allowed one
                    # so the table can never exceed its hard cap.
                    self._hits.popitem(last=False)
                hits = self._hits[key] = deque()
            while hits and hits[0] <= cutoff:
                hits.popleft()
            if len(hits) >= self.limit_per_minute:
                return False
            hits.append(now)
            self._hits.move_to_end(key)  # most recently allowed key is the last to be evicted
            return True

    def _forget_expired(self, cutoff: float) -> None:
        """Bound the key table: drop clients whose last hit left the current window."""
        stale = [key for key, hits in self._hits.items() if not hits or hits[-1] <= cutoff]
        for key in stale:
            del self._hits[key]
