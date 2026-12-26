"""Per-client sliding-window rate limiter (Stage 7, pure logic, unit-testable).

limit <= 0 means off (the default). Pure time input via `now` so the window can be tested
without sleeping.
"""
import threading
import time
from collections import deque


class RateLimiter:
    def __init__(self, limit, window_s=60.0):
        self.limit = int(limit)
        self.window_s = float(window_s)
        self._hits = {}
        self._lock = threading.Lock()

    def allow(self, key, now=None):
        if self.limit <= 0:
            return True
        now = time.time() if now is None else float(now)
        cut = now - self.window_s
        with self._lock:
            q = self._hits.setdefault(key, deque())
            while q and q[0] <= cut:
                q.popleft()
            if len(q) >= self.limit:
                return False
            q.append(now)
            return True

    def retry_after(self, key, now=None):
        """Seconds until the oldest hit in the window leaves it (0 when allowed)."""
        now = time.time() if now is None else float(now)
        with self._lock:
            q = self._hits.get(key)
            if not q or len(q) < self.limit or not q:
                return 0
            return max(0.0, round(q[0] + self.window_s - now, 2))
