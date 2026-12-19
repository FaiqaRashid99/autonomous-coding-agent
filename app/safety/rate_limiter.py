"""A tiny in-memory sliding-window rate limiter, keyed per tool/server."""
from __future__ import annotations

import time
from collections import defaultdict, deque
from threading import Lock


class RateLimitExceeded(Exception):
    pass


class RateLimiter:
    def __init__(self, max_calls: int, window_seconds: float):
        self.max_calls = max_calls
        self.window_seconds = window_seconds
        self._calls: dict[str, deque[float]] = defaultdict(deque)
        self._lock = Lock()

    def check(self, key: str) -> None:
        now = time.monotonic()
        with self._lock:
            q = self._calls[key]
            while q and now - q[0] > self.window_seconds:
                q.popleft()
            if len(q) >= self.max_calls:
                raise RateLimitExceeded(
                    f"Rate limit exceeded for '{key}': {self.max_calls} calls / "
                    f"{self.window_seconds}s"
                )
            q.append(now)
