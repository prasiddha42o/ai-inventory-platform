"""Limits repeated failed logins.

Per process and in memory: enough to make online password guessing
impractical on a single API process. Several processes would each keep their
own count; share it through Redis if that matters.
"""
from __future__ import annotations

import threading
import time
from collections import deque


class FailureThrottle:
    def __init__(self, max_failures: int, window_seconds: float, max_keys: int = 10_000):
        self._max_failures = max_failures
        self._window = window_seconds
        self._max_keys = max_keys
        self._failures: dict[str, deque[float]] = {}
        self._lock = threading.Lock()

    def _recent(self, key: str, now: float) -> deque[float]:
        failures = self._failures.get(key, deque())
        while failures and failures[0] <= now - self._window:
            failures.popleft()
        return failures

    def retry_after(self, key: str) -> int | None:
        """Seconds until this key may try again, or None if it may now."""
        now = time.monotonic()
        with self._lock:
            failures = self._recent(key, now)
            if len(failures) < self._max_failures:
                return None
            return max(1, int(failures[0] + self._window - now))

    def record_failure(self, key: str) -> None:
        now = time.monotonic()
        with self._lock:
            failures = self._recent(key, now)
            failures.append(now)
            # re-inserted last, so the oldest-touched keys are evicted first
            self._failures.pop(key, None)
            self._failures[key] = failures
            while len(self._failures) > self._max_keys:
                del self._failures[next(iter(self._failures))]

    def reset(self, key: str) -> None:
        with self._lock:
            self._failures.pop(key, None)


login_throttle = FailureThrottle(max_failures=10, window_seconds=15 * 60)
