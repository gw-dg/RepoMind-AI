"""
Rate Limiter — generic token bucket rate limiter for API calls.
"""

from __future__ import annotations

import logging
import threading
import time

logger = logging.getLogger(__name__)


class RateLimiter:
    """
    Token bucket rate limiter.

    Tracks requests and sleeps when the limit is reached.
    Thread-safe.
    """

    def __init__(self, max_requests: int, per_seconds: float = 60.0) -> None:
        self.max_requests = max_requests
        self.per_seconds = per_seconds
        self._timestamps: list[float] = []
        self._lock = threading.Lock()

    def wait_if_needed(self) -> None:
        """Block until a request slot is available."""
        with self._lock:
            now = time.time()
            window_start = now - self.per_seconds

            # Remove timestamps outside the window
            self._timestamps = [t for t in self._timestamps if t > window_start]

            if len(self._timestamps) >= self.max_requests:
                # Wait until the oldest request falls outside the window
                sleep_time = self._timestamps[0] - window_start
                logger.info(f"Rate limit reached ({self.max_requests}/{self.per_seconds}s). Sleeping {sleep_time:.1f}s")
                time.sleep(sleep_time)

                # Clean up again after sleeping
                now = time.time()
                window_start = now - self.per_seconds
                self._timestamps = [t for t in self._timestamps if t > window_start]

            self._timestamps.append(time.time())

    def wait_on_retry(self, retry_delay: float) -> None:
        """Wait after a 429 rate limit error before retrying."""
        logger.info(f"Rate limited by API. Waiting {retry_delay:.0f}s before retry...")
        time.sleep(retry_delay)

        # Clear timestamps to reset the window after a forced wait
        with self._lock:
            self._timestamps.clear()
