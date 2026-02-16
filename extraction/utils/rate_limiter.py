"""Rate limiting utilities for API calls.

Provides adaptive rate limiting for different provider APIs, with special
support for Azure Provisioned API adaptive backoff.
"""

import asyncio
import time
from collections import deque
from typing import Optional
import logging

logger = logging.getLogger(__name__)


class AdaptiveRateLimiter:
    """Rate limiter with adaptive backoff for Azure Provisioned API.

    Starts at a configured RPM and adaptively reduces on rate limit errors.
    Supports fallback to batch API if rate limits are too restrictive.
    """

    def __init__(self, initial_rpm: int = 60):
        """Initialize adaptive rate limiter.

        Args:
            initial_rpm: Initial requests per minute limit (default: 60)
        """
        self.current_rpm = initial_rpm
        self.request_times = deque(maxlen=100)
        self.lock = asyncio.Lock()
        self.fallback_triggered = False

    async def acquire(self) -> bool:
        """Wait for rate limit slot.

        Returns:
            True if ok to proceed, False if should fallback to batch
        """
        if self.fallback_triggered:
            return False

        async with self.lock:
            now = time.time()
            window_start = now - 60  # 1 minute window

            # Count requests in last minute
            recent = [t for t in self.request_times if t > window_start]

            if len(recent) >= self.current_rpm:
                # Calculate wait time
                oldest_in_window = min(recent)
                wait_time = oldest_in_window - window_start + 0.5
                if wait_time > 0:
                    logger.debug(f"Rate limit: waiting {wait_time:.1f}s...")
                    await asyncio.sleep(wait_time)

            self.request_times.append(time.time())
            return True

    def on_rate_limit_error(self) -> int:
        """Called on 429 error.

        Returns:
            Wait time in seconds, or -1 to signal fallback to batch
        """
        if self.current_rpm == 60:
            self.current_rpm = 40
            logger.warning("Rate limit hit. Waiting 60s, dropping to 40 req/min")
            return 60
        elif self.current_rpm == 40:
            self.current_rpm = 20
            logger.warning("Rate limit hit. Waiting 60s, dropping to 20 req/min (floor)")
            return 60
        else:  # Already at 20 req/min floor
            logger.warning("Rate limit hit at floor (20 req/min). Triggering Batch API fallback.")
            self.fallback_triggered = True
            return -1

    def on_success(self):
        """Called on successful request (optional - keeps current rpm)."""
        pass

    def reset(self):
        """Reset rate limiter to initial state."""
        self.current_rpm = 60
        self.request_times.clear()
        self.fallback_triggered = False


class SimpleRateLimiter:
    """Simple fixed-rate limiter for providers without adaptive needs.

    Uses token bucket algorithm for smooth rate limiting.
    """

    def __init__(self, requests_per_minute: int = 60):
        """Initialize simple rate limiter.

        Args:
            requests_per_minute: Maximum requests per minute
        """
        self.rpm = requests_per_minute
        self.interval = 60.0 / requests_per_minute  # seconds between requests
        self.last_request_time = 0.0
        self.lock = asyncio.Lock()

    async def acquire(self) -> bool:
        """Wait for rate limit slot.

        Returns:
            Always True (no fallback logic)
        """
        async with self.lock:
            now = time.time()
            time_since_last = now - self.last_request_time

            if time_since_last < self.interval:
                wait_time = self.interval - time_since_last
                logger.debug(f"Rate limit: waiting {wait_time:.2f}s...")
                await asyncio.sleep(wait_time)

            self.last_request_time = time.time()
            return True

    def on_rate_limit_error(self) -> int:
        """Called on 429 error.

        Returns:
            Default wait time of 60 seconds
        """
        logger.warning(f"Rate limit hit at {self.rpm} req/min. Waiting 60s...")
        return 60

    def on_success(self):
        """Called on successful request."""
        pass


class SyncRateLimiter:
    """Synchronous rate limiter for non-async code.

    Uses simple sleep-based throttling.
    """

    def __init__(self, requests_per_minute: int = 60):
        """Initialize sync rate limiter.

        Args:
            requests_per_minute: Maximum requests per minute
        """
        self.rpm = requests_per_minute
        self.interval = 60.0 / requests_per_minute
        self.last_request_time = 0.0

    def acquire(self) -> bool:
        """Wait for rate limit slot.

        Returns:
            Always True
        """
        now = time.time()
        time_since_last = now - self.last_request_time

        if time_since_last < self.interval:
            wait_time = self.interval - time_since_last
            logger.debug(f"Rate limit: waiting {wait_time:.2f}s...")
            time.sleep(wait_time)

        self.last_request_time = time.time()
        return True

    def on_rate_limit_error(self) -> int:
        """Called on 429 error.

        Returns:
            Default wait time of 60 seconds
        """
        logger.warning(f"Rate limit hit at {self.rpm} req/min. Waiting 60s...")
        return 60

    def on_success(self):
        """Called on successful request."""
        pass


def create_rate_limiter(
    provider: str,
    mode: str = "async",
    initial_rpm: Optional[int] = None
) -> Optional[AdaptiveRateLimiter | SimpleRateLimiter | SyncRateLimiter]:
    """Factory function to create appropriate rate limiter for provider.

    Args:
        provider: Provider name ('openai', 'azure_openai', 'together')
        mode: 'async' or 'sync'
        initial_rpm: Initial requests per minute (provider-specific defaults if None)

    Returns:
        Rate limiter instance or None if provider doesn't need rate limiting
    """
    # Provider-specific defaults
    default_rpms = {
        "openai": 60,
        "azure_openai": 60,
        "together": 60,
    }

    rpm = initial_rpm or default_rpms.get(provider, 60)

    # Azure OpenAI uses adaptive rate limiting
    if provider == "azure_openai":
        if mode == "async":
            return AdaptiveRateLimiter(initial_rpm=rpm)
        else:
            logger.warning("Azure OpenAI sync mode doesn't support adaptive rate limiting, using simple limiter")
            return SyncRateLimiter(requests_per_minute=rpm)

    # Other providers use simple rate limiting
    if mode == "async":
        return SimpleRateLimiter(requests_per_minute=rpm)
    else:
        return SyncRateLimiter(requests_per_minute=rpm)
