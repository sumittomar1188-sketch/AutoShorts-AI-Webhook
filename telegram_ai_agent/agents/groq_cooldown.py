"""Process-wide, per-model cooldowns after explicit Groq HTTP 429 responses."""

import logging
import asyncio
import threading
import time
from collections.abc import Callable

from telegram_ai_agent.observability import log_context

logger = logging.getLogger(__name__)


class GroqCooldownActive(RuntimeError):
    """Raised locally while a provider-requested Groq cooldown remains active."""

    def __init__(self, retry_after_seconds: float | None, *, provider_request_id: str | None = None,
                 limit_type: str | None = None, wait_known: bool = True):
        super().__init__("Groq cooldown is active")
        self.retry_after_seconds = max(0.0, retry_after_seconds) if wait_known and retry_after_seconds is not None else None
        self.limit_type = limit_type
        self.wait_known = wait_known
        self.status_code = 429
        self.provider_request_id = provider_request_id


class GroqRateLimitCooldown:
    def __init__(self, model_name: str, *, clock: Callable[[], float] = time.monotonic):
        self.model_name = model_name
        self._clock = clock
        self._lock = threading.Lock()
        self._until = 0.0
        self._provider_request_id: str | None = None
        self._limit_type: str | None = None
        self._wait_known = False
        self._notified_users: set[int] = set()

    def start(self, duration_seconds: float, *, provider_request_id: str | None = None,
              limit_type: str | None = None, wait_known: bool = True) -> float:
        """Extend the shared cooldown and return its remaining duration."""
        now = self._clock()
        duration = max(0.0, duration_seconds)
        with self._lock:
            new_until = now + duration
            extended = new_until > self._until
            if self._until <= now:
                self._notified_users.clear()
            self._until = max(self._until, new_until)
            if extended or not self._limit_type:
                self._limit_type = limit_type
                self._wait_known = wait_known
            if provider_request_id:
                self._provider_request_id = provider_request_id[:200]
            remaining = max(0.0, self._until - now)
        if extended:
                logger.warning(
                "Groq model cooldown started",
                extra=log_context(model_name=self.model_name, cooldown_seconds=round(remaining, 3),
                                  rate_limit_type=self._limit_type, cooldown_wait_known=self._wait_known),
            )
        return remaining

    def remaining_seconds(self) -> float:
        now = self._clock()
        recovered = False
        with self._lock:
            remaining = self._until - now
            if self._until and remaining <= 0:
                self._until = 0.0
                remaining = 0.0
                recovered = True
                self._provider_request_id = None
                self._limit_type = None
                self._wait_known = False
                self._notified_users.clear()
            else:
                remaining = max(0.0, remaining)
        if recovered:
            logger.info("Groq model cooldown recovered", extra=log_context(model_name=self.model_name))
        return remaining

    @property
    def provider_request_id(self) -> str | None:
        with self._lock:
            return self._provider_request_id

    @property
    def limit_type(self) -> str | None:
        with self._lock:
            return self._limit_type

    @property
    def wait_known(self) -> bool:
        with self._lock:
            return self._wait_known

    def claim_user_notice(self, user_id: int) -> bool:
        """Allow at most one Telegram cooldown notice per user and cooldown window."""
        with self._lock:
            if user_id in self._notified_users:
                return False
            self._notified_users.add(user_id)
            return True


_registry_lock = threading.Lock()
_cooldowns: dict[str, GroqRateLimitCooldown] = {}
_semaphores: dict[tuple[str, int], asyncio.Semaphore] = {}


def get_shared_groq_cooldown(model_name: str) -> GroqRateLimitCooldown:
    """Return one shared cooldown object per configured model in this process."""
    with _registry_lock:
        cooldown = _cooldowns.get(model_name)
        if cooldown is None:
            cooldown = GroqRateLimitCooldown(model_name)
            _cooldowns[model_name] = cooldown
        return cooldown


def get_shared_groq_semaphore(model_name: str, max_concurrent_requests: int) -> asyncio.Semaphore:
    """Share one model concurrency cap across the chat and Story agents."""
    key = (model_name, max_concurrent_requests)
    with _registry_lock:
        semaphore = _semaphores.get(key)
        if semaphore is None:
            semaphore = asyncio.Semaphore(max_concurrent_requests)
            _semaphores[key] = semaphore
        return semaphore
