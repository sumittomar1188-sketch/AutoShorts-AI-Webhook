"""FIFO in-process request locks; persistent sessions remain in PostgreSQL."""

import asyncio
import logging
from time import perf_counter
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import AsyncIterator

from telegram_ai_agent.observability import log_context

logger = logging.getLogger(__name__)


@dataclass
class _LockEntry:
    lock: asyncio.Lock
    references: int = 0


class PerUserRequestQueue:
    """Serialize one user's updates in arrival order while allowing other users to proceed."""

    def __init__(self) -> None:
        self._guard = asyncio.Lock()
        self._entries: dict[int, _LockEntry] = {}

    @asynccontextmanager
    async def hold(self, telegram_user_id: int) -> AsyncIterator[None]:
        queued_at = perf_counter()
        async with self._guard:
            entry = self._entries.get(telegram_user_id)
            if entry is None:
                entry = _LockEntry(asyncio.Lock())
                self._entries[telegram_user_id] = entry
            entry.references += 1
            queue_depth = entry.references - 1
        logger.info("Request queue wait started", extra=log_context(queue_depth=queue_depth))
        try:
            async with entry.lock:
                acquired_at = perf_counter()
                logger.info(
                    "Request queue acquired",
                    extra=log_context(
                        queue_wait_seconds=round(acquired_at - queued_at, 6),
                        queue_depth=queue_depth,
                    ),
                )
                yield
        finally:
            cleanup_started = perf_counter()
            async with self._guard:
                entry.references -= 1
                removed = entry.references == 0 and self._entries.get(telegram_user_id) is entry
                if removed:
                    del self._entries[telegram_user_id]
                remaining_references = entry.references
                active_entries = len(self._entries)
            logger.info(
                "Request queue cleanup complete",
                extra=log_context(
                    queue_entry_removed=removed,
                    queue_references=remaining_references,
                    queue_entries=active_entries,
                    cleanup_duration_seconds=round(perf_counter() - cleanup_started, 6),
                ),
            )
