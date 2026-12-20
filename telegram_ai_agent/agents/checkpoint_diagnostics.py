"""Timing proxy for asynchronous LangGraph checkpoint reads."""

import logging
from time import perf_counter

from langgraph.checkpoint.base import BaseCheckpointSaver

from telegram_ai_agent.observability import log_context, provider_safe_fields

logger = logging.getLogger(__name__)


class CheckpointDiagnosticsProxy(BaseCheckpointSaver):
    """Delegate checkpoint operations and time checkpoint restoration without inspecting state."""

    def __init__(self, saver):
        super().__init__(serde=getattr(saver, "serde", None))
        self._saver = saver

    def __getattr__(self, name):
        return getattr(self._saver, name)

    async def aget_tuple(self, config):
        started = perf_counter()
        try:
            snapshot = await self._saver.aget_tuple(config)
        except Exception as exc:
            logger.error(
                "LangGraph checkpoint load failed",
                extra=log_context(
                    checkpoint_load_duration_seconds=round(perf_counter() - started, 6),
                    **provider_safe_fields(exc),
                ),
            )
            raise
        logger.info(
            "LangGraph checkpoint loaded",
            extra=log_context(
                checkpoint_load_duration_seconds=round(perf_counter() - started, 6),
                checkpoint_found=snapshot is not None,
            ),
        )
        return snapshot

    async def aput(self, *args, **kwargs):
        return await self._saver.aput(*args, **kwargs)

    async def aput_writes(self, *args, **kwargs):
        return await self._saver.aput_writes(*args, **kwargs)

    async def alist(self, *args, **kwargs):
        async for item in self._saver.alist(*args, **kwargs):
            yield item

    async def adelete_thread(self, *args, **kwargs):
        return await self._saver.adelete_thread(*args, **kwargs)

    def get_tuple(self, *args, **kwargs):
        return self._saver.get_tuple(*args, **kwargs)

    def put(self, *args, **kwargs):
        return self._saver.put(*args, **kwargs)

    def put_writes(self, *args, **kwargs):
        return self._saver.put_writes(*args, **kwargs)

    def list(self, *args, **kwargs):
        return self._saver.list(*args, **kwargs)

    def delete_thread(self, *args, **kwargs):
        return self._saver.delete_thread(*args, **kwargs)

    def get_next_version(self, *args, **kwargs):
        return self._saver.get_next_version(*args, **kwargs)
