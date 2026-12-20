"""PostgreSQL session advisory lock guarding the single Telegram poller."""

import asyncio
import logging

from sqlalchemy import text

logger = logging.getLogger(__name__)
POLLING_LOCK_KEY = 721634905821
POLLING_HEARTBEAT_SECONDS = 5.0
POLLING_HEARTBEAT_TIMEOUT_SECONDS = 10.0


class PollingAlreadyOwned(RuntimeError):
    """Another healthy process currently owns the global Telegram poller lock."""


class PostgresPollingOwner:
    def __init__(self, connection):
        self.connection = connection
        self._released = False

    @classmethod
    async def acquire(cls, engine):
        connection = await engine.connect()
        try:
            result = await connection.execute(
                text("SELECT pg_try_advisory_lock(:lock_key)"), {"lock_key": POLLING_LOCK_KEY}
            )
            if not result.scalar_one():
                await connection.close()
                raise PollingAlreadyOwned("Telegram polling is owned by another application instance")
            logger.info("PostgreSQL Telegram polling ownership acquired", extra={"lock_scope": "global_database"})
            return cls(connection)
        except BaseException:
            if not connection.closed:
                await connection.close()
            raise

    async def monitor(self, application):
        while not self._released:
            await asyncio.sleep(POLLING_HEARTBEAT_SECONDS)
            try:
                await asyncio.wait_for(
                    self.connection.execute(text("SELECT 1")),
                    timeout=POLLING_HEARTBEAT_TIMEOUT_SECONDS,
                )
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.critical(
                    "Lost PostgreSQL polling ownership heartbeat; stopping Telegram application",
                    extra={"exception_class": type(exc).__name__},
                )
                # PTB's run_polling loop observes this and stops its updater.
                application.stop_running()
                return

    async def release(self):
        if self._released:
            return
        self._released = True
        try:
            if not self.connection.closed:
                await self.connection.execute(
                    text("SELECT pg_advisory_unlock(:lock_key)"), {"lock_key": POLLING_LOCK_KEY}
                )
        finally:
            await self.connection.close()
            logger.info("PostgreSQL Telegram polling ownership released", extra={"lock_scope": "global_database"})
