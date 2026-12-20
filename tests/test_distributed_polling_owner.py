import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from telegram_ai_agent.bot.distributed_polling_owner import (
    POLLING_HEARTBEAT_TIMEOUT_SECONDS, POLLING_LOCK_KEY, PollingAlreadyOwned,
    PostgresPollingOwner,
)


class Result:
    def __init__(self, value):
        self.value = value

    def scalar_one(self):
        return self.value


class Connection:
    def __init__(self, acquired=True, fail_heartbeat=False):
        self.acquired = acquired
        self.fail_heartbeat = fail_heartbeat
        self.closed = False
        self.calls = []

    async def execute(self, statement, params=None):
        query = str(statement)
        self.calls.append((query, params))
        if query.endswith("pg_try_advisory_lock(:lock_key)"):
            return Result(self.acquired)
        if query == "SELECT 1" and self.fail_heartbeat:
            raise ConnectionError("private connection details omitted")
        return Result(True)

    async def close(self):
        self.closed = True


@pytest.mark.asyncio
async def test_postgres_polling_owner_acquires_and_releases_stable_advisory_lock():
    connection = Connection()
    engine = SimpleNamespace(connect=AsyncMock(return_value=connection))
    owner = await PostgresPollingOwner.acquire(engine)
    assert connection.calls[0][1] == {"lock_key": POLLING_LOCK_KEY}
    await owner.release()
    assert connection.calls[-1][1] == {"lock_key": POLLING_LOCK_KEY}
    assert connection.closed


@pytest.mark.asyncio
async def test_second_owner_is_refused_before_polling():
    connection = Connection(acquired=False)
    engine = SimpleNamespace(connect=AsyncMock(return_value=connection))
    with pytest.raises(PollingAlreadyOwned):
        await PostgresPollingOwner.acquire(engine)
    assert connection.closed


@pytest.mark.asyncio
async def test_database_failure_during_acquisition_fails_closed():
    engine = SimpleNamespace(connect=AsyncMock(side_effect=ConnectionError("database unavailable")))
    with pytest.raises(ConnectionError):
        await PostgresPollingOwner.acquire(engine)
    engine.connect.assert_awaited_once_with()


@pytest.mark.asyncio
async def test_lost_database_heartbeat_stops_application_and_releases_watch(monkeypatch):
    monkeypatch.setattr("telegram_ai_agent.bot.distributed_polling_owner.POLLING_HEARTBEAT_SECONDS", 0)
    connection = Connection(fail_heartbeat=True)
    owner = PostgresPollingOwner(connection)
    app = SimpleNamespace(stop_running=Mock())
    await owner.monitor(app)
    app.stop_running.assert_called_once_with()


@pytest.mark.asyncio
async def test_stalled_database_heartbeat_stops_application_within_timeout(monkeypatch):
    monkeypatch.setattr("telegram_ai_agent.bot.distributed_polling_owner.POLLING_HEARTBEAT_SECONDS", 0)
    monkeypatch.setattr(
        "telegram_ai_agent.bot.distributed_polling_owner.POLLING_HEARTBEAT_TIMEOUT_SECONDS", 0.001
    )

    class StalledConnection(Connection):
        async def execute(self, statement, params=None):
            if str(statement) == "SELECT 1":
                await asyncio.sleep(1)
            return await super().execute(statement, params)

    owner = PostgresPollingOwner(StalledConnection())
    app = SimpleNamespace(stop_running=Mock())
    await owner.monitor(app)
    app.stop_running.assert_called_once_with()
    assert POLLING_HEARTBEAT_TIMEOUT_SECONDS == 10.0


@pytest.mark.asyncio
async def test_release_closes_owner_connection_even_when_unlock_fails():
    class FailingUnlockConnection(Connection):
        async def execute(self, statement, params=None):
            if "pg_advisory_unlock" in str(statement):
                raise ConnectionError("database connection lost")
            return await super().execute(statement, params)

    connection = FailingUnlockConnection()
    owner = PostgresPollingOwner(connection)
    with pytest.raises(ConnectionError):
        await owner.release()
    assert connection.closed

