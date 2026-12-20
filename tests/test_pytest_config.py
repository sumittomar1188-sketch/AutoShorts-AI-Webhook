import asyncio

from sqlalchemy.engine import make_url

from tests.conftest import (
    _redact_pytest_failure_report,
    is_allowed_test_database,
    psycopg_connection_url,
    selector_event_loop_policy,
)


def test_windows_pytest_policy_uses_selector_loop():
    policy = selector_event_loop_policy("win32")
    assert isinstance(policy, asyncio.WindowsSelectorEventLoopPolicy)


def test_integration_database_guard_accepts_only_named_test_database():
    assert is_allowed_test_database(
        "postgresql+asyncpg://localhost:5432/telegram_ai_agent_test"
    )
    assert not is_allowed_test_database(
        "postgresql+asyncpg://localhost:5432/telegram_ai_db"
    )
    assert not is_allowed_test_database("not a database url")
    assert not is_allowed_test_database(
        "postgresql+asyncpg://localhost/telegram_ai_agent_test?database=telegram_ai_db"
    )
    assert not is_allowed_test_database(
        "postgresql+asyncpg://localhost/telegram_ai_agent_test?dbname=telegram_ai_db"
    )
    assert not is_allowed_test_database(
        "postgresql://localhost/telegram_ai_agent_test?service=production"
    )


def test_checkpointer_url_uses_psycopg_scheme():
    result = psycopg_connection_url(
        "postgresql+asyncpg://localhost:5432/telegram_ai_agent_test"
    )
    assert result == "postgresql://localhost:5432/telegram_ai_agent_test"


def test_checkpointer_url_translates_asyncpg_timeout_parameter():
    result = psycopg_connection_url(
        "postgresql+asyncpg://localhost/telegram_ai_agent_test?timeout=30&sslmode=require"
    )
    query = make_url(result).query
    assert "timeout" not in query
    assert query["connect_timeout"] == "30"
    assert query["sslmode"] == "require"


def test_pytest_failure_traceback_redacts_database_url_and_password():
    from types import SimpleNamespace

    secret = "synthetic-pytest-secret"
    traceback_text = (
        "sqlalchemy.exc.OperationalError: failed to connect "
        f"postgresql+asyncpg://user:{secret}@db.example/testdb "
        f"params={{'password': '{secret}'}}"
    )
    report = SimpleNamespace(failed=True, longrepr=traceback_text)
    _redact_pytest_failure_report(report)
    assert secret not in report.longrepr
    assert "postgresql+asyncpg://" not in report.longrepr
    assert "[DATABASE_URL_REDACTED]" in report.longrepr
    assert "OperationalError" in report.longrepr

