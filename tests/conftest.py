"""Test-only PostgreSQL safety and Windows asyncio configuration."""

import asyncio
import os
import sys
from pathlib import Path
from uuid import uuid4

import pytest
from sqlalchemy.exc import ArgumentError
from sqlalchemy.engine import make_url
from telegram_ai_agent.observability import redact_sensitive_text


ALLOWED_TEST_DATABASE = "telegram_ai_agent_test"


@pytest.fixture
def tmp_path() -> Path:
    """Create unique test artifacts in the workspace, avoiding denied Windows temp ACLs."""
    path = Path(__file__).resolve().parents[1] / ".pytest_workspace" / uuid4().hex
    path.mkdir(parents=True, exist_ok=False)
    return path


def selector_event_loop_policy(platform: str | None = None):
    """Return a Selector policy on Windows, without changing app runtime code."""
    target_platform = sys.platform if platform is None else platform
    if target_platform != "win32":
        return None

    policy_type = getattr(asyncio, "WindowsSelectorEventLoopPolicy", None)
    if policy_type is None:  # pragma: no cover - Python 3.12 on Windows provides it
        raise RuntimeError("Windows SelectorEventLoopPolicy is unavailable")
    return policy_type()


def is_allowed_test_database(database_url: str) -> bool:
    """Accept only the explicitly designated disposable integration database."""
    try:
        url = make_url(database_url)
        query_keys = {str(key).lower() for key in url.query}
        # Asyncpg applies query options after URL path options. A ``database``
        # query value could otherwise replace the guarded path database.
        if query_keys.intersection({"database", "dbname", "service", "servicefile"}):
            return False
        return url.database == ALLOWED_TEST_DATABASE
    except (ArgumentError, TypeError, ValueError):
        return False


def psycopg_connection_url(database_url: str) -> str:
    """Use psycopg's plain PostgreSQL scheme for LangGraph's checkpointer."""
    url = make_url(database_url)
    query = dict(url.query)
    # DATABASE_URL commonly carries asyncpg's ``timeout`` option. Psycopg
    # accepts ``connect_timeout`` instead; don't pass the unsupported option
    # through to libpq.
    if "timeout" in query and "connect_timeout" not in query:
        query["connect_timeout"] = query.pop("timeout")
    else:
        query.pop("timeout", None)
    return url.set(drivername="postgresql", query=query).render_as_string(
        hide_password=False
    )


def pytest_configure(config):
    # Psycopg's async implementation is incompatible with Windows' default
    # Proactor loop. This hook runs only inside pytest, never in the bot runtime.
    policy = selector_event_loop_policy()
    if policy is not None:
        asyncio.set_event_loop_policy(policy)


def pytest_sessionstart(session):
    database_url = os.environ.get("TEST_DATABASE_URL")
    if database_url and not is_allowed_test_database(database_url):
        pytest.exit(
            "Refusing PostgreSQL integration tests: TEST_DATABASE_URL must target "
            f"{ALLOWED_TEST_DATABASE}.",
            returncode=2,
        )


def _redact_pytest_failure_report(report) -> None:
    """Keep test failure tracebacks useful while removing database credentials."""
    if getattr(report, "failed", False) and getattr(report, "longrepr", None) is not None:
        report.longrepr = redact_sensitive_text(str(report.longrepr))


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):
    outcome = yield
    _redact_pytest_failure_report(outcome.get_result())
