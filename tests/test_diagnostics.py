import asyncio
from types import SimpleNamespace

import httpx
import groq
import pytest
from telegram.error import Conflict

from telegram_ai_agent.agents.checkpoint_diagnostics import CheckpointDiagnosticsProxy
from telegram_ai_agent.agents.reliability import ContextBudgetMiddleware, call_with_groq_retries
from telegram_ai_agent.bot.request_queue import PerUserRequestQueue
from telegram_ai_agent.bot.handlers import error_handler, handle_text_message
from telegram_ai_agent.database.repository import Repository
from telegram_ai_agent.observability import correlation_id_var
from telegram_ai_agent.observability import (
    SafeStructuredFormatter,
    provider_safe_fields,
    safe_database_error_fields,
    safe_exception_traceback,
)
from langchain.agents.middleware.types import ModelRequest, ModelResponse
from langchain_core.messages import AIMessage, HumanMessage


@pytest.mark.asyncio
async def test_update_fetch_conflict_is_logged_as_getupdates_without_raw_error(caplog):
    context = SimpleNamespace(error=Conflict("terminated by another getUpdates request; sensitive details"))
    await error_handler(None, context)

    record = caplog.records[-1]
    assert record.operation == "telegram_get_updates"
    assert record.category == "polling_conflict"
    assert record.exception_class == "Conflict"
    assert "sensitive details" not in caplog.text


def test_structured_formatter_only_emits_allowlisted_metadata():
    import logging
    import json

    record = logging.makeLogRecord({
        "name": "test.logger", "levelno": logging.INFO, "levelname": "INFO",
        "msg": "safe event", "args": (), "correlation_id": "corr-1",
        "message_content": "secret prompt should not appear",
    })
    output = SafeStructuredFormatter().format(record)
    payload = json.loads(output)
    assert payload["correlation_id"] == "corr-1"
    assert "message_content" not in payload
    assert "secret prompt" not in output


def test_structured_formatter_redacts_token_shaped_telegram_urls_and_known_secrets():
    import logging

    bot_token = "123456789:ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghi"
    record = logging.makeLogRecord({
        "name": "httpx", "levelno": logging.INFO, "levelname": "INFO",
        "msg": f'HTTP Request: POST https://api.telegram.org/bot{bot_token}/sendMessage "HTTP/1.1 200 OK"',
        "args": (),
    })
    output = SafeStructuredFormatter(secrets=(bot_token,)).format(record)
    assert bot_token not in output
    assert "api.telegram.org/bot123456789:" not in output
    assert "https://api.telegram.org" not in output


def test_structured_formatter_redacts_database_urls_and_password_fields():
    import logging

    database_password = "db-password-synthetic-123"
    database_url = f"postgresql+asyncpg://user:{database_password}@db.example:5432/app?sslmode=require"
    record = logging.makeLogRecord({
        "name": "database", "levelno": logging.ERROR, "levelname": "ERROR",
        "msg": f"connection failed url={database_url} params={{'password': '{database_password}'}}",
        "args": (),
    })
    output = SafeStructuredFormatter().format(record)
    assert database_password not in output
    assert "postgresql+asyncpg://" not in output
    assert "[DATABASE_URL_REDACTED]" in output
    assert "password'" in output and "[REDACTED]" in output


def test_database_failure_logs_preserve_sqlstate_without_credentials(caplog):
    from sqlalchemy.exc import OperationalError
    from telegram_ai_agent.bot.errors import log_failure

    class DriverError(Exception):
        sqlstate = "08006"

        def __str__(self):
            return "connection failed"

    secret = "synthetic-db-pass-456"
    url = f"postgresql://user:{secret}@db.example:5432/app"
    error = OperationalError("SELECT 1", {"password": secret, "database_url": url}, DriverError(url))
    caplog.set_level("ERROR", logger="telegram_ai_agent.bot.errors")
    assert log_failure(error, operation="test_database") == "database"
    record = caplog.records[-1]
    assert record.database_sqlstate == "08006"
    assert record.database_exception_class == "DriverError"
    assert record.exception_class == "OperationalError"
    output = SafeStructuredFormatter().format(record)
    assert "08006" in output
    assert secret not in output
    assert "postgresql://" not in output


def test_exception_traceback_redacts_database_credentials():
    from sqlalchemy.exc import OperationalError

    secret = "synthetic-traceback-password-789"
    url = f"postgresql+asyncpg://user:{secret}@localhost:5432/testdb"
    error = OperationalError("SELECT 1", {"password": secret}, RuntimeError(f"connect failed: {url}"))
    try:
        raise error
    except OperationalError as caught:
        diagnostic = safe_exception_traceback(caught)
    assert secret not in diagnostic
    assert "postgresql+asyncpg://" not in diagnostic
    assert "[DATABASE_URL_REDACTED]" in diagnostic
    assert "OperationalError" in diagnostic


def test_uncaught_database_failure_logs_safe_metadata_and_exits_without_traceback(monkeypatch, caplog):
    from types import SimpleNamespace
    from sqlalchemy.exc import OperationalError
    from telegram_ai_agent import main as app_main

    class DriverError(Exception):
        sqlstate = "08006"

    secret = "synthetic-main-db-secret"
    url = f"postgresql://user:{secret}@db.example/app"
    error = OperationalError("SELECT 1", {"password": secret}, DriverError(url))
    monkeypatch.setattr(app_main, "get_settings", lambda: SimpleNamespace(
        log_level="INFO",
        telegram_bot_token=SimpleNamespace(get_secret_value=lambda: "telegram-placeholder"),
        groq_api_key=SimpleNamespace(get_secret_value=lambda: "groq-placeholder"),
        tavily_api_key=SimpleNamespace(get_secret_value=lambda: "tavily-placeholder"),
        database_url=SimpleNamespace(get_secret_value=lambda: url),
        youtube_oauth_bind_port=8765,
    ))
    from telegram_ai_agent.bot import telegram_app
    monkeypatch.setattr(telegram_app, "create_telegram_application",
                        lambda _settings: (_ for _ in ()).throw(error))
    class FakeHealthServer:
        def __init__(self, *_args, **_kwargs): pass
        @staticmethod
        def configured_port(): return 9000
        def start(self): pass
        def close(self): pass
    monkeypatch.setattr(app_main, "HealthServer", FakeHealthServer)
    monkeypatch.setattr(
        app_main, "acquire_polling_owner",
        lambda _token: SimpleNamespace(release=lambda: None),
    )
    caplog.set_level("CRITICAL", logger="telegram_ai_agent.main")
    with pytest.raises(SystemExit) as caught:
        app_main.main()
    assert secret not in str(caught.value)
    record = caplog.records[-1]
    assert record.database_sqlstate == "08006"
    assert record.database_exception_class == "DriverError"
    output = SafeStructuredFormatter().format(record)
    assert secret not in output
    assert "postgresql://" not in output


def test_provider_error_metadata_is_bounded_and_redacts_request_content():
    import httpx
    import groq

    request = httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")
    response = httpx.Response(
        400,
        headers={"x-request-id": "provider-request-test"},
        request=request,
    )
    error = groq.BadRequestError(
        "bad request",
        response=response,
        body={"error": {
            "code": "invalid_request_error",
            "message": "Unsupported field for private user prompt Bearer sensitive-token-value " + "x" * 500,
        }},
    )
    fields = provider_safe_fields(
        error,
        include_message=True,
        sensitive_texts=("private user prompt", "sensitive-token-value"),
    )
    assert fields["http_status"] == 400
    assert fields["provider_error_code"] == "invalid_request_error"
    assert fields["provider_request_id"] == "provider-request-test"
    assert len(fields["provider_error_message"]) <= 300
    assert "private user prompt" not in fields["provider_error_message"]
    assert "sensitive-token-value" not in fields["provider_error_message"]
    assert "https://" not in fields["provider_error_message"]


@pytest.mark.asyncio
async def test_telegram_text_request_gets_opaque_correlation_id(caplog):
    from unittest.mock import AsyncMock

    message = SimpleNamespace(text="long message", reply_text=AsyncMock())
    update = SimpleNamespace(
        effective_message=message,
        effective_user=SimpleNamespace(id=987123, username=None, first_name=None),
        update_id=15,
    )
    settings = SimpleNamespace(max_message_length=2)
    context = SimpleNamespace(application=SimpleNamespace(bot_data={"settings": settings}))
    caplog.set_level("INFO", logger="telegram_ai_agent.bot.handlers")
    await handle_text_message(update, context)
    records = [r for r in caplog.records if r.msg in {"Telegram request started", "Telegram request completed"}]
    assert len(records) == 2
    assert records[0].correlation_id != "unavailable"
    assert records[0].correlation_id == records[1].correlation_id
    assert "987123" not in caplog.text
    assert "long message" not in caplog.text


@pytest.mark.asyncio
async def test_queue_logs_wait_and_cleans_up_after_exception(caplog):
    queue = PerUserRequestQueue()
    token = correlation_id_var.set("correlation-test")
    try:
        caplog.set_level("INFO", logger="telegram_ai_agent.bot.request_queue")
        with pytest.raises(ValueError):
            async with queue.hold(987654321):
                raise ValueError("private message must not be logged")
        records = [r for r in caplog.records if hasattr(r, "correlation_id")]
        assert any(hasattr(r, "queue_wait_seconds") for r in records)
        cleanup = next(r for r in records if r.msg == "Request queue cleanup complete")
        assert cleanup.queue_entry_removed is True
        assert cleanup.correlation_id == "correlation-test"
        assert "987654321" not in caplog.text
        assert "private message" not in caplog.text
        assert queue._entries == {}
    finally:
        correlation_id_var.reset(token)


@pytest.mark.asyncio
async def test_advisory_lock_wait_and_release_logs_exclude_user_id(caplog):
    class Connection:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return None

        async def execute(self, *_args, **_kwargs):
            return None

    class Engine:
        def connect(self):
            return Connection()

    repository = Repository(SimpleNamespace(kw={"bind": Engine()}))
    token = correlation_id_var.set("lock-test")
    try:
        caplog.set_level("INFO", logger="telegram_ai_agent.database.repository")
        async with repository.user_request_lock(7654321):
            pass
        assert any(hasattr(r, "advisory_lock_wait_seconds") for r in caplog.records)
        assert any(r.msg == "PostgreSQL advisory lock released" for r in caplog.records)
        assert "7654321" not in caplog.text
    finally:
        correlation_id_var.reset(token)


@pytest.mark.asyncio
async def test_context_token_logging_contains_counts_without_message_text(caplog):
    from langchain_core.language_models.chat_models import BaseChatModel

    class DummyModel(BaseChatModel):
        @property
        def _llm_type(self):
            return "diagnostic-test"

        def _generate(self, messages, stop=None, run_manager=None, **kwargs):
            raise NotImplementedError

    middleware = ContextBudgetMiddleware(max_context_tokens=500, reserved_tokens=20)
    request = ModelRequest(
        model=DummyModel(),
        messages=[HumanMessage(content="private prompt words " * 50), AIMessage(content="private response")],
    )

    async def handler(bounded):
        return ModelResponse(result=[AIMessage(content="ok")])

    caplog.set_level("INFO", logger="telegram_ai_agent.agents.reliability")
    await middleware.awrap_model_call(request, handler)
    record = next(r for r in caplog.records if r.msg == "Model input context measured")
    assert record.estimated_input_tokens > 0
    assert record.retained_message_count == 2
    assert "private prompt" not in caplog.text
    assert "private response" not in caplog.text


@pytest.mark.asyncio
async def test_context_overflow_logs_estimate_without_contents(caplog):
    from langchain_core.language_models.chat_models import BaseChatModel

    class DummyModel(BaseChatModel):
        @property
        def _llm_type(self):
            return "diagnostic-test"

        def _generate(self, messages, stop=None, run_manager=None, **kwargs):
            raise NotImplementedError

    middleware = ContextBudgetMiddleware(max_context_tokens=30, reserved_tokens=10)
    request = ModelRequest(model=DummyModel(), messages=[HumanMessage(content="private oversized message " * 40)])

    async def handler(_request):
        raise AssertionError("oversized context should fail before model invocation")

    caplog.set_level("WARNING", logger="telegram_ai_agent.agents.reliability")
    with pytest.raises(ValueError):
        await middleware.awrap_model_call(request, handler)
    record = next(r for r in caplog.records if r.msg == "Model input context exceeds budget")
    assert record.estimated_input_tokens > record.message_budget_tokens
    assert record.retained_message_count == 0
    assert "private oversized message" not in caplog.text


@pytest.mark.asyncio
async def test_retry_diagnostics_report_attempt_status_delay_and_semaphore_cleanup(monkeypatch, caplog):
    semaphore = asyncio.Semaphore(1)
    calls = 0
    request = httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")
    response = httpx.Response(
        429,
        headers={"Retry-After": "1", "x-request-id": "provider-request-test"},
        request=request,
    )
    rate_limit = groq.RateLimitError(
        "sensitive provider body must not be logged", response=response,
        body={"error": {"message": "sensitive provider body must not be logged"}},
    )

    async def no_sleep(_duration):
        return None

    monkeypatch.setattr("telegram_ai_agent.agents.reliability.asyncio.sleep", no_sleep)
    monkeypatch.setattr("telegram_ai_agent.agents.reliability.random.uniform", lambda _low, _high: 0.1)

    async def operation():
        nonlocal calls
        calls += 1
        if calls == 1:
            raise rate_limit
        return "ok"

    caplog.set_level("INFO", logger="telegram_ai_agent.agents.reliability")
    token = correlation_id_var.set("retry-test")
    try:
        assert await call_with_groq_retries(
            operation, max_retries=1, base_delay_seconds=0.5, max_delay_seconds=5,
            operation_name="model", semaphore=semaphore,
        ) == "ok"
    finally:
        correlation_id_var.reset(token)

    starts = [r for r in caplog.records if r.msg == "Groq model attempt started"]
    assert [r.model_attempt for r in starts] == [1, 2]
    retry = next(r for r in caplog.records if r.msg == "Retrying Groq operation")
    assert retry.http_status == 429
    assert retry.retry_after_seconds == 1.0
    assert retry.actual_retry_delay_seconds == 1.0
    assert retry.provider_request_id == "provider-request-test"
    assert sum(r.msg == "Groq semaphore released" for r in caplog.records) == 2
    assert "sensitive provider body" not in caplog.text
    assert semaphore._value == 1


@pytest.mark.asyncio
async def test_groq_bad_request_logs_sanitized_code_message_status_and_request_id(caplog):
    request = httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")
    response = httpx.Response(
        400,
        headers={"x-request-id": "provider-400-id"},
        request=request,
    )
    bad_request = groq.BadRequestError(
        "bad request",
        response=response,
        body={"error": {
            "code": "unsupported_model_parameter",
            "message": "Field incompatible with confidential diagnostic prompt",
        }},
    )

    async def operation():
        raise bad_request

    caplog.set_level("WARNING", logger="telegram_ai_agent.agents.reliability")
    with pytest.raises(groq.BadRequestError):
        await call_with_groq_retries(
            operation,
            max_retries=1,
            base_delay_seconds=0.5,
            max_delay_seconds=5,
            sensitive_texts=("confidential diagnostic prompt",),
        )
    record = next(r for r in caplog.records if r.msg == "Groq model attempt failed")
    assert record.http_status == 400
    assert record.provider_error_code == "unsupported_model_parameter"
    assert "confidential diagnostic prompt" not in record.provider_error_message
    assert record.provider_request_id == "provider-400-id"
    assert "api.groq.com" not in caplog.text


@pytest.mark.asyncio
async def test_checkpoint_proxy_logs_load_duration_without_state_contents(caplog):
    class Saver:
        async def aget_tuple(self, _config):
            return SimpleNamespace(checkpoint={"messages": ["private checkpoint content"]})

    caplog.set_level("INFO", logger="telegram_ai_agent.agents.checkpoint_diagnostics")
    result = await CheckpointDiagnosticsProxy(Saver()).aget_tuple({"configurable": {"thread_id": "private"}})
    assert result is not None
    record = next(r for r in caplog.records if r.msg == "LangGraph checkpoint loaded")
    assert record.checkpoint_load_duration_seconds >= 0
    assert record.checkpoint_found is True
    assert "private checkpoint content" not in caplog.text
