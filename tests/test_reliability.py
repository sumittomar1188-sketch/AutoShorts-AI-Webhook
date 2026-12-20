import asyncio
from datetime import datetime, timedelta, timezone
from email.utils import format_datetime

import httpx
import groq
import pytest

import telegram_ai_agent.agents.reliability as reliability
from telegram_ai_agent.agents.reliability import (
    _retry_after_seconds,
    call_with_groq_retries,
    is_retryable_groq_error,
)
from telegram_ai_agent.bot.errors import classify_failure, telegram_error_message


def _api_error(status: int, headers: dict[str, str] | None = None):
    request = httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")
    response = httpx.Response(status, headers=headers, request=request)
    error_type = groq.RateLimitError if status == 429 else groq.APIStatusError
    return error_type("test provider error", response=response, body={"error": {"message": "test"}})


@pytest.mark.asyncio
async def test_rate_limit_retry_honors_retry_after(monkeypatch):
    waits = []
    monkeypatch.setattr(reliability.asyncio, "sleep", lambda duration: _record_wait(waits, duration))
    monkeypatch.setattr(reliability.random, "uniform", lambda low, high: 0.1)
    calls = 0

    async def operation():
        nonlocal calls
        calls += 1
        if calls == 1:
            raise _api_error(429, {"Retry-After": "2"})
        return "ok"

    result = await call_with_groq_retries(
        operation, max_retries=1, base_delay_seconds=0.5, max_delay_seconds=5
    )
    assert result == "ok"
    assert calls == 2
    assert waits == [2.0]


async def _record_wait(waits, duration):
    waits.append(duration)


@pytest.mark.asyncio
async def test_non_retryable_413_fails_without_retry_or_sleep(monkeypatch):
    waits = []
    monkeypatch.setattr(reliability.asyncio, "sleep", lambda duration: _record_wait(waits, duration))
    calls = 0

    async def operation():
        nonlocal calls
        calls += 1
        raise _api_error(413)

    with pytest.raises(groq.APIStatusError):
        await call_with_groq_retries(
            operation, max_retries=3, base_delay_seconds=0.5, max_delay_seconds=5
        )
    assert calls == 1
    assert waits == []


@pytest.mark.asyncio
async def test_retry_after_beyond_cap_is_not_retried_early(monkeypatch):
    waits = []
    monkeypatch.setattr(reliability.asyncio, "sleep", lambda duration: _record_wait(waits, duration))
    calls = 0

    async def operation():
        nonlocal calls
        calls += 1
        raise _api_error(429, {"Retry-After": "30"})

    with pytest.raises(groq.RateLimitError):
        await call_with_groq_retries(
            operation, max_retries=1, base_delay_seconds=0.5, max_delay_seconds=5
        )
    assert calls == 1
    assert waits == []


@pytest.mark.asyncio
async def test_exponential_backoff_is_jittered_and_bounded(monkeypatch):
    waits = []
    caps = []
    monkeypatch.setattr(reliability.asyncio, "sleep", lambda duration: _record_wait(waits, duration))
    monkeypatch.setattr(reliability.random, "uniform", lambda low, high: caps.append(high) or high)
    calls = 0

    async def operation():
        nonlocal calls
        calls += 1
        if calls <= 2:
            raise _api_error(429)
        return "ok"

    await call_with_groq_retries(
        operation, max_retries=2, base_delay_seconds=0.5, max_delay_seconds=1
    )
    assert waits == [0.5, 1]
    assert caps == [0.5, 1]


def test_retry_after_http_date_is_parsed():
    retry_at = datetime.now(timezone.utc) + timedelta(seconds=10)
    error = _api_error(429, {"Retry-After": format_datetime(retry_at, usegmt=True)})
    delay = _retry_after_seconds(error)
    assert delay is not None and 8 <= delay <= 10


def test_retry_classifier_only_retries_transient_groq_errors():
    assert is_retryable_groq_error(_api_error(429))
    assert is_retryable_groq_error(_api_error(503))
    assert not is_retryable_groq_error(_api_error(413))
    assert not is_retryable_groq_error(ValueError("bad request"))


def test_provider_failures_map_to_specific_safe_user_messages():
    payload_error = _api_error(413)
    rate_error = _api_error(429)
    assert classify_failure(payload_error) == "payload_too_large"
    assert classify_failure(rate_error) == "rate_limit"
    assert "shorter message" in telegram_error_message(classify_failure(payload_error))
    assert "temporarily rate-limited" in telegram_error_message(classify_failure(rate_error))


@pytest.mark.asyncio
async def test_groq_timeout_is_classified_and_retried_once(monkeypatch):
    request = httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")
    timeout_error = groq.APITimeoutError(request=request)
    waits = []
    monkeypatch.setattr(reliability.asyncio, "sleep", lambda duration: _record_wait(waits, duration))
    monkeypatch.setattr(reliability.random, "uniform", lambda low, high: 0)
    calls = 0

    async def operation():
        nonlocal calls
        calls += 1
        if calls == 1:
            raise timeout_error
        return "ok"

    assert classify_failure(timeout_error) == "timeout"
    assert await call_with_groq_retries(
        operation, max_retries=1, base_delay_seconds=0.5, max_delay_seconds=5
    ) == "ok"
    assert calls == 2
    assert len(waits) == 1


@pytest.mark.asyncio
async def test_shared_semaphore_caps_concurrent_groq_calls():
    semaphore = asyncio.Semaphore(2)
    active = 0
    maximum_active = 0

    async def one_call():
        nonlocal active, maximum_active
        active += 1
        maximum_active = max(maximum_active, active)
        await asyncio.sleep(0)
        active -= 1
        return "ok"

    results = await asyncio.gather(*[
        call_with_groq_retries(
            one_call,
            max_retries=0,
            base_delay_seconds=0.5,
            max_delay_seconds=5,
            semaphore=semaphore,
        )
        for _ in range(6)
    ])
    assert results == ["ok"] * 6
    assert maximum_active == 2
