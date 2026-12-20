import asyncio

import httpx
import groq
import pytest

import telegram_ai_agent.agents.reliability as reliability
from telegram_ai_agent.agents.groq_cooldown import GroqCooldownActive, GroqRateLimitCooldown
from telegram_ai_agent.agents.groq_cooldown import get_shared_groq_cooldown
from telegram_ai_agent.agents.reliability import call_with_groq_retries
from telegram_ai_agent.bot.errors import classify_failure, telegram_error_message


def _rate_limit(retry_after: str):
    request = httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")
    response = httpx.Response(
        429,
        headers={"Retry-After": retry_after, "x-request-id": "safe-provider-id"},
        request=request,
    )
    return groq.RateLimitError("provider rejected request", response=response, body={"error": "opaque"})


@pytest.mark.asyncio
async def test_retry_after_10_is_respected_exactly(monkeypatch):
    now = [0.0]
    cooldown = GroqRateLimitCooldown("test-model", clock=lambda: now[0])
    sleeps = []
    attempts_at = []
    calls = 0

    async def fake_sleep(delay):
        sleeps.append(delay)
        now[0] += delay

    async def operation():
        nonlocal calls
        calls += 1
        attempts_at.append(now[0])
        if calls == 1:
            raise _rate_limit("10")
        return "ok"

    monkeypatch.setattr(reliability.asyncio, "sleep", fake_sleep)
    assert await call_with_groq_retries(
        operation,
        max_retries=1,
        base_delay_seconds=0.5,
        max_delay_seconds=5,
        cooldown=cooldown,
        max_inline_retry_after_seconds=30,
    ) == "ok"
    assert attempts_at == [0.0, 10.0]
    assert sleeps == [10.0]


@pytest.mark.asyncio
async def test_retry_after_761_returns_immediately_and_starts_shared_cooldown(monkeypatch, caplog):
    now = [100.0]
    cooldown = GroqRateLimitCooldown("test-model", clock=lambda: now[0])
    sleeps = []
    calls = 0
    caplog.set_level("INFO", logger="telegram_ai_agent.agents.groq_cooldown")

    async def fake_sleep(delay):
        sleeps.append(delay)
        now[0] += delay

    async def operation():
        nonlocal calls
        calls += 1
        raise _rate_limit("761")

    monkeypatch.setattr(reliability.asyncio, "sleep", fake_sleep)
    with pytest.raises(GroqCooldownActive) as caught:
        await call_with_groq_retries(
            operation,
            max_retries=1,
            base_delay_seconds=0.5,
            max_delay_seconds=5,
            cooldown=cooldown,
            max_inline_retry_after_seconds=30,
        )
    assert calls == 1
    assert sleeps == []
    assert caught.value.retry_after_seconds == pytest.approx(761)
    assert caught.value.provider_request_id == "safe-provider-id"
    assert any(r.msg == "Groq model cooldown started" for r in caplog.records)
    assert classify_failure(caught.value) == "rate_limit"
    assert "temporarily rate-limited" in telegram_error_message(
        "rate_limit", retry_after_seconds=caught.value.retry_after_seconds
    )


@pytest.mark.asyncio
async def test_requests_during_active_cooldown_do_not_call_groq(caplog):
    now = [0.0]
    cooldown = GroqRateLimitCooldown("test-model", clock=lambda: now[0])
    cooldown.start(15, provider_request_id="provider-1")
    caplog.set_level("INFO", logger="telegram_ai_agent.agents.reliability")
    calls = 0

    async def operation():
        nonlocal calls
        calls += 1
        return "unexpected"

    with pytest.raises(GroqCooldownActive) as caught:
        await call_with_groq_retries(
            operation,
            max_retries=2,
            base_delay_seconds=0.5,
            max_delay_seconds=5,
            cooldown=cooldown,
        )
    assert caught.value.retry_after_seconds == pytest.approx(15)
    assert calls == 0
    active = next(r for r in caplog.records if r.msg == "Groq model cooldown remains active")
    assert active.cooldown_remaining_seconds == pytest.approx(15)


@pytest.mark.asyncio
async def test_cooldown_expiration_logs_recovery_and_allows_request(caplog):
    now = [25.0]
    cooldown = GroqRateLimitCooldown("test-model", clock=lambda: now[0])
    cooldown.start(5)
    now[0] += 5
    caplog.set_level("INFO", logger="telegram_ai_agent.agents.groq_cooldown")
    assert cooldown.remaining_seconds() == 0
    assert any(record.msg == "Groq model cooldown recovered" for record in caplog.records)

    async def operation():
        return "ok"

    assert await call_with_groq_retries(
        operation,
        max_retries=0,
        base_delay_seconds=0.5,
        max_delay_seconds=5,
        cooldown=cooldown,
    ) == "ok"


def test_shared_cooldown_registry_is_scoped_by_model_name():
    assert get_shared_groq_cooldown("model-a") is get_shared_groq_cooldown("model-a")
    assert get_shared_groq_cooldown("model-a") is not get_shared_groq_cooldown("model-b")


def test_user_cooldown_notice_is_deduplicated_per_window():
    now = [0.0]
    cooldown = GroqRateLimitCooldown("test-model", clock=lambda: now[0])
    cooldown.start(3, limit_type="TPM")
    assert cooldown.claim_user_notice(42)
    assert not cooldown.claim_user_notice(42)
    assert cooldown.claim_user_notice(43)
    now[0] = 4
    cooldown.remaining_seconds()  # expiry clears the prior window's dedupe state
    cooldown.start(3, limit_type="TPM")
    assert cooldown.claim_user_notice(42)


@pytest.mark.asyncio
async def test_concurrent_requests_during_cooldown_all_fail_fast():
    cooldown = GroqRateLimitCooldown("test-model")
    cooldown.start(30)
    calls = 0

    async def operation():
        nonlocal calls
        calls += 1
        return "unexpected"

    async def request():
        try:
            await call_with_groq_retries(
                operation,
                max_retries=1,
                base_delay_seconds=0.5,
                max_delay_seconds=5,
                cooldown=cooldown,
            )
        except GroqCooldownActive as error:
            return error
        raise AssertionError("cooling model should reject request before provider call")

    results = await asyncio.gather(*(request() for _ in range(8)))
    assert all(isinstance(result, GroqCooldownActive) for result in results)
    assert calls == 0


@pytest.mark.asyncio
async def test_retry_after_wait_loop_never_retries_early(monkeypatch):
    now = [0.0]
    cooldown = GroqRateLimitCooldown("test-model", clock=lambda: now[0])
    attempts_at = []
    sleeps = []
    calls = 0

    async def early_wakeup_sleep(delay):
        # Simulate an event-loop wakeup before the full deadline.
        actual = max(0.0, delay - 0.25) if not sleeps else delay
        sleeps.append(actual)
        now[0] += actual

    async def operation():
        nonlocal calls
        calls += 1
        attempts_at.append(now[0])
        if calls == 1:
            raise _rate_limit("10")
        return "ok"

    monkeypatch.setattr(reliability.asyncio, "sleep", early_wakeup_sleep)
    assert await call_with_groq_retries(
        operation,
        max_retries=1,
        base_delay_seconds=0.5,
        max_delay_seconds=5,
        cooldown=cooldown,
        max_inline_retry_after_seconds=30,
    ) == "ok"
    assert attempts_at[1] >= 10.0
    assert sleeps == [9.75, 0.25]
