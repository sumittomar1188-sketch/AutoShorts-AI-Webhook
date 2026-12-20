import httpx
import groq
import pytest

from telegram_ai_agent.agents.rate_limits import parse_duration, rate_limit_info
from telegram_ai_agent.agents.reliability import _token_usage_fields
from telegram_ai_agent.bot.errors import telegram_error_message
from langchain_core.messages import AIMessage


def _error(headers=None, message="rate limited"):
    response = httpx.Response(429, headers=headers or {}, request=httpx.Request("POST", "https://api.groq.com"))
    return groq.RateLimitError("safe", response=response, body={"error": {"message": message}})


@pytest.mark.parametrize(("raw", "expected"), [("12", 12), ("2m59.5s", 179.5), ("750ms", None), ("-1", None), ("NaN", None), ("1h2m3s", 3723)])
def test_duration_parsing(raw, expected):
    if raw.endswith("ms"):
        assert parse_duration(raw) is None
    elif expected is None:
        assert parse_duration(raw) is None
    else:
        assert parse_duration(raw) == expected


def test_retry_after_is_primary_over_reset_headers():
    info = rate_limit_info(_error({"retry-after": "11", "x-ratelimit-remaining-tokens": "0", "x-ratelimit-reset-tokens": "4s"}, "TPM limit"))
    assert (info.limit_type, info.retry_after_seconds, info.wait_source) == ("TPM", 11, "retry-after")


def test_tpm_reset_fallback_is_used_only_for_tpm():
    info = rate_limit_info(_error({"x-ratelimit-remaining-tokens": "0", "x-ratelimit-reset-tokens": "7.25s"}))
    assert (info.limit_type, info.retry_after_seconds, info.wait_source, info.wait_known) == ("TPM", 7.25, "reset-tokens", True)


def test_rpd_reset_fallback_is_not_misclassified_as_rpm():
    info = rate_limit_info(_error({"x-ratelimit-remaining-requests": "0", "x-ratelimit-reset-requests": "2m"}))
    assert (info.limit_type, info.retry_after_seconds, info.wait_source) == ("RPD", 120, "reset-requests")


def test_provider_named_rpm_does_not_use_daily_request_reset():
    info = rate_limit_info(_error({"x-ratelimit-reset-requests": "90s"}, "RPM limit exceeded"))
    assert info.limit_type == "RPM"
    assert info.retry_after_seconds is None and not info.wait_known


def test_daily_tokens_and_unknown_or_malformed_retry_are_reported_safely():
    assert rate_limit_info(_error({"retry-after": "garbage"}, "TPD quota exceeded")).limit_type == "TPD"
    info = rate_limit_info(_error({"retry-after": "-5"}, "provider busy"))
    assert info.limit_type is None and info.retry_after_seconds is None and not info.wait_known
    msg = telegram_error_message("rate_limit", limit_type=info.limit_type, wait_known=info.wait_known)
    assert "retry time is currently unknown" in msg
    assert "provider busy" not in msg


def test_safe_provider_usage_metadata_extraction():
    result = AIMessage(content="private output", usage_metadata={"input_tokens": 12, "output_tokens": 4, "total_tokens": 16})
    assert _token_usage_fields(result) == {
        "provider_prompt_tokens": 12,
        "provider_completion_tokens": 4,
        "provider_total_tokens": 16,
        "token_usage_source": "provider",
    }
