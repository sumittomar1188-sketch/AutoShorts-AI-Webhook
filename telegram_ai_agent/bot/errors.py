"""Safe provider-error classification for logs and Telegram responses."""

import logging

import groq
from sqlalchemy.exc import SQLAlchemyError
from telegram.error import Conflict as TelegramConflict
from telegram_ai_agent.agents.search_policy import ProviderToolUseFailure

from telegram_ai_agent.agents.reliability import ContextBudgetExceeded
from telegram_ai_agent.agents.groq_cooldown import GroqCooldownActive
from telegram_ai_agent.observability import log_context, provider_safe_fields, safe_database_error_fields

logger = logging.getLogger(__name__)


def classify_failure(error: BaseException) -> str:
    if isinstance(error, ProviderToolUseFailure):
        return "provider_tool_use"
    if isinstance(error, TelegramConflict):
        return "telegram_polling_conflict"
    if isinstance(error, groq.APIStatusError):
        body = getattr(error, "body", None)
        details = body.get("error", body) if isinstance(body, dict) else None
        if isinstance(details, dict) and details.get("code") == "tool_use_failed":
            return "provider_tool_use"
    if isinstance(error, ContextBudgetExceeded):
        return "payload_too_large"
    if isinstance(error, GroqCooldownActive):
        return "rate_limit"
    if isinstance(error, groq.RateLimitError):
        return "rate_limit"
    if isinstance(error, groq.APITimeoutError | TimeoutError):
        return "timeout"
    if isinstance(error, groq.APIConnectionError):
        return "connection"
    if isinstance(error, groq.APIResponseValidationError):
        return "invalid_response"
    if isinstance(error, groq.APIStatusError):
        if error.status_code == 413:
            return "payload_too_large"
        if error.status_code == 429:
            return "rate_limit"
        if error.status_code >= 500 or error.status_code in {408, 409}:
            return "provider_unavailable"
        return "provider_request_rejected"
    if isinstance(error, SQLAlchemyError):
        return "database"
    return "unexpected"


def telegram_error_message(category: str, *, retry_after_seconds: float | None = None,
                          limit_type: str | None = None, wait_known: bool = True) -> str:
    if category == "rate_limit":
        limit = {"TPM": "token-per-minute", "RPM": "request-per-minute", "RPD": "daily request", "TPD": "daily token"}.get(limit_type, "")
        label = f" ({limit} limit)" if limit else ""
        if wait_known and retry_after_seconds is not None and retry_after_seconds > 0:
            seconds = int(retry_after_seconds + 0.999)
            wait = f"about {seconds} seconds" if seconds < 60 else f"about {(seconds + 59) // 60} minutes"
            return f"Groq has temporarily limited requests{label}. The AI service is temporarily rate-limited; please try again in {wait}."
        return f"Groq has temporarily limited requests{label}; the retry time is currently unknown. The AI service is temporarily rate-limited. Please try again later."
    if category == "provider_tool_use":
        return "I couldn't verify that information right now. Please try again shortly."
    return {
        "payload_too_large": "This conversation is still too large to process. Try a shorter message or start a fresh chat with /newchat.",
        "timeout": "That reply took too long. Please try again shortly.",
        "connection": "I can’t reach the AI service right now. Please try again shortly.",
        "invalid_response": "The AI service returned a response I couldn’t use. Please try rephrasing your message.",
        "provider_request_rejected": "I couldn’t process that request. Please try rephrasing it or try again later.",
        "provider_unavailable": "The AI service is temporarily unavailable. Please try again shortly.",
        "database": "I’m having trouble saving this conversation right now. Please try again shortly.",
        "telegram_polling_conflict": "The bot connection is temporarily unavailable. Please try again shortly.",
    }.get(category, "I couldn’t process that message right now. Please try again shortly.")


def log_failure(error: BaseException, *, operation: str) -> str:
    category = classify_failure(error)
    fields: dict[str, object] = {
        "operation": operation,
        "category": category,
        **provider_safe_fields(error),
    }
    if isinstance(error, groq.APIStatusError):
        fields["status_code"] = error.status_code
        headers = getattr(getattr(error, "response", None), "headers", {})
        request_id = headers.get("x-request-id") or headers.get("request-id")
        if request_id:
            fields["request_id"] = request_id
    elif isinstance(error, SQLAlchemyError):
        fields.update(safe_database_error_fields(error))
    logger.error("Request failed", extra=log_context(**fields))
    return category
