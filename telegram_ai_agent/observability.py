"""Safe request-scoped diagnostic context shared by async bot components."""

from contextvars import ContextVar
import json
import logging
import re
import traceback
from datetime import datetime, timezone


_URL = re.compile(r"(?i)\bhttps?://[^\s\"'<>]+")
_DATABASE_URL = re.compile(
    r"(?i)\b(?:postgres(?:ql)?(?:\+[a-z0-9_]+)?|mysql(?:\+[a-z0-9_]+)?|"
    r"mariadb(?:\+[a-z0-9_]+)?|mongodb(?:\+[a-z0-9_]+)?|redis(?:\+[a-z0-9_]+)?):"
    r"//[^\s\"'<>),]+"
)
_BEARER = re.compile(r"(?i)(\bbearer\s+)[A-Za-z0-9._~+/-]+=*")
_NAMED_SECRET = re.compile(
    r"(?i)(['\"]?\b(?:api[_-]?key|token|password|passwd|pwd|passphrase|secret|authorization)"
    r"\b['\"]?\s*[:=]\s*)(['\"])(.*?)\2"
)
_UNQUOTED_NAMED_SECRET = re.compile(
    r"(?i)(\b(?:api[_-]?key|token|password|passwd|pwd|passphrase|secret|authorization)\b\s*[:=]\s*)"
    r"[^\s,;\"'}]+"
)
_TELEGRAM_TOKEN = re.compile(r"(?i)\bbot\d{5,}:[A-Za-z0-9_-]{20,}\b")
_PROVIDER_KEY = re.compile(r"\b(?:gsk_|tvly-|sk-)[A-Za-z0-9_-]{12,}\b")


def provider_safe_fields(
    error: BaseException,
    *,
    include_message: bool = False,
    sensitive_texts: tuple[str, ...] = (),
) -> dict[str, object]:
    """Extract explicitly safe provider metadata; never serialize the exception/body."""
    fields: dict[str, object] = {"exception_class": type(error).__name__}
    status = getattr(error, "status_code", None)
    if isinstance(status, int):
        fields["http_status"] = status
    response = getattr(error, "response", None)
    headers = getattr(response, "headers", None) or {}
    request_id = (
        headers.get("x-request-id")
        or headers.get("request-id")
        or getattr(error, "provider_request_id", None)
        or getattr(error, "request_id", None)
    )
    if request_id:
        fields["provider_request_id"] = str(request_id)[:200]
    retry_after = headers.get("retry-after")
    if retry_after is not None:
        fields["retry_after_header"] = str(retry_after)[:100]
    body = getattr(error, "body", None)
    details = body.get("error", body) if isinstance(body, dict) else None
    if isinstance(details, dict):
        code = details.get("code")
        if isinstance(code, str) and re.fullmatch(r"[A-Za-z0-9_.-]{1,100}", code):
            fields["provider_error_code"] = code
        elif isinstance(code, int):
            fields["provider_error_code"] = code
        message = details.get("message")
        if include_message and isinstance(message, str):
            fields["provider_error_message"] = sanitize_log_text(
                message, sensitive_texts=sensitive_texts
            )
    return fields


def redact_sensitive_text(value: str, *, secrets: tuple[str, ...] = (),
                          sensitive_texts: tuple[str, ...] = ()) -> str:
    """Redact credentials from arbitrary diagnostic text without truncation."""
    result = value
    for secret in sorted((item for item in (*secrets, *sensitive_texts) if item), key=len, reverse=True):
        result = result.replace(secret, "[REDACTED]")
    result = _URL.sub("[URL]", result)
    result = _DATABASE_URL.sub("[DATABASE_URL_REDACTED]", result)
    result = _NAMED_SECRET.sub(r"\1'[REDACTED]'", result)
    result = _UNQUOTED_NAMED_SECRET.sub(r"\1[REDACTED]", result)
    result = _BEARER.sub(r"\1[REDACTED]", result)
    result = _NAMED_SECRET.sub(r"\1[REDACTED]", result)
    result = _TELEGRAM_TOKEN.sub("[REDACTED]", result)
    result = _PROVIDER_KEY.sub("[REDACTED]", result)
    return result


def sanitize_log_text(value: str, *, secrets: tuple[str, ...] = (), sensitive_texts: tuple[str, ...] = ()) -> str:
    """Redact credentials and private text from a bounded log field."""
    return redact_sensitive_text(value, secrets=secrets, sensitive_texts=sensitive_texts)[:300]


def safe_database_error_fields(error: BaseException) -> dict[str, object]:
    """Return database exception class and SQLSTATE without formatting driver text."""
    original = error
    for _ in range(3):
        nested = getattr(original, "orig", None)
        if nested is None:
            break
        original = nested
    fields: dict[str, object] = {
        "database_exception_class": type(original).__name__,
        "exception_class": type(error).__name__,
    }
    sqlstate = getattr(original, "sqlstate", None) or getattr(original, "pgcode", None)
    if isinstance(sqlstate, str) and re.fullmatch(r"[0-9A-Z]{5}", sqlstate):
        fields["database_sqlstate"] = sqlstate
    return fields


def safe_exception_traceback(error: BaseException) -> str:
    """Format a traceback for diagnostics only after redacting database credentials."""
    return redact_sensitive_text("".join(traceback.format_exception(error)))


correlation_id_var: ContextVar[str] = ContextVar("correlation_id", default="unavailable")

SAFE_LOG_FIELDS = {
    "correlation_id", "operation", "operation_name", "category", "workflow_error_code", "exception_class",
    "validation_error_code",
    "validation_error_fields",
    "original_exception_class", "rollback_message_count",
    "language", "revision_count", "language_correction_count", "emotion_attempt_count", "story_job_id",
    "estimated_duration_seconds", "requested_duration_seconds", "target_duration_seconds", "duration_min_seconds",
    "duration_max_seconds", "target_min_words", "target_max_words", "target_word_count",
    "story_word_count", "words_per_minute", "duration_valid",
    "http_status", "status_code", "provider_request_id", "request_id", "retry_after_header",
    "fallback_attempt",
    "retry_after_seconds", "actual_retry_delay_seconds", "retry_skipped", "model_attempt",
    "next_attempt", "max_attempts", "provider_request_duration_seconds", "request_duration_seconds",
    "semaphore_wait_seconds", "queue_wait_seconds", "queue_depth", "queue_entry_removed",
    "queue_references", "queue_entries", "cleanup_duration_seconds", "advisory_lock_wait_seconds",
    "lock_hold_seconds", "unlock_duration_seconds", "checkpoint_load_duration_seconds",
    "checkpoint_found", "estimated_input_tokens", "retained_message_count", "original_message_count",
    "message_budget_tokens", "context_trimmed", "summarization_message_count",
    "summarization_input_estimated_tokens", "summarization_duration_seconds", "summary_estimated_tokens",
    "model_name", "cooldown_seconds", "cooldown_remaining_seconds",
    "rate_limit_type", "cooldown_wait_known", "retry_wait_source", "model_id", "operation_type",
    "provider_prompt_tokens", "provider_completion_tokens", "provider_total_tokens",
    "token_usage_source", "estimated_input_is_approximate",
    "provider_response_content_chars", "extracted_story_word_count", "story_word_count_before",
    "story_word_count_after", "story_text_updated", "provider_finish_reason", "story_stage",
    "max_inline_retry_after_seconds", "provider_error_code", "provider_error_message",
    "video_job_id", "audio_asset_id", "processing_stage", "attempt_number",
    "scene_number", "cf_ray_id", "response_content_type", "provider_response_state",
    "provider_processing_stage",
    "approval_id", "youtube_video_id", "prompt_attempt",
    "delivery_attempt_number", "root_cause_exception_class", "exception_message", "traceback",
    "final_status",
    "progress_stage",
    "database_sqlstate", "database_exception_class", "schema_object", "required_migration", "schema_error",
    "callback_bind_host", "callback_bind_port", "callback_route", "socket_errno", "socket_winerror",
    "oauth_error_code", "startup_gate", "youtube_upload_configured", "story_video_runtime_enabled",
}


class SafeStructuredFormatter(logging.Formatter):
    """Emit JSON logs containing only approved metadata fields and constant event messages."""

    def __init__(self, *, secrets: tuple[str, ...] = ()) -> None:
        super().__init__()
        self.secrets = tuple(secret for secret in secrets if secret)

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, object] = {
            "timestamp": datetime.fromtimestamp(record.created, timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "event": sanitize_log_text(record.getMessage(), secrets=self.secrets),
        }
        for key in SAFE_LOG_FIELDS:
            value = getattr(record, key, None)
            if value is not None:
                payload[key] = sanitize_log_text(value, secrets=self.secrets) if isinstance(value, str) else value
        return json.dumps(payload, ensure_ascii=False, separators=(",", ":"), default=str)


def log_context(**fields: object) -> dict[str, object]:
    """Return structured logging fields without adding user supplied data."""
    return {"correlation_id": correlation_id_var.get(), **fields}
