"""Safe normalization of Groq rate-limit headers and error metadata."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime


_DURATION = re.compile(r"(?:(?P<h>\d+(?:\.\d+)?)h)?(?:(?P<m>\d+(?:\.\d+)?)m)?(?:(?P<s>\d+(?:\.\d+)?)s)?\Z")


@dataclass(frozen=True)
class RateLimitInfo:
    limit_type: str | None
    retry_after_seconds: float | None
    wait_known: bool
    wait_source: str | None


def parse_duration(value: object) -> float | None:
    """Parse nonnegative seconds, HTTP-date, or Groq duration (e.g. 2m59.5s)."""
    if not isinstance(value, str):
        return None
    value = value.strip()
    if not value or value.startswith("-"):
        return None
    try:
        result = float(value)
    except ValueError:
        match = _DURATION.fullmatch(value)
        if match and any(match.groupdict().values()):
            result = (float(match["h"] or 0) * 3600 + float(match["m"] or 0) * 60 + float(match["s"] or 0))
        else:
            try:
                dt = parsedate_to_datetime(value)
            except (TypeError, ValueError, OverflowError):
                return None
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            result = (dt - datetime.now(timezone.utc)).total_seconds()
    if not math.isfinite(result) or result < 0:
        return None
    return result


def _provider_type(error: BaseException, headers: dict) -> str | None:
    body = getattr(error, "body", None)
    details = body.get("error", body) if isinstance(body, dict) else {}
    message = details.get("message", "") if isinstance(details, dict) else ""
    code = details.get("code", "") if isinstance(details, dict) else ""
    text = f"{message} {code}".lower()
    for marker, label in (("tpm", "TPM"), ("tokens per minute", "TPM"), ("rpm", "RPM"),
                          ("requests per minute", "RPM"), ("rpd", "RPD"),
                          ("requests per day", "RPD"), ("tpd", "TPD"),
                          ("tokens per day", "TPD")):
        if marker in text:
            return label
    remaining_requests = headers.get("x-ratelimit-remaining-requests")
    remaining_tokens = headers.get("x-ratelimit-remaining-tokens")
    try:
        req_zero = remaining_requests is not None and float(remaining_requests) <= 0
        tok_zero = remaining_tokens is not None and float(remaining_tokens) <= 0
    except (ValueError, TypeError):
        return None
    # Groq documents request reset as a daily request window and token reset as TPM.
    if req_zero and not tok_zero:
        return "RPD"
    if tok_zero and not req_zero:
        return "TPM"
    return None


def rate_limit_info(error: BaseException) -> RateLimitInfo:
    response = getattr(error, "response", None)
    headers = getattr(response, "headers", None) or {}
    kind = _provider_type(error, headers)
    retry = parse_duration(headers.get("retry-after"))
    if retry is not None:
        return RateLimitInfo(kind, retry, True, "retry-after")
    # Groq's request reset describes RPD, token reset describes TPM.
    fallback = None
    source = None
    if kind == "TPM":
        fallback, source = parse_duration(headers.get("x-ratelimit-reset-tokens")), "reset-tokens"
    elif kind == "RPD":
        fallback, source = parse_duration(headers.get("x-ratelimit-reset-requests")), "reset-requests"
    if fallback is not None:
        return RateLimitInfo(kind, fallback, True, source)
    return RateLimitInfo(kind, None, False, None)
