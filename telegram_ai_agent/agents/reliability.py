"""Context budgeting and narrowly scoped Groq retry middleware."""

import asyncio
import logging
import random
from time import perf_counter
from collections.abc import Awaitable, Callable, Sequence
from typing import Any, TypeVar

import groq
from langchain.agents.middleware import AgentMiddleware
from langchain.agents.middleware.types import ModelRequest, ModelResponse
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.messages.utils import count_tokens_approximately

from telegram_ai_agent.observability import log_context, provider_safe_fields
from telegram_ai_agent.agents.groq_cooldown import GroqCooldownActive, GroqRateLimitCooldown
from telegram_ai_agent.agents.rate_limits import rate_limit_info

logger = logging.getLogger(__name__)
T = TypeVar("T")


def _token_usage_fields(result: Any) -> dict[str, object]:
    """Extract numeric usage metadata only; never serialize model output."""
    candidates = [result, getattr(result, "result", None)]
    if isinstance(getattr(result, "result", None), (list, tuple)):
        candidates.extend(result.result)
    messages = getattr(result, "messages", None)
    if isinstance(messages, (list, tuple)):
        candidates.extend(messages)
    for candidate in candidates:
        if candidate is None:
            continue
        usage = getattr(candidate, "usage_metadata", None)
        if isinstance(usage, dict):
            values = {
                "provider_prompt_tokens": usage.get("input_tokens"),
                "provider_completion_tokens": usage.get("output_tokens"),
                "provider_total_tokens": usage.get("total_tokens"),
            }
            if any(isinstance(value, int) and value >= 0 for value in values.values()):
                return {**{k: v for k, v in values.items() if isinstance(v, int) and v >= 0},
                        "token_usage_source": "provider"}
        metadata = getattr(candidate, "response_metadata", None)
        token_usage = metadata.get("token_usage") if isinstance(metadata, dict) else None
        if isinstance(token_usage, dict):
            mapping = {"provider_prompt_tokens": "prompt_tokens", "provider_completion_tokens": "completion_tokens",
                       "provider_total_tokens": "total_tokens"}
            values = {key: token_usage.get(source) for key, source in mapping.items()}
            if any(isinstance(value, int) and value >= 0 for value in values.values()):
                return {**{k: v for k, v in values.items() if isinstance(v, int) and v >= 0},
                        "token_usage_source": "provider"}
    return {"token_usage_source": "unavailable"}


class ContextBudgetExceeded(ValueError):
    """Raised when the current turn alone exceeds the configured model input budget."""


def trim_to_recent_turns(messages: Sequence[Any], token_budget: int) -> list[Any]:
    """Keep the largest suffix that fits while starting at a complete user turn."""
    current = list(messages)
    if count_tokens_approximately(current) <= token_budget:
        return current

    starts = [index for index, message in enumerate(current) if isinstance(message, HumanMessage)]
    if not starts:
        raise ContextBudgetExceeded("No complete user turn fits the context budget")

    for start in starts:
        system_context = [message for message in current[:start] if isinstance(message, SystemMessage)]
        candidate = [*system_context, *current[start:]]
        if count_tokens_approximately(candidate) <= token_budget:
            return candidate

    latest_turn = current[starts[-1] :]
    raise ContextBudgetExceeded(
        f"The current turn is approximately {count_tokens_approximately(latest_turn)} tokens; "
        f"the request budget is {token_budget} tokens"
    )


class ContextBudgetMiddleware(AgentMiddleware):
    """Hard-cap estimated message tokens sent to a model call, excluding reserved overhead."""

    def __init__(self, max_context_tokens: int, reserved_tokens: int) -> None:
        super().__init__()
        self.message_budget = max_context_tokens - reserved_tokens
        if self.message_budget <= 0:
            raise ValueError("Context message budget must be positive")

    async def awrap_model_call(self, request: ModelRequest, handler) -> ModelResponse:
        try:
            bounded = trim_to_recent_turns(request.messages, self.message_budget)
        except ContextBudgetExceeded:
            logger.warning(
                "Model input context exceeds budget",
                extra=log_context(
                    estimated_input_tokens=count_tokens_approximately(request.messages),
                    retained_message_count=0,
                    original_message_count=len(request.messages),
                    message_budget_tokens=self.message_budget,
                    context_trimmed=True,
                ),
            )
            raise
        logger.info(
            "Model input context measured",
            extra=log_context(
                estimated_input_tokens=count_tokens_approximately(bounded),
                retained_message_count=len(bounded),
                original_message_count=len(request.messages),
                message_budget_tokens=self.message_budget,
                context_trimmed=len(bounded) != len(request.messages),
            ),
        )
        if len(bounded) != len(request.messages):
            logger.info(
                "Trimmed old turns from model request messages=%d->%d estimated_tokens=%d",
                len(request.messages),
                len(bounded),
                count_tokens_approximately(bounded),
            )
            request = request.override(messages=bounded)
        return await handler(request)


def is_retryable_groq_error(error: BaseException) -> bool:
    if isinstance(error, groq.RateLimitError | groq.APIConnectionError):
        return True
    if isinstance(error, groq.APIStatusError):
        return error.status_code in {408, 409, 429} or error.status_code >= 500
    return False


def _retry_after_seconds(error: BaseException) -> float | None:
    return rate_limit_info(error).retry_after_seconds


async def call_with_groq_retries(
    operation: Callable[[], Awaitable[T]],
    *,
    max_retries: int,
    base_delay_seconds: float,
    max_delay_seconds: float,
    operation_name: str = "model",
    semaphore: asyncio.Semaphore | None = None,
    cooldown: GroqRateLimitCooldown | None = None,
    max_inline_retry_after_seconds: float = 30.0,
    sensitive_texts: tuple[str, ...] = (),
    model_id: str | None = None,
    estimated_input_tokens: int | None = None,
) -> T:
    """Run bounded retries and honor provider cooldowns without long Telegram waits."""
    for attempt in range(max_retries + 1):
        if cooldown is not None:
            _raise_if_cooldown_active(cooldown, operation_name)
        attempt_started = perf_counter()
        semaphore_wait = 0.0
        logger.info(
            "Groq model attempt started",
            extra=log_context(operation_name=operation_name, model_attempt=attempt + 1, max_attempts=max_retries + 1),
        )
        try:
            if semaphore is None:
                result = await operation()
            else:
                semaphore_started = perf_counter()
                await semaphore.acquire()
                semaphore_wait = perf_counter() - semaphore_started
                logger.info(
                    "Groq semaphore acquired",
                    extra=log_context(
                        operation_name=operation_name,
                        model_attempt=attempt + 1,
                        semaphore_wait_seconds=round(semaphore_wait, 6),
                    ),
                )
                try:
                    if cooldown is not None:
                        _raise_if_cooldown_active(cooldown, operation_name)
                    result = await operation()
                finally:
                    semaphore.release()
                    logger.info(
                        "Groq semaphore released",
                        extra=log_context(
                            operation_name=operation_name,
                            model_attempt=attempt + 1,
                            provider_request_duration_seconds=round(perf_counter() - attempt_started - semaphore_wait, 6),
                        ),
                    )
            logger.info(
                "Groq model attempt succeeded",
                extra=log_context(
                    operation_name=operation_name,
                    operation_type=operation_name,
                    model_attempt=attempt + 1,
                    provider_request_duration_seconds=round(perf_counter() - attempt_started - semaphore_wait, 6),
                    semaphore_wait_seconds=round(semaphore_wait, 6),
                    model_id=model_id,
                    estimated_input_tokens=estimated_input_tokens,
                    estimated_input_is_approximate=True,
                    **_token_usage_fields(result),
                ),
            )
            return result
        except GroqCooldownActive:
            raise
        except Exception as error:
            rate_info = rate_limit_info(error) if _is_provider_429(error) else None
            safe_error_fields = provider_safe_fields(
                error, include_message=rate_info is None, sensitive_texts=sensitive_texts
            )
            if rate_info:
                safe_error_fields.update(
                    rate_limit_type=rate_info.limit_type or "unknown",
                    retry_after_seconds=rate_info.retry_after_seconds,
                    retry_wait_source=rate_info.wait_source,
                    cooldown_wait_known=rate_info.wait_known,
                )
            logger.warning(
                "Groq model attempt failed",
                extra=log_context(
                    operation_name=operation_name,
                    operation_type=operation_name,
                    model_attempt=attempt + 1,
                    provider_request_duration_seconds=round(perf_counter() - attempt_started - semaphore_wait, 6),
                    model_id=model_id,
                    estimated_input_tokens=estimated_input_tokens,
                    estimated_input_is_approximate=True,
                    **safe_error_fields,
                ),
            )
            # Retry logs include the normalized wait under a canonical field below.
            safe_error_fields.pop("retry_after_seconds", None)
            if attempt >= max_retries or not is_retryable_groq_error(error):
                if _is_provider_429(error) and cooldown is not None:
                    rate_info = rate_info or rate_limit_info(error)
                    retry_after = rate_info.retry_after_seconds
                    fallback_cap = min(max_delay_seconds, base_delay_seconds * (2**attempt))
                    fallback_delay = random.uniform(0.0, fallback_cap)
                    remaining = cooldown.start(
                        fallback_delay if retry_after is None else retry_after,
                        provider_request_id=safe_error_fields.get("provider_request_id"),
                        limit_type=rate_info.limit_type,
                        wait_known=rate_info.wait_known,
                    )
                    logger.warning(
                        "Groq request deferred by shared cooldown",
                        extra=log_context(
                            operation_name=operation_name,
                            retry_after_seconds=retry_after,
                            cooldown_remaining_seconds=round(remaining, 3),
                            max_inline_retry_after_seconds=max_inline_retry_after_seconds,
                            retry_budget_exhausted=attempt >= max_retries,
                            **safe_error_fields,
                        ),
                    )
                    raise GroqCooldownActive(remaining, provider_request_id=cooldown.provider_request_id,
                                             limit_type=cooldown.limit_type, wait_known=cooldown.wait_known) from error
                raise

            rate_info = rate_limit_info(error) if _is_provider_429(error) else None
            retry_after = rate_info.retry_after_seconds if rate_info else _retry_after_seconds(error)
            if _is_provider_429(error) and cooldown is not None:
                exponential_cap = min(max_delay_seconds, base_delay_seconds * (2**attempt))
                fallback_delay = random.uniform(0.0, exponential_cap)
                cooldown_duration = fallback_delay if retry_after is None else retry_after
                remaining = cooldown.start(
                    cooldown_duration,
                    provider_request_id=safe_error_fields.get("provider_request_id"),
                    limit_type=rate_info.limit_type if rate_info else None,
                    wait_known=bool(rate_info and rate_info.wait_known),
                )
                logger.warning(
                    "Groq provider rate limit activated shared cooldown",
                    extra=log_context(
                        operation_name=operation_name,
                        model_attempt=attempt + 1,
                        retry_after_seconds=retry_after,
                        cooldown_remaining_seconds=round(remaining, 3),
                        **safe_error_fields,
                    ),
                )
                if retry_after is not None and retry_after > max_inline_retry_after_seconds:
                    logger.warning(
                        "Groq request deferred by shared cooldown",
                        extra=log_context(
                            operation_name=operation_name,
                            retry_after_seconds=retry_after,
                            cooldown_remaining_seconds=round(remaining, 3),
                            max_inline_retry_after_seconds=max_inline_retry_after_seconds,
                            **safe_error_fields,
                        ),
                    )
                    raise GroqCooldownActive(remaining, provider_request_id=cooldown.provider_request_id,
                                             limit_type=cooldown.limit_type, wait_known=cooldown.wait_known) from error
                if retry_after is not None:
                    await _wait_for_cooldown(cooldown)
                    continue
                logger.warning(
                    "Retrying Groq operation",
                    extra=log_context(
                        operation_name=operation_name,
                        model_attempt=attempt + 1,
                        next_attempt=attempt + 2,
                        max_attempts=max_retries + 1,
                        retry_after_seconds=None,
                        actual_retry_delay_seconds=round(fallback_delay, 3),
                        **safe_error_fields,
                    ),
                )
                await _wait_for_cooldown(cooldown)
                continue

            if retry_after is not None and retry_after > max_delay_seconds:
                # Never retry earlier than the provider requested, and never sleep unboundedly.
                logger.warning(
                    "Groq %s retry skipped status=%s retry_after_seconds=%.2f exceeds configured cap",
                    operation_name,
                    getattr(error, "status_code", "unknown"),
                    retry_after,
                    extra=log_context(
                        **safe_error_fields,
                        retry_after_seconds=round(retry_after, 3),
                        retry_skipped=True,
                    ),
                )
                raise

            exponential_cap = min(max_delay_seconds, base_delay_seconds * (2**attempt))
            delay = random.uniform(0.0, exponential_cap)
            if retry_after is not None:
                delay = max(delay, retry_after)
            logger.warning(
                "Retrying Groq operation",
                extra=log_context(
                    operation_name=operation_name,
                    model_attempt=attempt + 1,
                    next_attempt=attempt + 2,
                    max_attempts=max_retries + 1,
                    retry_after_seconds=retry_after,
                    actual_retry_delay_seconds=round(delay, 3),
                    **safe_error_fields,
                ),
            )
            await asyncio.sleep(delay)
    raise RuntimeError("Groq retry loop exited unexpectedly")


def _is_provider_429(error: BaseException) -> bool:
    return isinstance(error, groq.RateLimitError) or (
        isinstance(error, groq.APIStatusError) and error.status_code == 429
    )


def _raise_if_cooldown_active(cooldown: GroqRateLimitCooldown, operation_name: str) -> None:
    remaining = cooldown.remaining_seconds()
    if remaining > 0:
        logger.info(
            "Groq model cooldown remains active",
            extra=log_context(
                operation_name=operation_name,
                model_name=cooldown.model_name,
                cooldown_remaining_seconds=round(remaining, 3),
            ),
        )
        raise GroqCooldownActive(remaining if cooldown.wait_known else None,
                                 provider_request_id=cooldown.provider_request_id,
                                 limit_type=cooldown.limit_type, wait_known=cooldown.wait_known)


def _request_sensitive_texts(request: ModelRequest) -> tuple[str, ...]:
    values: list[str] = []
    if request.system_message is not None:
        content = request.system_message.content
        if isinstance(content, str):
            values.append(content)
        else:
            values.extend(str(block.get("text", "")) for block in content if isinstance(block, dict))
    for message in request.messages:
        content = getattr(message, "content", None)
        if isinstance(content, str):
            values.append(content)
        elif isinstance(content, list):
            values.extend(str(block.get("text", "")) for block in content if isinstance(block, dict))
    context = getattr(request.runtime, "context", None)
    if isinstance(context, dict):
        values.extend(value for value in context.values() if isinstance(value, str))
    return tuple(value for value in values if value)


async def _wait_for_cooldown(cooldown: GroqRateLimitCooldown) -> None:
    """Wait until the provider deadline has passed, tolerating early wakeups."""
    while True:
        remaining = cooldown.remaining_seconds()
        if remaining <= 0:
            return
        await asyncio.sleep(remaining)


class GroqRetryMiddleware(AgentMiddleware):
    def __init__(
        self,
        *,
        max_retries: int,
        base_delay_seconds: float,
        max_delay_seconds: float,
        semaphore: asyncio.Semaphore | None = None,
        cooldown: GroqRateLimitCooldown | None = None,
        max_inline_retry_after_seconds: float = 30.0,
        model_id: str | None = None,
        operation_type: str = "chatbot",
    ) -> None:
        super().__init__()
        self.max_retries = max_retries
        self.base_delay_seconds = base_delay_seconds
        self.max_delay_seconds = max_delay_seconds
        self.semaphore = semaphore
        self.cooldown = cooldown
        self.max_inline_retry_after_seconds = max_inline_retry_after_seconds
        self.model_id = model_id
        self.operation_type = operation_type

    async def awrap_model_call(self, request: ModelRequest, handler) -> ModelResponse:
        messages = ([request.system_message] if request.system_message is not None else []) + list(request.messages)
        estimated = count_tokens_approximately(messages)
        return await call_with_groq_retries(
            lambda: handler(request),
            operation_name=self.operation_type,
            max_retries=self.max_retries,
            base_delay_seconds=self.base_delay_seconds,
            max_delay_seconds=self.max_delay_seconds,
            semaphore=self.semaphore,
            cooldown=self.cooldown,
            max_inline_retry_after_seconds=self.max_inline_retry_after_seconds,
            sensitive_texts=_request_sensitive_texts(request),
            model_id=self.model_id,
            estimated_input_tokens=estimated,
        )
