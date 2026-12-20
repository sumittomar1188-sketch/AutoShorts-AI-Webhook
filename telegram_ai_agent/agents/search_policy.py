"""Lightweight deterministic search routing that honors explicit user restrictions."""

import re
import logging

from langchain.agents.middleware import AgentMiddleware
from langchain.agents.middleware.types import ModelRequest, ModelResponse
from langchain_core.messages import HumanMessage, ToolMessage
from groq import APIStatusError
from telegram_ai_agent.observability import log_context

logger = logging.getLogger(__name__)


class ProviderToolUseFailure(RuntimeError):
    """Provider did not honor a required factual-search tool route."""

_NO_SEARCH = re.compile(
    r"(?:\b(?:don't|dont|do not|never|no|without)\b.{0,35}\b(?:search|browse|web|internet|online)\b"
    r"|\b(?:search|browse|web|internet)\b.{0,25}\b(?:mat karo|mat karna|nahi|nahin)\b)",
    re.IGNORECASE | re.DOTALL,
)
_GREETING = re.compile(
    r"^(?:h+i+|h+e+y+|h+e+l+l+o+|h+y+y+|yo|namaste|good morning|good afternoon|good evening)"
    r"(?:[\s,!.?]+(?:how are you|how are you doing|what's up|what is up|kaise ho|kaisi ho|kaise hain))*[\s,!.?]*$",
    re.IGNORECASE,
)
_HINGLISH_SMALL_TALK = re.compile(
    r"^(?:(?:aur|or)\s+)?(?:(?:batao|bataye)\s+)?(?:kya\s+)?"
    r"(?:haal|hal)(?:\s*(?:chaal|chal))?(?:\s+(?:hai|hain|ho))?"
    r"(?:\s+(?:aur\s+)?(?:batao|bataye))?[\s,!.?]*$",
    re.IGNORECASE,
)
_MATH_OR_APTITUDE = re.compile(
    r"\b(?:aptitude|calculate|compute|solve|equation|algebra|arithmetic|probability|"
    r"percentage|ratio|average speed|find (?:its |the )?(?:speed|distance|time|value)|"
    r"train travels?|work rate|mixture problem)\b",
    re.IGNORECASE,
)
_CURRENT_FACT = re.compile(
    r"\b(?:current|latest|recent|today|yesterday|this week|this month|right now|202[5-9])\b",
    re.IGNORECASE,
)
_FACTUAL_CUES = re.compile(
    r"\b(?:current affairs?|latest|recent|today|yesterday|this week|this month|this year|right now|"
    r"histor(?:y|ical)|scientific|science|politic(?:s|al)|constitution(?:al)?|amendment|facts?|fact-check|"
    r"evidence|source|research|verify|verified|kathak|mercury|polar ice|who|what|when|where|which|why|how|"
    r"is|are|was|were|did|does|tell me about|explain|batao|samjhao|kya|kaun|kab|kyun|kaise)\b",
    re.IGNORECASE,
)


def latest_user_text(messages) -> str:
    for message in reversed(messages):
        if isinstance(message, HumanMessage) and isinstance(message.content, str):
            return message.content
    return ""


def tool_choice_for_user_text(text: str, messages=()) -> str | None:
    if _NO_SEARCH.search(text):
        return "none"
    if _GREETING.fullmatch(text.strip()) or _HINGLISH_SMALL_TALK.fullmatch(text.strip()):
        return "none"
    if _MATH_OR_APTITUDE.search(text) and not _CURRENT_FACT.search(text):
        return "none"
    # Once a search result exists for this turn, let the model formulate its answer without another search.
    turn_start = max(
        (index for index, message in enumerate(messages) if isinstance(message, HumanMessage)),
        default=-1,
    )
    if turn_start >= 0 and any(
        isinstance(message, ToolMessage) and message.name == "web_search"
        for message in messages[turn_start + 1 :]
    ):
        return "none"
    if "?" in text or _FACTUAL_CUES.search(text):
        return "required"
    return None


def _is_required_tool_call_failure(error: BaseException) -> bool:
    if not isinstance(error, APIStatusError) or error.status_code != 400:
        return False
    body = getattr(error, "body", None)
    details = body.get("error", body) if isinstance(body, dict) else None
    return isinstance(details, dict) and details.get("code") == "tool_use_failed"


class SearchPolicyMiddleware(AgentMiddleware):
    """Force search for factual verification, and suppress it for greetings/user opt-outs."""

    async def awrap_model_call(self, request: ModelRequest, handler) -> ModelResponse:
        messages = request.state.get("messages") if request.state else None
        if not messages:
            messages = request.messages
        text = latest_user_text(messages)
        choice = tool_choice_for_user_text(text, messages)
        if choice is not None:
            request = request.override(tool_choice=choice)
        try:
            return await handler(request)
        except Exception as exc:
            if choice != "required" or not _is_required_tool_call_failure(exc):
                raise
            logger.warning(
                "Groq rejected required tool routing; retrying once with automatic tool choice",
                extra=log_context(
                    operation="chatbot_tool_routing",
                    category="provider_tool_use",
                    exception_class=type(exc).__name__,
                    http_status=exc.status_code,
                    fallback_attempt=1,
                ),
            )
            # The provider rejected the request before any tool call was returned, so
            # this bounded fallback cannot duplicate a completed search.
            fallback = await handler(request.override(tool_choice="auto"))
            result = getattr(fallback, "result", None)
            messages = result if isinstance(result, (list, tuple)) else [result]
            if not any(getattr(message, "tool_calls", None) for message in messages):
                raise ProviderToolUseFailure("The required search tool was not selected") from exc
            return fallback
