"""Lightweight deterministic search routing that honors explicit user restrictions."""

import re
import logging
from uuid import uuid4

from langchain.agents.middleware import AgentMiddleware
from langchain.agents.middleware.types import ModelRequest, ModelResponse
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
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
_CASUAL_CHAT = re.compile(
    r"^(?:how are you(?: doing)?|how's it going|what's up|what is up|who are you|what's your name|"
    r"what is your name|tell me about yourself|introduce yourself|describe yourself|what do you do|"
    r"nice to meet you|how (?:is|was) your day|(?:i'm|i am|im)\s+(?:fine|good|great|doing well|okay|ok)"
    r"(?:[\s,]+(?:thanks?|thank you|and you|how are you))*|kya haal(?: chaal)? hai|kya hal(?: chal)? hai|"
    r"(?:(?:okay|ok|acha|achha|aur|or)\s+)*(?:(?:batao|bataye)\s+)?"
    r"(?:(?:tum|aap)\s+)?(?:kaise|kaisa|kaisi|kese|kesi)\s+(?:ho|hai|hain)"
    r"(?:\s+(?:tum|aap|bhai|yaar|dost))*)[\s,!.?]*$",
    re.IGNORECASE,
)
_HINGLISH_SMALL_TALK = re.compile(
    r"^(?:(?:aur|or)\s+)?(?:(?:batao|bataye)\s+)?(?:kya\s+)?"
    r"(?:haal|hal)(?:\s*(?:chaal|chal))?(?:\s+(?:hai|hain|ho))?"
    r"(?:\s+(?:aur\s+)?(?:batao|bataye))?[\s,!.?]*$",
    re.IGNORECASE,
)
_FAREWELL = re.compile(
    r"^(?:bye|goodbye|good\s+bye|see\s+you(?:\s+later)?|take\s+care|alvida|"
    r"khuda\s+hafiz|phir\s+milte\s+hain|chalo\s+milte\s+hain)"
    r"(?:[,\s]+(?:and\s+)?take\s+care)?[\s,!.?]*$",
    re.IGNORECASE,
)
_INTRODUCTION = re.compile(
    r"^(?:(?:hi|hello|hey|namaste)[,\s]+)?(?:my name is|i am|i'm|mera naam)\s+"
    r"[\w'-]+(?:\s+(?:hai|hoon|hun))?[\s!.]*$|"
    r"^(?:main|mein)\s+[\w'-]+\s+(?:hoon|hun|hai)[\s!.]*$",
    re.IGNORECASE,
)
_CONVERSATION_MEMORY = re.compile(
    r"\b(?:what|which)\b.{0,35}\b(?:did|have)\s+(?:i|we)\b.{0,30}\b(?:mention|say|ask|tell|write|choose|decide)\b",
    re.IGNORECASE,
)
_EXPLICIT_SEARCH = re.compile(
    r"\b(?:search|look\s+up|browse|google|find\s+(?:sources?|information))\b",
    re.IGNORECASE,
)
_MATH_OR_APTITUDE = re.compile(
    r"\b(?:aptitude|calculate|compute|solve|equation|algebra|arithmetic|probability|"
    r"percentage|ratio|average speed|find (?:its |the )?(?:speed|distance|time|value)|"
    r"train travels?|work rate|mixture problem)\b",
    re.IGNORECASE,
)
_CURRENT_FACT = re.compile(
    r"\b(?:current|latest|recent|today|yesterday|this week|this month|this year|right now|"
    r"news|updates?|aaj|abhi|haal hi|is hafte|202[5-9])\b",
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
    normalized = text.strip()
    if (
        _GREETING.fullmatch(normalized)
        or _CASUAL_CHAT.fullmatch(normalized)
        or _HINGLISH_SMALL_TALK.fullmatch(normalized)
        or _FAREWELL.fullmatch(normalized)
        or _INTRODUCTION.fullmatch(normalized)
    ):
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
    if _EXPLICIT_SEARCH.search(text):
        return "auto"
    if _CONVERSATION_MEMORY.search(text):
        return "none"
    if _MATH_OR_APTITUDE.search(text) and not _CURRENT_FACT.search(text):
        return "none"
    if "?" in text or _FACTUAL_CUES.search(text):
        return "required"
    # The only registered tool is web search. Keep ordinary conversation out
    # of the model's automatic tool-selection path.
    return "none"


def _tool_choice_conflict(error: BaseException) -> str | None:
    if not isinstance(error, APIStatusError) or error.status_code != 400:
        return None
    body = getattr(error, "body", None)
    details = body.get("error", body) if isinstance(body, dict) else None
    if not isinstance(details, dict) or details.get("code") != "tool_use_failed":
        return None
    message = details.get("message")
    if not isinstance(message, str):
        return None
    normalized = " ".join(message.split()).casefold()
    if normalized == "tool choice is required, but model did not call a tool":
        return "required_without_call"
    if normalized == "tool choice is none, but model called a tool":
        return "none_with_call"
    return None


async def _retry_tool_choice_conflict(
    request: ModelRequest,
    handler,
    error: BaseException,
    choice: str | None,
) -> ModelResponse:
    conflict = _tool_choice_conflict(error)
    if conflict is None or (conflict == "required_without_call" and choice != "required"):
        raise error
    if conflict == "none_with_call" and choice != "none":
        raise error
    logger.warning(
        "Groq rejected tool routing; retrying once with a compatible tool configuration",
        extra=log_context(
            operation="chatbot_tool_routing",
            category="provider_tool_use",
            exception_class=type(error).__name__,
            http_status=error.status_code,
            routing_conflict=conflict,
            fallback_attempt=1,
        ),
    )
    # Required factual search gets one automatic retry. For a "none" conflict,
    # remove the tools so the retry can only produce a conversational answer.
    fallback_request = (
        request.override(tool_choice="auto")
        if conflict == "required_without_call"
        else request.override(tools=[], tool_choice=None)
    )
    try:
        fallback = await handler(fallback_request)
    except Exception as fallback_exc:
        logger.warning(
            "Groq tool-routing fallback failed",
            extra=log_context(
                operation="chatbot_tool_routing",
                category="fallback_failure",
                exception_class=type(fallback_exc).__name__,
                routing_conflict=conflict,
                fallback_attempt=1,
            ),
        )
        raise fallback_exc from error
    result = getattr(fallback, "result", None)
    result_messages = result if isinstance(result, (list, tuple)) else [result]
    has_tool_call = any(getattr(message, "tool_calls", None) for message in result_messages)
    if conflict == "required_without_call" and not has_tool_call:
        raise ProviderToolUseFailure("The required search tool was not selected") from error
    if conflict == "none_with_call" and has_tool_call:
        raise ProviderToolUseFailure("The model attempted a tool call when tools were disabled") from error
    return fallback


class SearchPolicyMiddleware(AgentMiddleware):
    """Force search for factual verification, and suppress it for greetings/user opt-outs."""

    async def awrap_model_call(self, request: ModelRequest, handler) -> ModelResponse:
        messages = request.state.get("messages") if request.state else None
        if not messages:
            messages = request.messages
        text = latest_user_text(messages)
        choice = tool_choice_for_user_text(text, messages)
        if choice == "required":
            search_tool = next(
                (tool for tool in request.tools if getattr(tool, "name", None) == "web_search"),
                None,
            )
            if search_tool is None:
                raise ProviderToolUseFailure("Required factual verification tool is unavailable")
            tool_call_id = f"verified-search-{uuid4().hex}"
            try:
                search_result = await search_tool.ainvoke({"query": text})
            except Exception as exc:
                raise ProviderToolUseFailure("Factual verification search failed") from exc

            tool_call_message = AIMessage(
                content="",
                tool_calls=[{
                    "name": "web_search",
                    "args": {"query": text},
                    "id": tool_call_id,
                    "type": "tool_call",
                }],
            )
            tool_result_message = ToolMessage(
                content=str(search_result),
                name="web_search",
                tool_call_id=tool_call_id,
            )
            synthesis_request = request.override(
                messages=[*request.messages, tool_call_message, tool_result_message],
                tools=[],
                tool_choice=None,
            )
            response = await handler(synthesis_request)
            response_messages = getattr(response, "result", None)
            if not isinstance(response_messages, list) or not response_messages:
                raise ProviderToolUseFailure("Factual answer generation failed after search")
            if any(getattr(message, "tool_calls", None) for message in response_messages):
                raise ProviderToolUseFailure("The model attempted another tool call after factual verification")
            return ModelResponse(
                result=[tool_call_message, tool_result_message, *response_messages],
                structured_response=getattr(response, "structured_response", None),
            )

        if choice is not None:
            request = request.override(tool_choice=choice)
        try:
            response = await handler(request)
        except Exception as exc:
            return await _retry_tool_choice_conflict(request, handler, exc, choice)
        if choice == "auto" and _EXPLICIT_SEARCH.search(text):
            result = getattr(response, "result", None)
            result_messages = result if isinstance(result, (list, tuple)) else [result]
            if not any(
                isinstance(call, dict) and call.get("name") == "web_search"
                for message in result_messages
                for call in (getattr(message, "tool_calls", None) or [])
            ):
                raise ProviderToolUseFailure("The explicit search tool was not selected")
        return response
