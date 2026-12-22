import asyncio
import json
import logging
import random
import re
from typing import Any

import aiohttp
from langchain_core.tools import tool
from langchain_core.tools import ToolException
from langchain_tavily import TavilySearch

from telegram_ai_agent.config import Settings
from telegram_ai_agent.observability import log_context

logger = logging.getLogger(__name__)


def _search_error_diagnostics(error: Exception) -> dict[str, Any]:
    status = getattr(error, "status", None) or getattr(error, "status_code", None)
    if not isinstance(status, int):
        # langchain-tavily currently raises a plain Exception("Error 401: ...")
        # for non-200 responses, so only extract the numeric status from its text.
        match = re.search(r"\bError\s+(\d{3})\s*:", str(error), re.IGNORECASE)
        status = int(match.group(1)) if match else None

    if isinstance(error, (TimeoutError, asyncio.TimeoutError)):
        category = "timeout"
    elif isinstance(error, json.JSONDecodeError):
        category = "malformed_response"
    elif status in {401, 403}:
        category = "authentication"
    elif status == 429:
        category = "rate_limit"
    elif isinstance(status, int) and 500 <= status <= 599:
        category = "server_error"
    elif isinstance(status, int) and 400 <= status <= 499:
        category = "request_rejected"
    elif isinstance(error, aiohttp.ClientError):
        category = "network_error"
    elif isinstance(error, RuntimeError):
        category = "invalid_results"
    else:
        category = "unexpected_error"
    return {
        "operation": "tavily_search",
        "category": category,
        "exception_class": type(error).__name__,
        **({"http_status": status} if isinstance(status, int) else {}),
    }


def _search_retryable(error: Exception) -> bool:
    diagnostics = _search_error_diagnostics(error)
    return diagnostics["category"] in {"timeout", "network_error", "rate_limit", "server_error"}


def _compact_results(raw_results, max_chars: int) -> tuple[list[dict[str, str]], str]:
    if isinstance(raw_results, dict):
        if "error" in raw_results:
            error = raw_results["error"]
            if isinstance(error, Exception):
                raise error
            raise RuntimeError(f"Tavily search error ({type(error).__name__})")
        results = raw_results.get("results", [])
    elif isinstance(raw_results, list):
        results = raw_results
    else:
        raise RuntimeError("Tavily returned an unexpected response type")

    if not results:
        raise RuntimeError("Tavily returned no results")
    compact = [
        {
            "title": str(result.get("title", ""))[:200],
            "url": str(result.get("url", ""))[:1000],
            "content": str(result.get("content", ""))[:max_chars],
        }
        for result in results
        if isinstance(result, dict) and result.get("url")
    ]
    if not compact:
        raise RuntimeError("Tavily returned results without source URLs")
    return compact, json.dumps(compact, ensure_ascii=False)


def build_tools(settings: Settings) -> list:
    tavily = TavilySearch(
        max_results=settings.tavily_max_results,
        tavily_api_key=settings.tavily_api_key.get_secret_value(),
        include_answer=False,
        include_raw_content=False,
        search_depth="basic",
    )

    @tool("web_search")
    async def web_search(query: str) -> str:
        """Search the web for recent or verifiable facts. Returns summaries and source URLs."""
        logger.info("Tavily search started")
        for attempt in range(settings.tavily_max_retries + 1):
            try:
                raw_results = await asyncio.wait_for(
                    tavily.ainvoke({"query": query}), timeout=settings.tavily_timeout_seconds
                )
                compact, serialized = _compact_results(raw_results, settings.tavily_result_max_chars)
                logger.info("Tavily search succeeded result_count=%d", len(compact))
                return serialized
            except Exception as exc:
                if attempt < settings.tavily_max_retries and _search_retryable(exc):
                    delay = random.uniform(0.15, 0.45 * (attempt + 1))
                    logger.warning(
                        "Tavily search transient failure",
                        extra=log_context(
                            **_search_error_diagnostics(exc),
                            retry=attempt + 1,
                            max_retries=settings.tavily_max_retries,
                            delay_seconds=round(delay, 2),
                        ),
                    )
                    await asyncio.sleep(delay)
                    continue
                logger.warning(
                    "Tavily search failed",
                    extra=log_context(**_search_error_diagnostics(exc)),
                )
                # ToolException is rendered as an error tool result; no synthetic result or URL is supplied.
                raise ToolException("Tavily search failed. No search results are available; do not cite any.") from exc
        raise ToolException("Tavily search failed. No search results are available; do not cite any.")

    return [web_search]
