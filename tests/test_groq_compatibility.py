import json

import httpx
import pytest
from langchain_core.messages import HumanMessage

from telegram_ai_agent.agents.groq_models import GPTOSSGroqChatModel, is_gpt_oss_model


def test_only_gpt_oss_model_ids_use_compatibility_adjustment():
    assert is_gpt_oss_model("openai/gpt-oss-20b")
    assert is_gpt_oss_model("openai/gpt-oss-120b")
    assert not is_gpt_oss_model("llama-3.3-70b-versatile")


@pytest.mark.asyncio
async def test_gpt_oss_payload_omits_provider_unsupported_reasoning_format():
    captured = {}

    async def transport(request):
        payload = json.loads(request.content)
        captured.update({key: value for key, value in payload.items() if key != "messages"})
        return httpx.Response(
            200,
            json={
                "id": "test-completion",
                "object": "chat.completion",
                "created": 1,
                "model": "openai/gpt-oss-20b",
                "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
            },
            request=request,
        )

    client = httpx.AsyncClient(transport=httpx.MockTransport(transport))
    model = GPTOSSGroqChatModel(
        model="openai/gpt-oss-20b",
        api_key="test-key-that-is-never-logged",
        max_tokens=700,
        max_retries=0,
        http_async_client=client,
    )
    try:
        result = await model.ainvoke([HumanMessage(content="safe diagnostic")])
    finally:
        await client.aclose()

    assert result.content == "ok"
    assert captured["model"] == "openai/gpt-oss-20b"
    assert captured["max_tokens"] == 700
    assert "reasoning_format" not in captured
    assert captured["reasoning_effort"] is None
