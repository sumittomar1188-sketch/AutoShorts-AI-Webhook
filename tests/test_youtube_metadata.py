from types import SimpleNamespace

import pytest

from telegram_ai_agent.stories import youtube_metadata as module


def valid_metadata():
    return {
        "title": "The {Lost} Letter", "description": "A story with escaped \"quotes\" and {braces}.",
        "hashtags": ["#Story", "#AutoShortsAI"], "tags": ["story", "fiction"],
        "category_id": "24", "language": "English", "thumbnail_text": "The Letter",
        "audience_classification": "general",
    }


def test_metadata_parser_accepts_fence_and_surrounding_text():
    import json
    response = SimpleNamespace(content=f"Metadata:\n```json\n{json.dumps(valid_metadata())}\n```",
                               response_metadata={"finish_reason": "stop"})
    assert module._parse(response).title == "The {Lost} Letter"


def test_metadata_parser_handles_escaped_braces_and_quotes():
    import json
    value = valid_metadata()
    response = SimpleNamespace(content=json.dumps(value), response_metadata={"finish_reason": "stop"})
    assert module._parse(response).description == value["description"]


def test_metadata_parser_ignores_json_like_braces_inside_string_values():
    import json
    value = valid_metadata()
    value["description"] = 'A fictional story; embedded literal: {"title":"not a second object"}.'
    response = SimpleNamespace(content=json.dumps(value), response_metadata={"finish_reason": "stop"})
    parsed = module._parse(response)
    assert parsed.description == value["description"]


def test_metadata_parser_normalizes_expected_field_and_type_variations():
    import json
    value = valid_metadata()
    value = {
        "Title": value["title"], "Description": value["description"],
        "Hashtags": "AutoShortsAI, Story", "Tags": "story, fiction",
        "Category ID": 24, "Language": "en", "Thumbnail Text": value["thumbnail_text"],
        "Audience": "general audience",
    }
    response = SimpleNamespace(content=f"Result follows: ```json\n{json.dumps(value)}\n```",
                               response_metadata={"finish_reason": "stop"})
    parsed = module._parse(response, expected_language="English")
    assert parsed.category_id == "24"
    assert parsed.language == "English"
    assert parsed.hashtags == ["#AutoShortsAI", "#Story"]
    assert parsed.tags == ["story", "fiction"]
    assert parsed.audience_classification == "general"


@pytest.mark.parametrize("value", ["not json", '{"title":"x",}', '{"title":"bad", "description":"x"}'])
def test_metadata_parser_rejects_malformed_or_invalid_schema(value):
    response = SimpleNamespace(content=value, response_metadata={"finish_reason": "stop"})
    with pytest.raises(ValueError):
        module._parse(response)


def test_metadata_parser_rejects_truncated_generation():
    response = SimpleNamespace(content="{}", response_metadata={"finish_reason": "length"})
    with pytest.raises(ValueError, match="truncated"):
        module._parse(response)


@pytest.mark.asyncio
async def test_metadata_repair_is_single_bounded_attempt(monkeypatch):
    import json
    calls = []
    answers = ["not-json", json.dumps(valid_metadata())]

    class Model:
        async def ainvoke(self, prompt):
            calls.append(prompt)
            return SimpleNamespace(content=answers.pop(0), response_metadata={"finish_reason": "stop"})

    monkeypatch.setattr(module, "_make_model", lambda _settings: Model())
    monkeypatch.setattr(module, "get_shared_groq_semaphore", lambda *_args: None)
    monkeypatch.setattr(module, "get_shared_groq_cooldown", lambda *_args: None)

    async def retry(operation, **_kwargs):
        return await operation()

    monkeypatch.setattr(module, "call_with_groq_retries", retry)
    settings = SimpleNamespace(
        groq_model="model", groq_max_concurrent_requests=1, groq_max_retries=1,
        groq_retry_base_seconds=0.1, groq_retry_max_seconds=1,
        groq_max_inline_retry_after_seconds=1,
    )
    result = await module.generate_youtube_metadata(settings, story="Exact story", topic="A topic",
                                                    genre="drama", language="English")
    assert result["title"] == valid_metadata()["title"]
    assert len(calls) == 2
    assert "failed validation" in calls[1]


@pytest.mark.asyncio
async def test_metadata_repair_failure_uses_safe_fallback_after_two_model_calls(monkeypatch, caplog):
    calls = []

    class Model:
        async def ainvoke(self, prompt):
            calls.append(prompt)
            return SimpleNamespace(content="{}", response_metadata={"finish_reason": "stop"})

    monkeypatch.setattr(module, "_make_model", lambda _settings: Model())
    monkeypatch.setattr(module, "get_shared_groq_semaphore", lambda *_args: None)
    monkeypatch.setattr(module, "get_shared_groq_cooldown", lambda *_args: None)
    monkeypatch.setattr(module, "call_with_groq_retries", lambda operation, **_kwargs: operation())
    settings = SimpleNamespace(
        groq_model="model", groq_max_concurrent_requests=1, groq_max_retries=1,
        groq_retry_base_seconds=0.1, groq_retry_max_seconds=1,
        groq_max_inline_retry_after_seconds=1,
    )
    result = await module.generate_youtube_metadata(
        settings, story="story", topic="Moonlit bridge", genre="drama", language="English",
    )
    assert len(calls) == 2
    parsed = module.YouTubeMetadata.model_validate(result)
    assert parsed.title == "Moonlit bridge"
    assert parsed.audience_classification == "uncertain"
    assert parsed.category_id == "22"
    assert "fictional story" in parsed.tags
    assert "https://" not in parsed.description
    fallback_log = next(record for record in caplog.records
                        if record.getMessage() == "YouTube metadata using deterministic safe fallback")
    assert fallback_log.audience_classification == "uncertain"
    assert "story" not in fallback_log.__dict__


@pytest.mark.asyncio
async def test_groq_cooldown_is_propagated_without_metadata_fallback(monkeypatch):
    from telegram_ai_agent.agents.groq_cooldown import GroqCooldownActive

    class Model:
        async def ainvoke(self, _prompt):
            raise AssertionError("cooldown must be raised before model invocation")

    async def retry(_operation, **_kwargs):
        raise GroqCooldownActive(761, limit_type="TPM")

    monkeypatch.setattr(module, "_make_model", lambda _settings: Model())
    monkeypatch.setattr(module, "get_shared_groq_semaphore", lambda *_args: None)
    monkeypatch.setattr(module, "get_shared_groq_cooldown", lambda *_args: None)
    monkeypatch.setattr(module, "call_with_groq_retries", retry)
    settings = SimpleNamespace(
        groq_model="model", groq_max_concurrent_requests=1, groq_max_retries=1,
        groq_retry_base_seconds=0.1, groq_retry_max_seconds=1,
        groq_max_inline_retry_after_seconds=1,
    )
    with pytest.raises(GroqCooldownActive) as raised:
        await module.generate_youtube_metadata(
            settings, story="persisted story", topic="topic", genre="drama", language="English",
        )
    assert raised.value.retry_after_seconds == 761
