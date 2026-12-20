import asyncio
import json

import pytest
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langgraph.checkpoint.memory import InMemorySaver
from pydantic import Field, SecretStr

from telegram_ai_agent.config import Settings
from telegram_ai_agent.stories.requests import detect_language, parse_story_request
from telegram_ai_agent.stories.workflow import (
    _parse_emotion_json,
    build_duration_targets,
    build_story_workflow,
    count_story_words,
    estimate_duration_seconds,
)


class StoryTestModel(BaseChatModel):
    observed: list[list] = Field(default_factory=list)
    scenario: str = "valid"
    story_calls: int = 0
    emotion_calls: int = 0
    preset_story: str = ""

    @property
    def _llm_type(self):
        return "story-test"

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        user = str(messages[-1].content)
        return self._result(user)

    async def _agenerate(self, messages, stop=None, run_manager=None, **kwargs):
        self.observed.append(messages)
        prompt = str(messages[-1].content)
        if "Analyze the generated story" in prompt:
            self.emotion_calls += 1
            if self.scenario == "emotion_timeout":
                raise TimeoutError("synthetic emotion-analysis timeout")
            if self.scenario in {"emotion_invalid_then_valid", "emotion_invalid_always"}:
                if self.scenario == "emotion_invalid_always" or self.emotion_calls == 1:
                    return ChatResult(generations=[ChatGeneration(message=AIMessage(
                        content=json.dumps({"dominant_emotion": "joy", "confidence": "not-a-number"})
                    ))])
                return self._result(prompt)
            if self.scenario == "invalid_emotion_once" and self.emotion_calls == 1:
                return ChatResult(generations=[ChatGeneration(message=AIMessage(content="not json"))])
            if self.scenario == "invalid_emotion_language_once" and self.emotion_calls == 1:
                return self._result(prompt.replace("Use Hindi in Devanagari", "Use English"))
            return self._result(prompt)
        self.story_calls += 1
        short_story = "The monkey found a silver key beside the bridge before the storm reached the village below at dusk."
        if self.scenario == "truncated_one_minute":
            content = "The monkey helps a bird. " * 26
            return ChatResult(generations=[ChatGeneration(message=AIMessage(
                content=content,
                response_metadata={"finish_reason": "length" if self.story_calls == 1 else "stop"},
            ))])
        if self.scenario == "empty_generation":
            return ChatResult(generations=[ChatGeneration(message=AIMessage(content=""))])
        if self.scenario == "empty_revision":
            content = short_story if self.story_calls == 1 else ""
            return ChatResult(generations=[ChatGeneration(message=AIMessage(content=content))])
        if self.scenario in {"emotion_invalid_then_valid", "emotion_invalid_always"} and self.preset_story:
            return ChatResult(generations=[ChatGeneration(message=AIMessage(content=self.preset_story))])
        if self.scenario == "truncated_revision":
            content = short_story if self.story_calls == 1 else "The monkey entered the dark orchard and heard a bell beneath the river. " * 12
            return ChatResult(generations=[ChatGeneration(message=AIMessage(
                content=content,
                response_metadata={"finish_reason": "stop" if self.story_calls == 1 else "length"},
            ))])
        if self.scenario == "overlong_then_short_valid":
            content = (
                _complete_horror_monkey_story() + " The villagers continued celebrating beside the river until nightfall. " * 6
                if self.story_calls == 1 else _complete_horror_monkey_story()
            )
            return ChatResult(generations=[ChatGeneration(message=AIMessage(content=content))])
        if self.scenario == "empty_correction":
            content = "A monkey walked through the forest and searched for home. " * 45 if self.story_calls == 1 else ""
            return ChatResult(generations=[ChatGeneration(message=AIMessage(content=content))])
        if self.scenario == "invalid_correction":
            content = (
                "Ek bandar tha aur dost ghar gaye. " * 45
                if self.story_calls == 1 else "The monkey walked home and found his friends waiting. " * 45
            )
            return ChatResult(generations=[ChatGeneration(message=AIMessage(content=content))])
        if self.scenario == "always_18":
            return ChatResult(generations=[ChatGeneration(message=AIMessage(
                content="The monkey found a silver key beside the bridge before the storm reached the village below at dusk.",
                usage_metadata={"input_tokens": 42, "output_tokens": 700, "total_tokens": 742},
                response_metadata={"finish_reason": "length"},
            ))])
        if self.scenario == "short_18_then_complete":
            if self.story_calls <= 2:
                return ChatResult(generations=[ChatGeneration(message=AIMessage(
                    content=short_story,
                    usage_metadata={"input_tokens": 42, "output_tokens": 700, "total_tokens": 742},
                    response_metadata={"finish_reason": "length"},
                ))])
            complete_story = _complete_horror_monkey_story()
            return ChatResult(generations=[ChatGeneration(message=AIMessage(
                content=complete_story,
                usage_metadata={"input_tokens": 90, "output_tokens": 1250, "total_tokens": 1340},
                response_metadata={"finish_reason": "stop"},
            ))])
        if self.scenario == "one_minute":
            return ChatResult(generations=[ChatGeneration(message=AIMessage(content="Mother and child share kindness. " * 26))])
        if self.scenario == "one_minute_monkey":
            return ChatResult(generations=[ChatGeneration(message=AIMessage(content="The monkey helps a bird. " * 26))])
        if self.scenario == "one_second_en":
            return ChatResult(generations=[ChatGeneration(message=AIMessage(content="The fox won."))])
        if self.scenario == "one_second_hi":
            return ChatResult(generations=[ChatGeneration(message=AIMessage(content="माँ ने बचाया।"))])
        if self.scenario == "hindi_story":
            return ChatResult(generations=[ChatGeneration(message=AIMessage(content="माँ ने चुड़ैल को देखा। " * 52))])
        if self.scenario == "hinglish_revision":
            hindi_line = "\u092e\u093e\u0901 \u0928\u0947 \u0905\u092a\u0928\u0947 \u092c\u091a\u094d\u091a\u0947 \u0915\u094b \u0938\u0941\u0930\u0915\u094d\u0937\u093f\u0924 \u0918\u0930 \u092a\u0939\u0941\u0901\u091a\u093e\u092f\u093e\u0964 "
            content = hindi_line * (2 if self.story_calls == 1 else 11)
            if self.story_calls > 1:
                content += "okay. " * 7
            return ChatResult(generations=[ChatGeneration(message=AIMessage(content=content))])
        if self.scenario == "hindi_correction":
            if self.story_calls == 1:
                return ChatResult(generations=[ChatGeneration(message=AIMessage(content="A journey begins. " + "wonderful " * 280))])
            return ChatResult(generations=[ChatGeneration(message=AIMessage(content="कहानी " * 312))])
        if self.scenario == "roman_hindi_correction":
            if self.story_calls == 1:
                return ChatResult(generations=[ChatGeneration(message=AIMessage(content="Ek bandar tha " + "aur dost " * 140))])
            return ChatResult(generations=[ChatGeneration(message=AIMessage(content="कहानी " * 312))])
        if self.scenario == "invalid_emotion_language_once":
            if self.story_calls == 1:
                return ChatResult(generations=[ChatGeneration(message=AIMessage(content="A journey begins. " + "wonderful " * 280))])
            return ChatResult(generations=[ChatGeneration(message=AIMessage(content="कहानी " * 312))])
        if self.scenario == "hindi_always_wrong":
            return ChatResult(generations=[ChatGeneration(message=AIMessage(content="A journey begins. " + "wonderful " * 280))])
        if self.scenario in {"short_then_valid", "always_short"}:
            if self.scenario == "always_short" or self.story_calls == 1:
                return ChatResult(generations=[ChatGeneration(message=AIMessage(content="A little story about a fox ends very soon."))])
        return self._result(prompt)

    @staticmethod
    def _result(prompt):
        if "Analyze the generated story" in prompt:
            value = {
                "dominant_emotion": "joy",
                "secondary_emotions": ["curiosity"],
                "emotion_timeline": [
                    {"stage": "opening", "emotion": "curiosity", "intensity": 0.4, "reason": "A new journey begins."},
                    {"stage": "middle", "emotion": "hope", "intensity": 0.7, "reason": "The character finds help."},
                    {"stage": "ending", "emotion": "joy", "intensity": 0.8, "reason": "The goal is reached."},
                ],
                "overall_tone": "warm",
                "audience_impact": "May leave readers encouraged.",
                "confidence": 0.85,
            }
            if "Use Hindi in Devanagari" in prompt:
                value = {
                    "dominant_emotion": "खुशी",
                    "secondary_emotions": ["जिज्ञासा"],
                    "emotion_timeline": [
                        {"stage": "आरंभ", "emotion": "जिज्ञासा", "intensity": 0.4, "reason": "एक नई यात्रा शुरू होती है।"},
                        {"stage": "मध्य", "emotion": "आशा", "intensity": 0.7, "reason": "नायक को सहायता मिलती है।"},
                        {"stage": "अंत", "emotion": "खुशी", "intensity": 0.8, "reason": "मित्र अपना लक्ष्य पाते हैं।"},
                    ],
                    "overall_tone": "स्नेहपूर्ण",
                    "audience_impact": "पाठक उत्साहित महसूस कर सकते हैं।",
                    "confidence": 0.85,
                }
            content = json.dumps(value)
        else:
            content = "A journey begins. " + "wonderful " * 317 + "The friends return home together."
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content=content))])


def _complete_horror_monkey_story():
    return " ".join([
        "At dusk Miko the monkey returned to the abandoned orchard where village lanterns had begun to flicker.",
        "He carried a silver key found beneath the bridge after hearing a bell ring under the river.",
        "His friends begged him to stay home because every year a shadow crossed the orchard before harvest moonrise.",
        "Inside the ruined house a tiny candle burned although every window had been sealed for decades.",
        "A portrait showed a woman holding the same key, and behind her stood a monkey wearing Miko's red scarf.",
        "The floorboards groaned upstairs, so Miko called out, pretending his voice was steadier than his shaking hands.",
        "A cold wind answered, carrying his name from the locked cellar and extinguishing the candle in one breath.",
        "When the key turned, the cellar door opened onto a staircase descending farther than the house could possibly reach.",
        "At the bottom he found a bell rope tied around a cracked mirror and a cage filled with glowing fireflies.",
        "The mirror showed the orchard above, where the shadow crept toward his friends gathered beside the village shrine.",
        "Miko understood the bell had trapped the shadow underground, while the mirror gave it a path back to moonlight.",
        "He pulled the rope, and the bell rang so loudly that dust fell like snow from the stone ceiling.",
        "The shadow surged from the mirror, but fireflies formed a bright ring that held it inside the cellar.",
        "Miko unlocked the cage and guided every firefly into the bell, where their light revealed the missing villagers' names.",
        "He spoke each name aloud, and warm voices answered from the mirror as the villagers found their way home.",
        "The shadow shrank into a harmless stain, then vanished when Miko placed the key beneath the old portrait.",
        "At sunrise his friends welcomed him back, and orchard bells rang only when someone wanted to celebrate.",
    ])


def make_settings(**overrides):
    return Settings(
        telegram_bot_token=SecretStr("test"),
        groq_api_key=SecretStr("test"),
        groq_model="llama-3.3-test",
        tavily_api_key=SecretStr("test"),
        database_url=SecretStr("postgresql://localhost/test"),
        groq_max_retries=0,
        **overrides,
    )


def test_story_model_has_independent_full_length_output_budget(monkeypatch):
    import langchain_groq

    captured = {}

    class FakeChatGroq:
        def __init__(self, **kwargs):
            captured.update(kwargs)

    monkeypatch.setattr(langchain_groq, "ChatGroq", FakeChatGroq)
    settings = make_settings(story_max_output_tokens=4096)
    from telegram_ai_agent.stories.workflow import _make_model

    _make_model(settings)

    assert captured["max_tokens"] == 4096
    assert settings.groq_max_output_tokens == 700


def test_response_extraction_keeps_all_text_blocks_and_ignores_reasoning():
    from telegram_ai_agent.stories.workflow import _response_text

    response = AIMessage(content=[
        {"type": "reasoning", "reasoning": "private internal reasoning"},
        {"type": "text", "text": "The monkey enters the orchard."},
        {"type": "text", "text": "The lanterns fade."},
    ])

    assert _response_text(response) == "The monkey enters the orchard.\nThe lanterns fade."
    assert "private internal reasoning" not in _response_text(response)


def test_story_request_parser_and_language_detection():
    assert parse_story_request("/story a monkey comedy").genre == "comedy"
    assert "monkey" in parse_story_request("/story a monkey comedy").topic
    assert parse_story_request("/story ek bandar ki horror kahani").language == "hi"
    assert parse_story_request("/story ek horror story about a haunted house").language == "hi"
    assert parse_story_request("/story a horror story about a haunted house").language == "en"
    assert detect_language("Write a comedy in Hindi").startswith("hi")
    assert detect_language("Please write this in English").startswith("en")
    assert detect_language("Tell me the story about the haunted house").startswith("en")
    assert detect_language("Mera friend is lost in a haunted house").startswith("hi")
    assert parse_story_request("/story 1 min ki only").requested_duration_seconds == 60
    compact = parse_story_request("/story 1min story about a mother")
    assert compact.requested_duration_seconds == 60
    assert compact.topic == "mother"
    requested = parse_story_request("/story 1 min story on mother")
    assert requested.requested_duration_seconds == 60
    assert requested.topic == "mother"


@pytest.mark.parametrize(
    ("request_text", "language", "style"),
    [
        ("\u092e\u093e\u0901 \u0915\u0940 \u0915\u0939\u093e\u0928\u0940", "hi", "hindi"),
        ("Mukesh aur uski wife par story banao.", "hi", "hinglish"),
        ("Write a story about Mukesh and his wife.", "en", "english"),
        ("Mukesh aur uski wife par story Hindi mein banao.", "hi", "hindi"),
        ("Please write this in Hindi: a story about Mukesh and his wife.", "hi", "hindi"),
        ("Ek ladka jungle mein kho gaya; story Hinglish mein.", "hi", "hinglish"),
        ("Mukesh aur uski wife par story English mein banao.", "en", "english"),
        ("Do not write in English; write in Hindi.", "hi", "hindi"),
    ],
)
def test_story_language_style_detection_and_explicit_overrides(request_text, language, style):
    parsed = parse_story_request(request_text)
    assert parsed.language == language
    assert parsed.language_style == style


def test_story_studio_combined_idea_and_instructions_select_explicit_language():
    # Story Studio combines its idea and additional instructions before parsing.
    parsed = parse_story_request("/story 60 seconds maa ki kahani\nHinglish mein likho")
    assert parsed.language == "hi"
    assert parsed.language_style == "hinglish"


def test_duration_estimate_and_emotion_schema_validation():
    text = "शब्द " * 210
    assert count_story_words(text) == 210
    assert estimate_duration_seconds(text, 105) == 120
    assert count_story_words("\u092e\u093e\u0901\u2014\u092c\u0947\u091f\u0940, \u092b\u093f\u0930 \u0915\u0939\u093e\u0928\u0940\u0964") == 4
    assert count_story_words("A short story, ends here!") == 5
    assert count_story_words("1.5 seconds; 2,000 people") == 4
    valid = {
        "dominant_emotion": "joy",
        "secondary_emotions": [],
        "emotion_timeline": [
            {"stage": "opening", "emotion": "curiosity", "intensity": 0.2, "reason": "Starts gently."},
            {"stage": "ending", "emotion": "joy", "intensity": 0.8, "reason": "Ends well."},
        ],
        "overall_tone": "warm",
        "audience_impact": "Encouraging.",
        "confidence": 0.8,
    }
    assert _parse_emotion_json(json.dumps(valid)).confidence == 0.8
    with pytest.raises(ValueError):
        _parse_emotion_json("not json")
    valid["confidence"] = 1.5
    with pytest.raises(ValueError):
        _parse_emotion_json(json.dumps(valid))


@pytest.mark.parametrize("duration", [1, 5, 30, 60, 120, 150])
@pytest.mark.parametrize(("language", "wpm"), [("en", 130), ("hi", 105)])
def test_duration_word_targets_use_the_same_rate_as_final_estimator(duration, language, wpm):
    targets = build_duration_targets(duration, wpm)
    assert targets["target_duration_seconds"] == duration
    assert 1 <= targets["duration_min_seconds"] <= targets["duration_max_seconds"] <= 150
    assert targets["target_min_words"] == (targets["duration_min_seconds"] * wpm + 59) // 60
    assert targets["target_max_words"] == targets["duration_max_seconds"] * wpm // 60
    assert targets["target_min_words"] <= targets["target_word_count"] <= targets["target_max_words"]
    for words in (targets["target_min_words"], targets["target_word_count"], targets["target_max_words"]):
        estimate = round(words * 60 / wpm)
        assert targets["duration_min_seconds"] <= estimate <= targets["duration_max_seconds"]
    if duration == 1:
        assert targets["target_min_words"] < 8
        assert targets["target_max_words"] < 8
    if language == "hi":
        assert estimate_duration_seconds("\u0915\u0939\u093e\u0928\u0940 " * wpm, wpm) == 60


@pytest.mark.parametrize("duration", [0, 151])
def test_duration_targets_reject_values_outside_supported_range(duration):
    with pytest.raises(ValueError, match="between 1 and 150"):
        build_duration_targets(duration, 130)


def test_story_language_validation_allows_names_numbers_and_borrowed_words():
    from telegram_ai_agent.stories.language import validate_story_language

    hindi = "आरव 2025 में स्कूल गया। " + "उसने अपने दोस्तों के साथ एक नई कहानी बनाई। " * 4
    assert validate_story_language(hindi, "hi").valid
    assert validate_story_language("Ek bandar tha aur uske dost ghar gaye", "hi").valid is False
    assert validate_story_language("The friends walked home together and shared a wonderful story " * 3, "en").valid
    assert validate_story_language("कहानी में दोस्त घर लौटे और खुश हुए " * 3, "en").valid is False


def test_hinglish_validation_keeps_devanagari_main_prose_and_allows_natural_expressions():
    from telegram_ai_agent.stories.language import validate_story_language

    mixed = (
        "\u092e\u093e\u0901 \u0928\u0947 \u0905\u092a\u0928\u0947 \u092c\u091a\u094d\u091a\u0947 \u0915\u094b \u0938\u0941\u0930\u0915\u094d\u0937\u093f\u0924 \u0918\u0930 \u092a\u0939\u0941\u0901\u091a\u093e\u092f\u093e " * 3
        + "Maa aur uski kahani. " * 3
        + "Don't worry, everything will be okay."
    )
    assert validate_story_language(mixed, "hi", min_prose_words=8).valid is False
    assert validate_story_language(mixed, "hi", min_prose_words=8, style="hinglish").valid is True
    roman_only = "Maa ne apne bachche ko safe ghar pahunchaya. " * 5
    assert validate_story_language(roman_only, "hi", style="hinglish").valid is False


@pytest.mark.asyncio
async def test_story_workflow_generates_validated_duration_and_isolates_users(monkeypatch):
    settings = make_settings()
    model = StoryTestModel()
    monkeypatch.setattr("telegram_ai_agent.stories.workflow._make_model", lambda unused: model)
    graph = build_story_workflow(settings, InMemorySaver())

    async def run(thread_id, topic):
        return await graph.ainvoke(
            {"request_text": topic, "topic": topic, "genre": "comedy", "language": "en"},
            config={"configurable": {"thread_id": thread_id}},
        )

    first, second = await asyncio.gather(
        run("story-user-a", "red fox in a library"),
        run("story-user-b", "blue whale in space"),
    )
    assert 135 <= first["estimated_duration_seconds"] <= 150
    assert 135 <= second["estimated_duration_seconds"] <= 150
    assert first["topic"] != second["topic"]
    assert first["target_duration_seconds"] == 150
    assert "Story" in first["response_text"]
    assert "Emotion analysis" in first["response_text"]
    prompts = [str(messages[-1].content) for messages in model.observed]
    assert any("red fox in a library" in prompt for prompt in prompts)
    assert any("blue whale in space" in prompt for prompt in prompts)


@pytest.mark.asyncio
async def test_duration_revision_is_bounded_and_emotion_output_is_validated(monkeypatch):
    settings = make_settings()
    settings.story_max_revision_attempts = 1
    model = StoryTestModel(scenario="short_then_valid")
    monkeypatch.setattr("telegram_ai_agent.stories.workflow._make_model", lambda unused: model)
    graph = build_story_workflow(settings, InMemorySaver())
    result = await graph.ainvoke(
        {"request_text": "a fox comedy", "topic": "a fox", "genre": "comedy", "language": "en"},
        config={"configurable": {"thread_id": "story-revision"}},
    )
    assert result["revision_count"] == 1
    assert 135 <= result["estimated_duration_seconds"] <= 150
    assert result["emotion_attempt_count"] == 1
    revision_prompt = next(
        str(messages[-1].content) for messages in model.observed
        if "Revise this complete story" in str(messages[-1].content)
    )
    assert "130 WPM" in revision_prompt
    assert "Add at least" in revision_prompt


@pytest.mark.asyncio
async def test_explicit_one_minute_request_is_enforced_instead_of_default_two_minutes(monkeypatch, caplog):
    caplog.set_level("INFO", logger="telegram_ai_agent.stories.workflow")
    settings = make_settings(story_max_revision_attempts=1)
    model = StoryTestModel(scenario="one_minute_monkey")
    monkeypatch.setattr("telegram_ai_agent.stories.workflow._make_model", lambda unused: model)
    graph = build_story_workflow(settings, InMemorySaver())
    result = await graph.ainvoke(
        {"request_text": "/story 1 min story on mother", "topic": "mother", "genre": "custom", "language": "en"},
        config={"configurable": {"thread_id": "story-one-minute"}},
    )
    assert result["requested_duration_seconds"] == 60
    assert result["duration_min_seconds"] == 54
    assert result["duration_max_seconds"] == 66
    assert result["estimated_duration_seconds"] == 60
    assert result["revision_count"] == 0
    assert model.story_calls == 1
    assert not any("Revise this complete story" in str(messages[-1].content) for messages in model.observed)
    generation_prompt = str(model.observed[0][-1].content)
    assert "Target narration: 60 seconds at 130 words per minute" in generation_prompt
    assert "Aim for 130 words" in generation_prompt
    duration_record = next(record for record in caplog.records if record.getMessage() == "Story duration estimated")
    assert duration_record.story_word_count == 130
    assert duration_record.words_per_minute == 130
    assert duration_record.duration_valid is True
    assert "Estimated narration:** 1 minute" in result["response_text"]
    assert "1 minutes" not in result["response_text"]


@pytest.mark.asyncio
async def test_truncated_initial_draft_is_revised_even_if_estimated_duration_is_in_range(monkeypatch):
    settings = make_settings(story_max_revision_attempts=1)
    model = StoryTestModel(scenario="truncated_one_minute")
    monkeypatch.setattr("telegram_ai_agent.stories.workflow._make_model", lambda unused: model)
    result = await build_story_workflow(settings, InMemorySaver()).ainvoke(
        {"request_text": "/story 1 min story on mother", "topic": "mother", "genre": "custom", "language": "en"},
        config={"configurable": {"thread_id": "truncated-in-range-story"}},
    )
    assert result["estimated_duration_seconds"] == 60
    assert result["revision_count"] == 1
    assert model.story_calls == 2
    assert result["draft_truncated"] is False


@pytest.mark.asyncio
async def test_optional_emotion_timeout_preserves_and_completes_validated_story(monkeypatch, caplog):
    caplog.set_level("ERROR", logger="telegram_ai_agent.stories.workflow")
    settings = make_settings(story_max_emotion_attempts=2)
    model = StoryTestModel(scenario="emotion_timeout")
    monkeypatch.setattr("telegram_ai_agent.stories.workflow._make_model", lambda unused: model)
    result = await build_story_workflow(settings, InMemorySaver()).ainvoke(
        {"request_text": "a fox comedy", "topic": "a fox", "genre": "comedy", "language": "en"},
        config={"configurable": {"thread_id": "optional-emotion-timeout"}},
    )
    assert result["draft"]
    assert result["emotion_analysis"] is None
    assert result["emotion_attempt_count"] == 2
    assert result["response_text"].startswith("**Story**")
    assert "Emotion analysis is unavailable" in result["response_text"]
    assert any(record.getMessage() == "Optional story emotion analysis failed; preserving the validated story"
               for record in caplog.records)


@pytest.mark.asyncio
async def test_emotion_schema_repair_is_bounded_and_preserves_60_second_story(monkeypatch):
    sentence = "A fox followed a lantern through the quiet forest and found a warm cottage beside the river."
    story = " ".join([sentence] * 7)
    model = StoryTestModel(scenario="emotion_invalid_then_valid", preset_story=story)
    settings = make_settings(story_max_revision_attempts=0, story_max_emotion_attempts=2)
    monkeypatch.setattr("telegram_ai_agent.stories.workflow._make_model", lambda unused: model)
    result = await build_story_workflow(settings, InMemorySaver()).ainvoke(
        {"request_text": "/story 60 seconds fox", "topic": "fox", "genre": "adventure", "language": "en"},
        config={"configurable": {"thread_id": "emotion-repair-60"}},
    )
    assert result["draft"] == story
    assert 54 <= result["estimated_duration_seconds"] <= 66
    assert result["emotion_analysis"]["confidence"] == 0.85
    assert model.emotion_calls == 2
    repair_prompt = str(model.observed[-1][-1].content)
    assert "Correct the required fields:" in repair_prompt
    assert "confidence" in repair_prompt


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("duration", "story"),
    [
        (60, " ".join(["A fox followed a lantern through the quiet forest and found a warm cottage beside the river."] * 7)),
        (150, " ".join(["A fox followed a lantern through the quiet forest and found a warm cottage beside the river."] * 18)),
    ],
)
async def test_exhausted_emotion_schema_validation_keeps_validated_story_and_reports_safe_fields(
    monkeypatch, caplog, duration, story,
):
    caplog.set_level("WARNING", logger="telegram_ai_agent.stories.workflow")
    model = StoryTestModel(scenario="emotion_invalid_always", preset_story=story)
    settings = make_settings(story_max_revision_attempts=0, story_max_emotion_attempts=2)
    monkeypatch.setattr("telegram_ai_agent.stories.workflow._make_model", lambda unused: model)
    result = await build_story_workflow(settings, InMemorySaver()).ainvoke(
        {"request_text": f"/story {duration} seconds fox", "topic": "fox", "genre": "adventure", "language": "en"},
        config={"configurable": {"thread_id": f"emotion-fallback-{duration}"}},
    )
    assert result["draft"] == story
    assert result["emotion_analysis"] is None
    assert 0 < result["estimated_duration_seconds"] <= 150
    assert "Emotion analysis is unavailable" in result["response_text"]
    assert model.emotion_calls == 2
    failure = next(record for record in caplog.records
                   if record.getMessage() == "Optional story emotion analysis failed; preserving the validated story")
    assert "confidence" in failure.validation_error_fields
    assert story not in caplog.text


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("request_text", "story"),
    [
        ("/story 60 seconds Hindi mein", " ".join(["एक माँ ने अपने बच्चे का हाथ पकड़ा और शाम को सुरक्षित घर लौट आई।"] * 7)),
        ("/story 60 seconds Hinglish mein", " ".join(["एक माँ ने कहा let's go, फिर दोनों रास्ते पर आगे बढ़े और साथ घर लौटे।"] * 6)),
        ("/story 60 seconds in English", " ".join(["A fox followed a lantern through the quiet forest and found a warm cottage beside the river."] * 7)),
    ],
)
async def test_failed_optional_emotion_analysis_does_not_rewrite_hindi_hinglish_or_english_story(
    monkeypatch, request_text, story,
):
    model = StoryTestModel(scenario="emotion_invalid_always", preset_story=story)
    settings = make_settings(story_max_revision_attempts=0, story_max_emotion_attempts=2)
    monkeypatch.setattr("telegram_ai_agent.stories.workflow._make_model", lambda unused: model)
    parsed = parse_story_request(request_text)
    result = await build_story_workflow(settings, InMemorySaver()).ainvoke(
        {"request_text": request_text, "topic": "mother", "genre": "family", "language": parsed.language},
        config={"configurable": {"thread_id": f"optional-emotion-language-{parsed.language}-{parsed.language_style}"}},
    )
    assert result["draft"] == story
    assert result["emotion_analysis"] is None
    assert result["language"] == parsed.language
    assert result["language_style"] == parsed.language_style


@pytest.mark.asyncio
async def test_observed_18_word_story_and_two_short_revisions_are_replaced_by_complete_150_second_story(
    monkeypatch, caplog
):
    caplog.set_level("INFO", logger="telegram_ai_agent.stories.workflow")
    short_story = "The monkey found a silver key beside the bridge before the storm reached the village below at dusk."
    assert count_story_words(short_story) == 18
    settings = make_settings(story_max_revision_attempts=2)
    model = StoryTestModel(scenario="short_18_then_complete")
    monkeypatch.setattr("telegram_ai_agent.stories.workflow._make_model", lambda unused: model)
    graph = build_story_workflow(settings, InMemorySaver())

    result = await graph.ainvoke(
        {
            "story_job_id": "story-fixture-18-word",
            "request_text": "/story horror monkey",
            "topic": "monkey",
            "genre": "horror",
            "language": "en",
        },
        config={"configurable": {"thread_id": "story-18-word-recovery"}},
    )

    final_count = count_story_words(result["draft"])
    assert result["requested_duration_seconds"] is None
    assert result["target_duration_seconds"] == 150
    assert result["duration_min_seconds"] == 135
    assert result["duration_max_seconds"] == 150
    assert 293 <= final_count <= 325
    assert result["estimated_duration_seconds"] == round(final_count * 60 / 130)
    assert result["revision_count"] == 2
    assert model.story_calls == 3
    assert "shadow" in result["draft"] and "sunrise" in result["draft"]
    assert "At dusk Miko" in result["draft"]

    revisions = [str(messages[-1].content) for messages in model.observed if "Revise this complete story" in str(messages[-1].content)]
    assert len(revisions) == 2
    assert all(short_story in prompt for prompt in revisions)
    assert "Add at least" in revisions[0]
    assert "story_word_count_before" in {key for record in caplog.records for key in record.__dict__}
    extracted = [record for record in caplog.records if record.getMessage() == "Story revision response extracted"]
    assert [record.story_word_count_before for record in extracted] == [18, 18]
    assert extracted[0].story_word_count_after == 18
    assert extracted[1].story_word_count_after == final_count
    assert extracted[0].story_text_updated is False
    assert extracted[1].story_text_updated is True
    assert extracted[-1].provider_completion_tokens == 1250
    assert extracted[-1].provider_response_content_chars == len(result["draft"])
    assert extracted[-1].provider_finish_reason == "stop"
    assert all(record.story_job_id == "story-fixture-18-word" for record in extracted)


@pytest.mark.asyncio
@pytest.mark.parametrize("scenario", ["empty_revision", "truncated_revision"])
async def test_rejected_revision_preserves_previous_story_and_uses_bounded_attempts(
    monkeypatch, caplog, scenario
):
    from telegram_ai_agent.stories.workflow import StoryWorkflowError

    caplog.set_level("INFO", logger="telegram_ai_agent.stories.workflow")
    model = StoryTestModel(scenario=scenario)
    monkeypatch.setattr("telegram_ai_agent.stories.workflow._make_model", lambda unused: model)
    graph = build_story_workflow(make_settings(story_max_revision_attempts=1), InMemorySaver())
    config = {"configurable": {"thread_id": f"rejected-{scenario}"}}

    with pytest.raises(StoryWorkflowError, match="duration_validation_exhausted_8_seconds"):
        await graph.ainvoke(
            {"request_text": "/story horror monkey", "topic": "monkey", "genre": "horror", "language": "en"},
            config=config,
        )

    saved_state = await graph.aget_state(config)
    validations = [record for record in caplog.records if record.getMessage() == "Story duration estimated"]
    revisions = [record for record in caplog.records if record.getMessage() == "Story revision response extracted"]
    assert model.story_calls == 2  # generation plus one configured revision
    assert count_story_words(saved_state.values["draft"]) == 18
    assert [record.story_word_count for record in validations] == [18, 18]
    assert revisions[0].story_text_updated is False
    if scenario == "empty_revision":
        assert revisions[0].story_word_count_after == 0
    else:
        assert revisions[0].provider_finish_reason == "length"
        assert revisions[0].story_word_count_after > 18


@pytest.mark.asyncio
async def test_shorter_valid_revision_is_accepted_when_it_reaches_the_duration_range(monkeypatch, caplog):
    caplog.set_level("INFO", logger="telegram_ai_agent.stories.workflow")
    model = StoryTestModel(scenario="overlong_then_short_valid")
    monkeypatch.setattr("telegram_ai_agent.stories.workflow._make_model", lambda unused: model)
    graph = build_story_workflow(make_settings(story_max_revision_attempts=1), InMemorySaver())

    result = await graph.ainvoke(
        {"request_text": "/story horror monkey", "topic": "monkey", "genre": "horror", "language": "en"},
        config={"configurable": {"thread_id": "shorter-valid-revision"}},
    )

    revision = next(record for record in caplog.records if record.getMessage() == "Story revision response extracted")
    assert revision.story_word_count_before > 325
    assert 293 <= revision.story_word_count_after <= 325
    assert revision.story_text_updated is True
    assert count_story_words(result["draft"]) == revision.story_word_count_after
    assert 135 <= result["estimated_duration_seconds"] <= 150


@pytest.mark.asyncio
async def test_initial_empty_generation_fails_before_language_correction(monkeypatch):
    from telegram_ai_agent.stories.workflow import StoryWorkflowError

    model = StoryTestModel(scenario="empty_generation")
    monkeypatch.setattr("telegram_ai_agent.stories.workflow._make_model", lambda unused: model)
    graph = build_story_workflow(make_settings(), InMemorySaver())

    with pytest.raises(StoryWorkflowError, match="empty_story_generation"):
        await graph.ainvoke(
            {"request_text": "/story horror monkey", "topic": "monkey", "genre": "horror", "language": "en"},
            config={"configurable": {"thread_id": "empty-initial-story"}},
        )

    assert model.story_calls == 1
    assert not any("Correct the story language" in str(messages[0].content) for messages in model.observed)


@pytest.mark.asyncio
@pytest.mark.parametrize("scenario,expected_words", [("empty_correction", 0), ("invalid_correction", 405)])
async def test_empty_or_invalid_language_correction_preserves_original_draft(
    monkeypatch, caplog, scenario, expected_words
):
    from telegram_ai_agent.stories.workflow import StoryWorkflowError

    caplog.set_level("INFO", logger="telegram_ai_agent.stories.workflow")
    model = StoryTestModel(scenario=scenario)
    monkeypatch.setattr("telegram_ai_agent.stories.workflow._make_model", lambda unused: model)
    graph = build_story_workflow(make_settings(story_max_language_correction_attempts=1), InMemorySaver())
    config = {"configurable": {"thread_id": f"correction-rejected-{scenario}"}}

    with pytest.raises(StoryWorkflowError, match="story_language_validation_exhausted") as error:
        await graph.ainvoke(
            {"request_text": "ek bandar ki kahani", "topic": "एक बंदर", "genre": "horror", "language": "hi"},
            config=config,
        )

    saved_state = await graph.aget_state(config)
    correction = next(
        record for record in caplog.records
        if record.getMessage() == "Story language correction response extracted"
    )
    assert correction.story_word_count_after == expected_words
    assert correction.story_text_updated is False
    assert error.value.diagnostics["language_correction_count"] == 1
    assert count_story_words(saved_state.values["draft"]) == correction.story_word_count_before
    assert model.story_calls == 2  # no unbounded correction retry


@pytest.mark.asyncio
async def test_two_18_word_revisions_remain_rejected_after_bounded_attempts(monkeypatch, caplog):
    from telegram_ai_agent.stories.workflow import StoryWorkflowError

    caplog.set_level("INFO", logger="telegram_ai_agent.stories.workflow")
    model = StoryTestModel(scenario="always_18")
    monkeypatch.setattr("telegram_ai_agent.stories.workflow._make_model", lambda unused: model)
    graph = build_story_workflow(make_settings(story_max_revision_attempts=2), InMemorySaver())

    with pytest.raises(StoryWorkflowError, match="duration_validation_exhausted_8_seconds"):
        await graph.ainvoke(
            {"request_text": "/story horror monkey", "topic": "monkey", "genre": "horror", "language": "en"},
            config={"configurable": {"thread_id": "story-stays-short"}},
        )

    assert model.story_calls == 3  # initial generation plus two bounded revisions
    extracted = [record for record in caplog.records if record.getMessage() == "Story revision response extracted"]
    validations = [record for record in caplog.records if record.getMessage() == "Story duration estimated"]
    assert len(extracted) == 2
    assert [record.story_word_count_before for record in extracted] == [18, 18]
    assert [record.story_word_count_after for record in extracted] == [18, 18]
    assert [record.story_word_count for record in validations] == [18, 18, 18]
    assert all(record.duration_valid is False for record in validations)


@pytest.mark.asyncio
async def test_60_second_duration_stays_within_exact_configured_word_range(monkeypatch):
    model = StoryTestModel(scenario="one_minute_monkey")
    monkeypatch.setattr("telegram_ai_agent.stories.workflow._make_model", lambda unused: model)
    result = await build_story_workflow(make_settings(), InMemorySaver()).ainvoke(
        {"request_text": "/story 60 seconds monkey", "topic": "monkey", "genre": "comedy", "language": "en"},
        config={"configurable": {"thread_id": "story-60-exact"}},
    )
    words = count_story_words(result["draft"])
    assert result["target_duration_seconds"] == 60
    assert (result["target_min_words"], result["target_max_words"]) == (117, 143)
    assert 117 <= words <= 143
    assert result["duration_min_seconds"] <= result["estimated_duration_seconds"] <= result["duration_max_seconds"]


@pytest.mark.asyncio
async def test_one_minute_comedy_monkey_request_keeps_its_topic_genre_and_duration(monkeypatch):
    settings = make_settings(story_max_revision_attempts=1)
    model = StoryTestModel(scenario="one_minute_monkey")
    monkeypatch.setattr("telegram_ai_agent.stories.workflow._make_model", lambda unused: model)
    graph = build_story_workflow(settings, InMemorySaver())
    result = await graph.ainvoke(
        {"request_text": "/story 1min comedy on monkey", "genre": "comedy", "topic": "monkey", "language": "en"},
        config={"configurable": {"thread_id": "one-minute-monkey"}},
    )
    assert result["genre"] == "comedy"
    assert result["topic"] == "monkey"
    assert result["requested_duration_seconds"] == 60
    assert result["estimated_duration_seconds"] == 60
    assert "monkey" in result["draft"]
    assert "Topic: monkey" in str(model.observed[0][-1].content)


@pytest.mark.asyncio
async def test_duration_failure_stops_after_revision_limit(monkeypatch):
    from telegram_ai_agent.stories.workflow import StoryWorkflowError

    settings = make_settings()
    settings.story_max_revision_attempts = 1
    model = StoryTestModel(scenario="always_short")
    monkeypatch.setattr("telegram_ai_agent.stories.workflow._make_model", lambda unused: model)
    graph = build_story_workflow(settings, InMemorySaver())
    with pytest.raises(StoryWorkflowError, match="duration_validation_exhausted"):
        await graph.ainvoke(
            {"request_text": "a fox comedy", "topic": "a fox", "genre": "comedy", "language": "en"},
            config={"configurable": {"thread_id": "story-revision-limit"}},
        )
    assert model.story_calls == 2
    assert "Add at least" in str(model.observed[-1][-1].content)
    assert "words to reach" in str(model.observed[-1][-1].content)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("scenario", "request_text", "language", "expected_seconds"),
    [
        ("one_second_en", "/story 1 second fox", "en", 1),
        ("one_second_hi", "/story 1 sec माँ की कहानी", "hi", 2),
    ],
)
async def test_micro_stories_are_not_blocked_by_fixed_language_word_floor(
    monkeypatch, scenario, request_text, language, expected_seconds
):
    model = StoryTestModel(scenario=scenario)
    monkeypatch.setattr("telegram_ai_agent.stories.workflow._make_model", lambda unused: model)
    graph = build_story_workflow(make_settings(), InMemorySaver())
    result = await graph.ainvoke(
        {"request_text": request_text, "genre": "custom", "language": language},
        config={"configurable": {"thread_id": "micro-" + scenario}},
    )
    assert result["estimated_duration_seconds"] == expected_seconds
    assert result["language_valid"] is True


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("story_request", "topic", "genre"),
    [
        ("/story 150 seconds maa ke bare mein kahani", "माँ का प्यार", "custom"),
        ("/story 150 seconds Hindi mein chudail ki horror kahani", "चुड़ैल का गाँव", "horror"),
    ],
)
async def test_hindi_mother_and_chudail_stories_follow_devanagari_rate(
    monkeypatch, story_request, topic, genre
):
    settings = make_settings(story_max_revision_attempts=1)
    model = StoryTestModel(scenario="hindi_story")
    monkeypatch.setattr("telegram_ai_agent.stories.workflow._make_model", lambda unused: model)
    graph = build_story_workflow(settings, InMemorySaver())
    language = parse_story_request(story_request).language
    result = await graph.ainvoke(
        {"request_text": story_request, "topic": topic, "genre": genre, "language": language},
        config={"configurable": {"thread_id": "hindi-special-" + genre}},
    )
    assert language == "hi"
    assert result["language_valid"] is True
    assert 135 <= result["estimated_duration_seconds"] <= 150
    assert "माँ" in result["draft"]


@pytest.mark.asyncio
async def test_invalid_emotion_json_gets_one_bounded_retry(monkeypatch):
    settings = make_settings()
    settings.story_max_emotion_attempts = 2
    model = StoryTestModel(scenario="invalid_emotion_once")
    monkeypatch.setattr("telegram_ai_agent.stories.workflow._make_model", lambda unused: model)
    graph = build_story_workflow(settings, InMemorySaver())
    result = await graph.ainvoke(
        {"request_text": "a fox comedy", "topic": "a fox", "genre": "comedy", "language": "en"},
        config={"configurable": {"thread_id": "story-emotion-retry"}},
    )
    assert result["emotion_attempt_count"] == 2
    assert model.emotion_calls == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("scenario", ["hindi_correction", "roman_hindi_correction"])
async def test_hindi_output_is_corrected_to_devanagari(monkeypatch, scenario, caplog):
    caplog.set_level("INFO", logger="telegram_ai_agent.stories.workflow")
    settings = make_settings(story_hindi_narration_wpm=130, story_max_revision_attempts=0)
    model = StoryTestModel(scenario=scenario)
    monkeypatch.setattr("telegram_ai_agent.stories.workflow._make_model", lambda unused: model)
    graph = build_story_workflow(settings, InMemorySaver())
    result = await graph.ainvoke(
        {"request_text": "ek bandar ki kahani", "topic": "एक बंदर की कहानी", "genre": "comedy", "language": "hi"},
        config={"configurable": {"thread_id": "story-hindi-" + scenario}},
    )
    from telegram_ai_agent.stories.language import validate_story_language

    assert result["language_correction_count"] == 1
    assert validate_story_language(result["draft"], "hi").valid
    assert "कहानी" in result["draft"]
    correction = next(
        record for record in caplog.records
        if record.getMessage() == "Story language correction response extracted"
    )
    assert correction.story_word_count_before > 0
    assert correction.story_word_count_after == count_story_words(result["draft"]) == 312
    assert correction.story_text_updated is True


@pytest.mark.asyncio
async def test_hinglish_style_is_preserved_in_generation_and_revision(monkeypatch):
    model = StoryTestModel(scenario="hinglish_revision")
    monkeypatch.setattr("telegram_ai_agent.stories.workflow._make_model", lambda unused: model)
    settings = make_settings(story_max_revision_attempts=1)
    graph = build_story_workflow(settings, InMemorySaver())
    request = "/story 60 seconds Hinglish mein mother story"
    parsed = parse_story_request(request)
    result = await graph.ainvoke(
        {"request_text": request, "topic": "mother", "genre": "custom", "language": parsed.language},
        config={"configurable": {"thread_id": "hinglish-revision-preserved"}},
    )

    assert result["language"] == "hi"
    assert result["language_style"] == "hinglish"
    assert result["revision_count"] == 1
    assert result["language_valid"] is True
    assert "Hinglish expressions" in str(model.observed[0][0].content)
    assert "retaining natural Hinglish expressions" in str(model.observed[1][-1].content)


@pytest.mark.asyncio
async def test_hinglish_style_is_preserved_during_language_correction(monkeypatch):
    model = StoryTestModel(scenario="hindi_correction")
    monkeypatch.setattr("telegram_ai_agent.stories.workflow._make_model", lambda unused: model)
    settings = make_settings(
        story_hindi_narration_wpm=130,
        story_max_revision_attempts=0,
        story_max_language_correction_attempts=1,
    )
    graph = build_story_workflow(settings, InMemorySaver())
    request = "/story 150 seconds Hinglish mein mother story"
    parsed = parse_story_request(request)
    result = await graph.ainvoke(
        {"request_text": request, "topic": "mother", "genre": "custom", "language": parsed.language},
        config={"configurable": {"thread_id": "hinglish-correction-preserved"}},
    )

    assert result["language_style"] == "hinglish"
    assert result["language_correction_count"] == 1
    correction_prompt = str(model.observed[1][-1].content)
    assert "retaining natural Hinglish expressions" in correction_prompt
    assert result["language_valid"] is True


@pytest.mark.asyncio
async def test_wrong_language_output_fails_after_correction_limit(monkeypatch):
    from telegram_ai_agent.stories.workflow import StoryWorkflowError

    settings = make_settings(story_max_language_correction_attempts=1)
    model = StoryTestModel(scenario="hindi_always_wrong")
    monkeypatch.setattr("telegram_ai_agent.stories.workflow._make_model", lambda unused: model)
    graph = build_story_workflow(settings, InMemorySaver())
    with pytest.raises(StoryWorkflowError, match="story_language_validation_exhausted"):
        await graph.ainvoke(
            {"request_text": "ek kahani", "topic": "एक कहानी", "genre": "custom", "language": "hi"},
            config={"configurable": {"thread_id": "story-wrong-language"}},
        )


@pytest.mark.asyncio
async def test_emotion_report_language_is_retried_to_match_story(monkeypatch):
    settings = make_settings(story_hindi_narration_wpm=130, story_max_revision_attempts=0)
    model = StoryTestModel(scenario="invalid_emotion_language_once")
    monkeypatch.setattr("telegram_ai_agent.stories.workflow._make_model", lambda unused: model)
    graph = build_story_workflow(settings, InMemorySaver())
    result = await graph.ainvoke(
        {"request_text": "ek bandar ki kahani", "topic": "बंदर की कहानी", "genre": "comedy", "language": "hi"},
        config={"configurable": {"thread_id": "story-emotion-language"}},
    )
    assert result["emotion_attempt_count"] == 2
    assert model.emotion_calls == 2
    assert "खुशी" == result["emotion_analysis"]["dominant_emotion"]

