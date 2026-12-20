"""Dedicated, duration-aware Story Agent LangGraph workflow."""

import asyncio
import logging
import re
from typing import Any, TypedDict

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import END, START, StateGraph
from langchain_core.messages.utils import count_tokens_approximately

from telegram_ai_agent.agents.checkpoint_diagnostics import CheckpointDiagnosticsProxy
from telegram_ai_agent.agents.groq_cooldown import get_shared_groq_cooldown, get_shared_groq_semaphore
from telegram_ai_agent.agents.groq_models import GPTOSSGroqChatModel, is_gpt_oss_model
from telegram_ai_agent.agents.reliability import call_with_groq_retries
from telegram_ai_agent.config import Settings
from telegram_ai_agent.observability import log_context
from telegram_ai_agent.stories.requests import (
    DEFAULT_STORY_DURATION_SECONDS,
    MAX_STORY_DURATION_SECONDS,
    MIN_STORY_DURATION_SECONDS,
    parse_story_request,
)
from telegram_ai_agent.stories.schemas import EmotionReport
from telegram_ai_agent.stories.language import validate_story_language

logger = logging.getLogger(__name__)


class StoryWorkflowError(RuntimeError):
    SAFE_DIAGNOSTIC_KEYS = {
        "language", "revision_count", "language_correction_count", "emotion_attempt_count",
        "estimated_duration_seconds", "requested_duration_seconds", "target_duration_seconds", "duration_min_seconds",
        "duration_max_seconds", "target_min_words", "target_max_words",
        "story_word_count_before", "story_word_count_after",
    }

    def __init__(self, code: str, *, diagnostics: dict[str, object] | None = None):
        if not re.fullmatch(r"[a-z0-9_]{1,100}", code):
            raise ValueError("Story workflow error code must be a safe identifier")
        self.code = code
        self.diagnostics = {
            key: value for key, value in (diagnostics or {}).items()
            if key in self.SAFE_DIAGNOSTIC_KEYS
            and (isinstance(value, (int, bool)) or value in {"en", "hi"})
        }
        super().__init__(code)


class StoryState(TypedDict, total=False):
    story_job_id: str
    correlation_id: str
    request_text: str
    forced_genre: str
    topic: str
    genre: str
    language: str
    language_style: str
    tone: str | None
    additional_instructions: str | None
    words_per_minute: int
    target_duration_seconds: int
    target_word_count: int
    target_min_words: int
    target_max_words: int
    requested_duration_seconds: int | None
    duration_min_seconds: int
    duration_max_seconds: int
    draft: str
    draft_truncated: bool
    estimated_duration_seconds: int
    revision_count: int
    language_correction_count: int
    language_valid: bool
    language_validation_reason: str
    emotion_attempt_count: int
    emotion_analysis: dict[str, Any] | None
    response_text: str


def count_story_words(story: str) -> int:
    """Count separated words across Devanagari, Latin text, and numeric tokens."""
    word = (
        r"[\u0900-\u097f]+(?:[\u0027\u2019-][\u0900-\u097f]+)*"
        r"|[A-Za-z]+(?:[\u0027\u2019-][A-Za-z]+)*|\d+(?:[.,]\d+)*"
    )
    return len(re.findall(word, story, flags=re.UNICODE))


def build_duration_targets(target_seconds: int, words_per_minute: int) -> dict[str, int]:
    """Build duration and word targets from the selected language speaking rate."""
    if not MIN_STORY_DURATION_SECONDS <= target_seconds <= MAX_STORY_DURATION_SECONDS:
        raise ValueError("Requested story duration must be between 1 and 150 seconds")
    if words_per_minute <= 0:
        raise ValueError("Narration speed must be positive")
    tolerance = max(1, round(target_seconds * 0.10))
    duration_min = max(MIN_STORY_DURATION_SECONDS, target_seconds - tolerance)
    duration_max = min(MAX_STORY_DURATION_SECONDS, target_seconds + tolerance)
    target_min_words = max(1, (duration_min * words_per_minute + 59) // 60)
    target_max_words = max(target_min_words, duration_max * words_per_minute // 60)
    target_word_count = round(target_seconds * words_per_minute / 60)
    target_word_count = min(target_max_words, max(target_min_words, target_word_count))
    return {
        "target_duration_seconds": target_seconds,
        "duration_min_seconds": duration_min,
        "duration_max_seconds": duration_max,
        "target_word_count": target_word_count,
        "target_min_words": target_min_words,
        "target_max_words": target_max_words,
        "words_per_minute": words_per_minute,
    }


def estimate_duration_seconds(story: str, words_per_minute: int) -> int:
    if words_per_minute <= 0:
        raise ValueError("Narration speed must be positive")
    return round(count_story_words(story) * 60 / words_per_minute)


def _response_text(response) -> str:
    content = getattr(response, "content", "")
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        blocks = []
        for block in content:
            if isinstance(block, str):
                blocks.append(block)
            elif isinstance(block, dict) and isinstance(block.get("text"), str):
                # Ignore reasoning, tool, and non-text blocks.
                blocks.append(block["text"])
        return "\n".join(blocks).strip()
    return ""


def _model_response_diagnostics(response, text: str) -> dict[str, object]:
    """Extract bounded metadata only; never include the generated text in logs."""
    fields: dict[str, object] = {"provider_response_content_chars": len(text)}
    usage = getattr(response, "usage_metadata", None)
    if isinstance(usage, dict):
        for output_name, input_name in (
            ("provider_prompt_tokens", "input_tokens"),
            ("provider_completion_tokens", "output_tokens"),
            ("provider_total_tokens", "total_tokens"),
        ):
            value = usage.get(input_name)
            if isinstance(value, int) and value >= 0:
                fields[output_name] = value
    metadata = getattr(response, "response_metadata", None)
    if isinstance(metadata, dict):
        token_usage = metadata.get("token_usage")
        if isinstance(token_usage, dict):
            for output_name, input_name in (
                ("provider_prompt_tokens", "prompt_tokens"),
                ("provider_completion_tokens", "completion_tokens"),
                ("provider_total_tokens", "total_tokens"),
            ):
                value = token_usage.get(input_name)
                if isinstance(value, int) and value >= 0:
                    fields.setdefault(output_name, value)
        finish_reason = metadata.get("finish_reason") or metadata.get("stop_reason")
        if isinstance(finish_reason, str) and finish_reason in {"stop", "length", "tool_calls", "content_filter"}:
            fields["provider_finish_reason"] = finish_reason
    return fields


def _response_finish_reason(response) -> str | None:
    metadata = getattr(response, "response_metadata", None)
    if not isinstance(metadata, dict):
        return None
    finish_reason = metadata.get("finish_reason") or metadata.get("stop_reason")
    return finish_reason if isinstance(finish_reason, str) else None


def _story_language_is_valid(text: str, state: StoryState) -> bool:
    minimum = min(8, max(1, state.get("target_min_words", 8)))
    return validate_story_language(
        text, state["language"], min_prose_words=minimum,
        style=state.get("language_style", "standard"),
    ).valid


def _duration_range_distance(duration_seconds: int, state: StoryState) -> int:
    if duration_seconds < state["duration_min_seconds"]:
        return state["duration_min_seconds"] - duration_seconds
    if duration_seconds > state["duration_max_seconds"]:
        return duration_seconds - state["duration_max_seconds"]
    return 0


def _parse_emotion_json(content: str) -> EmotionReport:
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", content.strip(), flags=re.IGNORECASE)
    start, end = cleaned.find("{"), cleaned.rfind("}")
    if start < 0 or end < start:
        raise ValueError("Emotion response did not contain JSON")
    return EmotionReport.model_validate_json(cleaned[start : end + 1])


def _safe_emotion_validation_fields(error: BaseException) -> tuple[str, ...]:
    """Return only schema paths, never rejected values or model/story text."""
    issues = getattr(error, "errors", None)
    if callable(issues):
        try:
            records = issues(include_input=False, include_context=False, include_url=False)
        except TypeError:
            records = issues()
        fields = []
        for issue in records[:8]:
            parts = [str(part) for part in issue.get("loc", ())]
            safe_parts = [part for part in parts if re.fullmatch(r"[A-Za-z0-9_]{1,64}", part)]
            if safe_parts:
                fields.append(".".join(safe_parts))
        return tuple(dict.fromkeys(fields))
    if "language" in str(error).casefold():
        return ("language_consistency",)
    return ()


def _validate_emotion_language(report: EmotionReport, language: str) -> bool:
    values = [report.dominant_emotion, *report.secondary_emotions, report.overall_tone, report.audience_impact]
    for moment in report.emotion_timeline:
        values.extend((moment.stage, moment.emotion, moment.reason))
    return validate_story_language(" ".join(values), language).valid


def format_story_report(state: StoryState) -> str:
    minutes, seconds = divmod(state["estimated_duration_seconds"], 60)
    if not state.get("emotion_analysis"):
        if state["language"] == "hi":
            duration = f"{minutes} मिनट {seconds} सेकंड" if seconds else f"{minutes} मिनट"
            return (
                f"**कहानी**\n\n{state['draft']}\n\n**अनुमानित वाचन अवधि:** {duration}\n\n"
                "_भावना विश्लेषण उपलब्ध नहीं है; मान्य कहानी पूरी है._"
            )
        duration = (
            f"{minutes} minute(s) {seconds} second(s)" if seconds else f"{minutes} minute(s)"
        )
        return (
            f"**Story**\n\n{state['draft']}\n\n**Estimated narration:** {duration}\n\n"
            "_Emotion analysis is unavailable; the validated story is complete._"
        )
    report = EmotionReport.model_validate(state["emotion_analysis"])
    timeline = "\n".join(
        f"- {moment.stage}: {moment.emotion} ({moment.intensity:.1f}) — {moment.reason}"
        for moment in report.emotion_timeline
    )
    secondary = ", ".join(report.secondary_emotions) or "none"
    if state["language"] == "hi":
        duration = f"{minutes} मिनट {seconds} सेकंड" if seconds else f"{minutes} मिनट"
        return (
            f"**कहानी**\n\n{state['draft']}\n\n**अनुमानित वाचन अवधि:** {duration}\n\n"
            f"**भावना विश्लेषण — मॉडल का अनुमान**\n- मुख्य भावना: {report.dominant_emotion}\n"
            f"- अन्य भावनाएँ: {secondary}\n- भावनात्मक क्रम:\n{timeline}\n"
            f"- दर्शकों पर संभावित प्रभाव: {report.audience_impact}\n"
            f"- अनुमान पर विश्वास: {report.confidence:.0%}\n\n_यह कहानी के पाठ पर आधारित मॉडल का अनुमान है._"
        )
    minute_label = "minute" if minutes == 1 else "minutes"
    second_label = "second" if seconds == 1 else "seconds"
    duration = (
        f"{minutes} {minute_label} {seconds} {second_label}"
        if seconds else f"{minutes} {minute_label}"
    )
    return (
        f"**Story**\n\n{state['draft']}\n\n**Estimated narration:** {duration}\n\n"
        f"**Emotion analysis — model estimate**\n- Dominant emotion: {report.dominant_emotion}\n"
        f"- Secondary emotions: {secondary}\n- Emotional progression:\n{timeline}\n"
        f"- Possible audience impact: {report.audience_impact}\n"
        f"- Confidence estimate: {report.confidence:.0%}\n\n_Emotion analysis is a model estimate._"
    )


def _make_model(settings: Settings):
    if is_gpt_oss_model(settings.groq_model):
        model_class = GPTOSSGroqChatModel
    else:
        from langchain_groq import ChatGroq

        model_class = ChatGroq
    return model_class(
        model=settings.groq_model,
        api_key=settings.groq_api_key.get_secret_value(),
        request_timeout=settings.llm_timeout_seconds,
        max_retries=0,
        max_tokens=settings.story_max_output_tokens,
    )


def build_story_workflow(settings: Settings, checkpointer):
    model = _make_model(settings)
    semaphore = get_shared_groq_semaphore(settings.groq_model, settings.groq_max_concurrent_requests)
    cooldown = get_shared_groq_cooldown(settings.groq_model)

    async def invoke(messages, operation):
        return await call_with_groq_retries(
            lambda: model.ainvoke(messages),
            max_retries=settings.groq_max_retries,
            base_delay_seconds=settings.groq_retry_base_seconds,
            max_delay_seconds=settings.groq_retry_max_seconds,
            operation_name=f"story_{operation}",
            model_id=settings.groq_model,
            estimated_input_tokens=count_tokens_approximately(messages),
            semaphore=semaphore,
            cooldown=cooldown,
            max_inline_retry_after_seconds=settings.groq_max_inline_retry_after_seconds,
            sensitive_texts=tuple(str(message.content) for message in messages),
        )

    async def parse_request(state):
        parsed = parse_story_request(state["request_text"], forced_genre=state.get("forced_genre"))
        return {
            "topic": state.get("topic") or parsed.topic,
            "genre": state.get("genre") or parsed.genre,
            "language": parsed.language,
            "language_style": parsed.language_style,
            "tone": state.get("tone") or parsed.tone,
            "requested_duration_seconds": parsed.requested_duration_seconds,
            "revision_count": 0,
            "language_correction_count": 0,
            "emotion_attempt_count": 0,
        }

    async def detect_language(state):
        # Re-detect only from this job's request. Genre never determines language.
        parsed = parse_story_request(state["request_text"])
        return {"language": parsed.language, "language_style": parsed.language_style}

    async def determine_requirements(state):
        wpm = settings.story_hindi_narration_wpm if state["language"] == "hi" else settings.story_english_narration_wpm
        requested = state.get("requested_duration_seconds")
        target = DEFAULT_STORY_DURATION_SECONDS if requested is None else requested
        if not MIN_STORY_DURATION_SECONDS <= target <= MAX_STORY_DURATION_SECONDS:
            raise StoryWorkflowError(
                "unsupported_story_duration",
                diagnostics={"requested_duration_seconds": target},
            )
        return build_duration_targets(target, wpm)

    async def generate_story(state):
        if state["language"] == "en":
            language_rule = "Write naturally in English."
        elif state.get("language_style") == "hinglish":
            language_rule = (
                "Write primarily in natural Hindi using Devanagari. Retain natural Hinglish expressions and common "
                "English phrases where they fit the character and context; do not force formal Hindi or English. "
                "Keep the main narration in Devanagari."
            )
        else:
            language_rule = "Write in natural Hindi using Devanagari; avoid unnecessary English mixing."
        if state["target_duration_seconds"] <= 15:
            shape_rule = "Write a complete, vivid micro-story with a clear change and ending; keep it as short as the word target requires. "
        else:
            shape_rule = "Write an original story with an engaging opening, clear setting, coherent progression, emotional development, meaningful climax, and satisfying ending. Avoid filler. "
        system = (
            "You are AutoShorts AI's Story Agent. " + shape_rule
            + "Respect the chosen genre and tone. Never return an outline, summary, teaser, or unfinished continuation. "
            "Write a complete standalone story with a satisfying ending, and return only the story. " + language_rule
        )
        user = (
            f"Topic: {state['topic']}\nGenre: {state['genre']}\nTone: {state.get('tone') or 'genre-appropriate'}\n"
            f"Additional instructions: {state.get('additional_instructions') or 'none'}\n"
            f"Target narration: {state['target_duration_seconds']} seconds at {state['words_per_minute']} words per minute. "
            f"Aim for {state['target_word_count']} words; acceptable range {state['target_min_words']} to "
            f"{state['target_max_words']} words. Do not stop before reaching this range."
        )
        response = await invoke([SystemMessage(content=system), HumanMessage(content=user)], "generation")
        draft = _response_text(response)
        if count_story_words(draft) == 0:
            raise StoryWorkflowError("empty_story_generation")
        truncated = _response_finish_reason(response) == "length"
        logger.info(
            "Story generation response extracted",
            extra=log_context(
                story_job_id=state.get("story_job_id"), story_stage="generation",
                extracted_story_word_count=count_story_words(draft),
                provider_response_truncated=truncated,
                **_model_response_diagnostics(response, draft),
            ),
        )
        return {"draft": draft, "draft_truncated": truncated}

    async def validate_language(state):
        validation = validate_story_language(
            state.get("draft", ""), state["language"],
            min_prose_words=min(8, max(1, state.get("target_min_words", 8))),
            style=state.get("language_style", "standard"),
        )
        return {
            "language_valid": validation.valid,
            "language_validation_reason": validation.reason,
        }

    def after_language_check(state):
        if count_story_words(state.get("draft", "")) == 0:
            raise StoryWorkflowError("empty_story_draft")
        if state.get("language_valid"):
            return "validate_duration"
        if state["language_correction_count"] < settings.story_max_language_correction_attempts:
            return "correct_language"
        return "language_failed"

    async def correct_language(state):
        original = state.get("draft", "")
        words_before = count_story_words(original)
        if words_before == 0:
            raise StoryWorkflowError("empty_story_before_language_correction")
        if state["language"] == "en":
            language_rule = "Rewrite the entire story in natural English. Keep names, numbers, plot, dialogue intent, and ending."
        elif state.get("language_style") == "hinglish":
            language_rule = (
                "Rewrite the story primarily in natural Hindi using Devanagari. Keep the main narration in Devanagari, "
                "while retaining natural Hinglish expressions, character voice, and common English phrases where they "
                "fit. Do not turn it into formal Hindi or English. Preserve names, plot, dialogue intent, and ending."
            )
        else:
            language_rule = (
                "Rewrite the entire story in natural Hindi using Devanagari. Keep proper names, numbers, necessary "
                "borrowed terms, plot, dialogue intent, and ending. Remove Romanized Hindi and unnecessary English."
            )
        prompt = (
            f"Output validation found: {state['language_validation_reason']}. {language_rule} "
            "Return only the complete corrected story.\n\nStory:\n" + original
        )
        response = await invoke(
            [SystemMessage(content="Correct the story language without changing its narrative."), HumanMessage(content=prompt)],
            "language_correction",
        )
        corrected = _response_text(response)
        words_after = count_story_words(corrected)
        duration_before = estimate_duration_seconds(original, state["words_per_minute"])
        duration_after = estimate_duration_seconds(corrected, state["words_per_minute"])
        correction_accepted = (
            words_after > 0
            and _response_finish_reason(response) != "length"
            and _story_language_is_valid(corrected, state)
            and _duration_range_distance(duration_after, state) <= _duration_range_distance(duration_before, state)
        )
        logger.info(
            "Story language correction response extracted",
            extra=log_context(
                story_job_id=state.get("story_job_id"), story_stage="language_correction",
                story_word_count_before=words_before, story_word_count_after=words_after,
                story_text_updated=correction_accepted and corrected != original,
                **_model_response_diagnostics(response, corrected),
            ),
        )
        return {
            "draft": corrected if correction_accepted else original,
            "language_correction_count": state["language_correction_count"] + 1,
        }

    async def language_failed(state):
        raise StoryWorkflowError(
            "story_language_validation_exhausted",
            diagnostics={
                "language": state.get("language"),
                "language_correction_count": state.get("language_correction_count"),
                "revision_count": state.get("revision_count"),
            },
        )

    async def validate_duration(state):
        word_count = count_story_words(state["draft"])
        duration = estimate_duration_seconds(state["draft"], state["words_per_minute"])
        accepted = state["duration_min_seconds"] <= duration <= state["duration_max_seconds"]
        logger.info(
            "Story duration estimated",
            extra=log_context(
                story_job_id=state.get("story_job_id"), story_stage="duration_validation",
                story_word_count=word_count,
                words_per_minute=state["words_per_minute"],
                target_duration_seconds=state["target_duration_seconds"],
                target_word_count=state["target_word_count"],
                target_min_words=state["target_min_words"],
                target_max_words=state["target_max_words"],
                duration_min_seconds=state["duration_min_seconds"],
                duration_max_seconds=state["duration_max_seconds"],
                estimated_duration_seconds=duration,
                duration_valid=accepted,
            ),
        )
        return {"estimated_duration_seconds": duration}

    def after_validation(state):
        duration = state["estimated_duration_seconds"]
        if state.get("draft_truncated") and state["revision_count"] < settings.story_max_revision_attempts:
            return "revise_story"
        if state.get("draft_truncated") and state["duration_min_seconds"] <= duration <= state["duration_max_seconds"]:
            return "incomplete_failed"
        if state["duration_min_seconds"] <= duration <= state["duration_max_seconds"]:
            return "emotion_analysis"
        if state["revision_count"] < settings.story_max_revision_attempts:
            return "revise_story"
        return "duration_failed"

    async def revise_story(state):
        if state["language"] == "en":
            language_rule = "Use English."
        elif state.get("language_style") == "hinglish":
            language_rule = (
                "Keep the main narration in Hindi using Devanagari, retaining natural Hinglish expressions and common "
                "English phrases where appropriate."
            )
        else:
            language_rule = "Use Hindi in Devanagari."
        current_words = count_story_words(state["draft"])
        missing_words = max(0, state["target_min_words"] - current_words)
        excess_words = max(0, current_words - state["target_max_words"])
        if missing_words:
            length_direction = (
                f"The draft has {current_words} words. Add at least {missing_words} words to reach "
                f"{state['target_min_words']} words by adding coherent story events, not filler."
            )
        elif excess_words:
            length_direction = f"The draft has {current_words} words. Remove at least {excess_words} words while preserving the plot."
        else:
            length_direction = f"The draft has {current_words} words and needs a small length adjustment."
        prompt = (
            f"Revise this complete story coherently to {state['target_min_words']}–{state['target_max_words']} words. "
            f"{length_direction} "
            f"so estimated narration is {state['duration_min_seconds']}–{state['duration_max_seconds']} "
            f"seconds at {state['words_per_minute']} WPM. Current estimate {state['estimated_duration_seconds']}s. "
            f"Preserve its core plot and satisfying ending. {language_rule}\n\n{state['draft']}"
        )
        response = await invoke([
            SystemMessage(content=(
                "Revise the entire story. Return only the complete revised story, not a summary, outline, or continuation."
            )),
            HumanMessage(content=prompt),
        ], "revision")
        revised = _response_text(response)
        words_after = count_story_words(revised)
        current_duration = estimate_duration_seconds(state["draft"], state["words_per_minute"])
        candidate_duration = estimate_duration_seconds(revised, state["words_per_minute"])
        candidate_in_duration_range = (
            state["duration_min_seconds"] <= candidate_duration <= state["duration_max_seconds"]
        )
        revision_accepted = (
            words_after > 0
            and _response_finish_reason(response) != "length"
            and _story_language_is_valid(revised, state)
            and (
                candidate_in_duration_range
                or _duration_range_distance(candidate_duration, state) < _duration_range_distance(current_duration, state)
            )
        )
        logger.info(
            "Story revision response extracted",
            extra=log_context(
                story_job_id=state.get("story_job_id"), story_stage="revision",
                revision_count=state["revision_count"] + 1,
                story_word_count_before=current_words, story_word_count_after=words_after,
                story_text_updated=revision_accepted and revised != state["draft"],
                **_model_response_diagnostics(response, revised),
            ),
        )
        return {
            "draft": revised if revision_accepted else state["draft"],
            "draft_truncated": False if revision_accepted else state.get("draft_truncated", False),
            "revision_count": state["revision_count"] + 1,
        }

    async def duration_failed(state):
        raise StoryWorkflowError(
            f"duration_validation_exhausted_{state['estimated_duration_seconds']}_seconds",
            diagnostics={key: state.get(key) for key in (
                "language", "revision_count", "estimated_duration_seconds", "requested_duration_seconds", "target_duration_seconds",
                "duration_min_seconds", "duration_max_seconds", "target_min_words", "target_max_words",
            )},
        )

    async def incomplete_failed(state):
        raise StoryWorkflowError(
            "story_generation_incomplete",
            diagnostics={
                "language": state.get("language"),
                "revision_count": state.get("revision_count"),
                "estimated_duration_seconds": state.get("estimated_duration_seconds"),
                "requested_duration_seconds": state.get("requested_duration_seconds"),
                "target_duration_seconds": state.get("target_duration_seconds"),
            },
        )

    async def emotion_analysis(state):
        language_rule = "Use Hindi in Devanagari for every text value." if state["language"] == "hi" else "Use English for every text value."
        prompt = (
            "Analyze the generated story below, not the original request. Return JSON only: dominant_emotion string, "
            "secondary_emotions string array, emotion_timeline array of 3 {stage, emotion, intensity 0..1, reason} "
            "objects, overall_tone string, audience_impact string, confidence 0..1. "
            f"{language_rule} This is an estimate, not an objective fact.\n\nStory:\n{state['draft']}"
        )
        last_error = None
        for attempt in range(settings.story_max_emotion_attempts):
            try:
                attempt_prompt = prompt
                if attempt:
                    fields = _safe_emotion_validation_fields(last_error) if last_error else ()
                    repair_hint = ("Your previous JSON response failed validation. Correct the required fields: "
                                   + (", ".join(fields) if fields else "match the declared JSON schema")
                                   + ". Return one complete JSON object only.")
                    attempt_prompt += "\n\n" + repair_hint
                response = await invoke([SystemMessage(content="You are a careful narrative emotion analyst. Output schema-valid JSON only."), HumanMessage(content=attempt_prompt)], "emotion_analysis")
                report = _parse_emotion_json(_response_text(response))
                if not _validate_emotion_language(report, state["language"]):
                    raise ValueError("Emotion report language does not match the story")
                return {"emotion_analysis": report.model_dump(), "emotion_attempt_count": attempt + 1}
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                last_error = exc
                fields = _safe_emotion_validation_fields(exc)
                logger.warning("Story emotion analysis attempt failed; retrying within the configured limit", extra={
                    "attempt": attempt + 1, "exception_class": type(exc).__name__,
                    "validation_error_fields": ",".join(fields)[:300] or None,
                })
        logger.error("Optional story emotion analysis failed; preserving the validated story", extra={
            "story_job_id": state.get("story_job_id"), "story_stage": "emotion_analysis",
            "attempt_count": settings.story_max_emotion_attempts,
            "exception_class": type(last_error).__name__ if last_error is not None else "UnknownError",
            "validation_error_fields": ",".join(_safe_emotion_validation_fields(last_error))[:300]
            if last_error is not None else None,
        })
        return {"emotion_analysis": None, "emotion_attempt_count": settings.story_max_emotion_attempts}

    async def format_response(state):
        return {"response_text": format_story_report(state)}

    graph = StateGraph(StoryState)
    for name, node in (
        ("parse_request", parse_request), ("detect_language", detect_language),
        ("determine_requirements", determine_requirements), ("generate_story", generate_story),
        ("validate_language", validate_language), ("correct_language", correct_language),
        ("language_failed", language_failed),
        ("validate_duration", validate_duration), ("revise_story", revise_story),
        ("duration_failed", duration_failed), ("incomplete_failed", incomplete_failed),
        ("emotion_analysis", emotion_analysis),
        ("format_response", format_response),
    ):
        graph.add_node(name, node)
    graph.add_edge(START, "parse_request")
    graph.add_edge("parse_request", "detect_language")
    graph.add_edge("detect_language", "determine_requirements")
    graph.add_edge("determine_requirements", "generate_story")
    graph.add_edge("generate_story", "validate_language")
    graph.add_conditional_edges("validate_language", after_language_check, {
        "validate_duration": "validate_duration",
        "correct_language": "correct_language",
        "language_failed": "language_failed",
    })
    graph.add_edge("correct_language", "validate_language")
    graph.add_edge("language_failed", END)
    graph.add_conditional_edges("validate_duration", after_validation, {
        "emotion_analysis": "emotion_analysis", "revise_story": "revise_story",
        "duration_failed": "duration_failed", "incomplete_failed": "incomplete_failed",
    })
    graph.add_edge("revise_story", "validate_language")
    graph.add_edge("duration_failed", END)
    graph.add_edge("incomplete_failed", END)
    graph.add_edge("emotion_analysis", "format_response")
    graph.add_edge("format_response", END)
    return graph.compile(checkpointer=CheckpointDiagnosticsProxy(checkpointer))
