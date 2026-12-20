"""Bounded, schema-validated metadata generation for approved story videos."""
import json
import logging
import re
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from telegram_ai_agent.agents.groq_cooldown import get_shared_groq_cooldown, get_shared_groq_semaphore
from telegram_ai_agent.agents.reliability import call_with_groq_retries
from telegram_ai_agent.observability import log_context
from telegram_ai_agent.stories.video import _response_finish_reason, _response_text
from telegram_ai_agent.stories.workflow import _make_model

logger = logging.getLogger(__name__)

class YouTubeMetadata(BaseModel):
    model_config = ConfigDict(extra="forbid")
    title: str = Field(min_length=1, max_length=100)
    description: str = Field(min_length=1, max_length=5000)
    hashtags: list[str] = Field(min_length=1, max_length=15)
    tags: list[str] = Field(min_length=1, max_length=30)
    category_id: str = Field(pattern=r"^(1|22|23|24|27)$")
    language: str = Field(min_length=2, max_length=35)
    thumbnail_text: str = Field(min_length=1, max_length=100)
    audience_classification: Literal["general", "child_directed", "uncertain"]

    @field_validator("title", "description", "language", "thumbnail_text")
    @classmethod
    def no_controls_or_empty(cls, value):
        value = " ".join(value.split())
        if not value or any(ord(c) < 32 for c in value):
            raise ValueError("invalid metadata text")
        return value

    @field_validator("hashtags")
    @classmethod
    def valid_hashtags(cls, values):
        if any(not re.fullmatch(r"#[\w]{1,50}", item, flags=re.UNICODE) for item in values):
            raise ValueError("invalid hashtag")
        return list(dict.fromkeys(values))

    @field_validator("tags")
    @classmethod
    def valid_tags(cls, values):
        cleaned = [" ".join(str(item).split())[:100] for item in values]
        if any(not item for item in cleaned) or sum(len(item) for item in cleaned) > 450:
            raise ValueError("invalid tags")
        return list(dict.fromkeys(cleaned))


def validate_youtube_metadata(value: dict, *, expected_language: str | None = None) -> YouTubeMetadata:
    metadata = YouTubeMetadata.model_validate(_normalize_metadata(value))
    if expected_language is not None and metadata.language.casefold() != _canonical_language(expected_language).casefold():
        raise ValueError("language field must match the validated story language")
    return metadata


def _parse(response, *, expected_language: str | None = None) -> YouTubeMetadata:
    if _response_finish_reason(response) == "length":
        raise ValueError("metadata response truncated")
    text = _response_text(response).strip()
    decoder = json.JSONDecoder()
    candidates = []
    validation_errors = []
    for index in _json_object_starts(text):
        try:
            value, _ = decoder.raw_decode(text, index)
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict):
            try:
                candidates.append(validate_youtube_metadata(value, expected_language=expected_language))
            except Exception as exc:
                errors = getattr(exc, "errors", None)
                if callable(errors):
                    fields = errors(include_input=False, include_url=False)
                    locations = [".".join(map(str, issue.get("loc", ())))
                                 for issue in fields[:8]]
                    validation_errors.extend(locations)
                elif "language field" in str(exc).casefold():
                    validation_errors.append("language")
                continue
    if len(candidates) != 1:
        reason = ",".join(validation_errors[:8])[:300]
        raise ValueError("metadata must contain exactly one valid object" + (f": {reason}" if reason else ""))
    return candidates[0]


def _json_object_starts(text: str):
    """Yield opening braces outside JSON strings, respecting escaped quotes."""
    in_string = False
    escaped = False
    for index, char in enumerate(text):
        if in_string:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
        elif char == '"':
            in_string = True
        elif char == "{":
            yield index


def _normalize_metadata(value: dict) -> dict:
    """Normalize common JSON-output shape variations before strict validation."""
    aliases = {
        "hashtag": "hashtags", "hash_tags": "hashtags", "keywords": "tags",
        "keyword_tags": "tags", "categoryid": "category_id", "audience": "audience_classification",
        "thumbnail": "thumbnail_text", "thumbnailtext": "thumbnail_text",
    }
    normalized = {}
    for key, item in value.items():
        if not isinstance(key, str):
            normalized[key] = item
            continue
        folded = re.sub(r"[^a-z0-9_]", "", key.casefold())
        canonical = aliases.get(folded, folded)
        if canonical in normalized:
            raise ValueError("metadata contains duplicate normalized fields")
        normalized[canonical] = item

    category = normalized.get("category_id")
    if isinstance(category, int) and not isinstance(category, bool):
        normalized["category_id"] = str(category)
    elif isinstance(category, str):
        match = re.fullmatch(r"\s*(?:category\s*)?(\d{1,3})(?:\s*[-:].*)?\s*", category, re.I)
        if match:
            normalized["category_id"] = match.group(1)

    hashtags = normalized.get("hashtags")
    if isinstance(hashtags, str):
        if re.fullmatch(r"\s*#[\w]+(?:\s+#[\w]+)*\s*", hashtags, re.UNICODE):
            values = re.findall(r"#[\w]+", hashtags, re.UNICODE)
        else:
            values = [part.strip() for part in re.split(r"[,;\n]+", hashtags) if part.strip()]
        normalized["hashtags"] = [part if part.startswith("#") else f"#{part}" for part in values]

    tags = normalized.get("tags")
    if isinstance(tags, str):
        normalized["tags"] = [part.strip() for part in re.split(r"[,;\n]+", tags) if part.strip()]

    language = normalized.get("language")
    if isinstance(language, str):
        folded_language = " ".join(language.casefold().split())
        if folded_language in {"en", "eng", "english", "english (us)", "english (uk)"}:
            normalized["language"] = "English"
        elif folded_language in {"hi", "hindi", "hindi devanagari", "hindi (devanagari)", "hinglish"}:
            normalized["language"] = "Hindi"

    audience = normalized.get("audience_classification")
    if isinstance(audience, str):
        folded_audience = re.sub(r"[ -]+", "_", audience.strip().casefold())
        if folded_audience in {"general_audience", "general_audiences", "not_child_directed"}:
            normalized["audience_classification"] = "general"
        elif folded_audience in {"child_directed", "children", "made_for_kids", "child_focused"}:
            normalized["audience_classification"] = "child_directed"
        elif folded_audience in {"unknown", "mixed", "unsure", "uncertain_audience"}:
            normalized["audience_classification"] = "uncertain"
    return normalized


def _fallback_metadata(*, topic: str, genre: str, language: str) -> dict:
    """Build conservative metadata from persisted inputs only; never classify audience as general."""
    canonical_language = _canonical_language(language)

    def clean(value: str, limit: int) -> str:
        value = re.sub(r"https?://\S+", "", value, flags=re.I)
        value = " ".join("".join(ch for ch in value if ord(ch) >= 32).split())
        return value[:limit].strip()

    safe_topic = clean(topic, 100) or ("कहानी" if canonical_language == "Hindi" else "Story")
    safe_genre = clean(genre, 60)
    fallback_title = safe_topic
    description = (f"यह {safe_topic} पर आधारित एक काल्पनिक कहानी है।" if canonical_language == "Hindi"
                  else f"A fictional story about {safe_topic}.")
    genre_tag = clean(safe_genre, 80)
    tags = list(dict.fromkeys(item for item in ("fictional story", genre_tag, safe_topic) if item))[:3]
    hashtag_genre = re.sub(r"[^\w]", "", safe_genre, flags=re.UNICODE)[:50]
    hashtags = ["#AutoShortsAI", "#Story"]
    if hashtag_genre and hashtag_genre.casefold() not in {"story", "fiction"}:
        hashtags.append(f"#{hashtag_genre}")
    return YouTubeMetadata(
        title=fallback_title, description=description, hashtags=hashtags, tags=tags,
        category_id="22", language=canonical_language, thumbnail_text=fallback_title[:100],
        audience_classification="uncertain",
    ).model_dump()


def _canonical_language(language: str) -> str:
    language_key = language.casefold().strip()
    return ("Hindi" if language_key in {"hi", "hinglish"} or language_key.startswith("hindi")
            else "English")


def _safe_validation_code(error: BaseException) -> str:
    message = str(error).casefold()
    if "truncated" in message:
        return "metadata_response_truncated"
    if "language field" in message:
        return "metadata_language_mismatch"
    if "metadata must contain" in message:
        return "metadata_schema_validation_failed"
    return "metadata_validation_failed"


def _safe_validation_fields(error: BaseException) -> str | None:
    message = str(error)
    if ":" not in message:
        return "language" if "language field" in message.casefold() else None
    fields = []
    for value in re.split(r"[,\s]+", message.split(":", 1)[1]):
        value = value.strip(" .")
        if re.fullmatch(r"[A-Za-z0-9_.-]{1,80}", value):
            fields.append(value)
    return ",".join(dict.fromkeys(fields[:8])) or None


async def generate_youtube_metadata(settings, *, story: str, topic: str, genre: str, language: str) -> dict:
    model = _make_model(settings)
    schema = json.dumps(YouTubeMetadata.model_json_schema(), ensure_ascii=False)
    canonical_language = _canonical_language(language)
    prompt = (
        "Create accurate YouTube metadata for this exact fictional story video. Return one JSON object matching "
        f"this schema: {schema}. The language field must be exactly {canonical_language}. "
        "Title <=100 characters. Description <=5000 chars. "
        "Hashtags are strings beginning #. Tags are plain strings. category_id must be one of 1,22,23,24,27. "
        "Do not add URLs, citations, factual claims, events, characters, or promises absent from the story. "
        "Classify intended audience as general, child_directed, or uncertain using the entire story and its "
        "presentation: subject matter, child-directed language, child characters/activities, and intended audience. "
        "Do not infer child-directed solely from a family character or animation. Use uncertain if evidence is mixed. "
        "thumbnail_text is short text only; do not claim a thumbnail was generated.\n"
        f"Topic: {topic[:500]}\nGenre: {genre[:64]}\nStory:\n{story}"
    )
    semaphore = get_shared_groq_semaphore(settings.groq_model, settings.groq_max_concurrent_requests)
    cooldown = get_shared_groq_cooldown(settings.groq_model)

    async def invoke(text: str):
        return await call_with_groq_retries(
            lambda: model.ainvoke(text), max_retries=settings.groq_max_retries,
            base_delay_seconds=settings.groq_retry_base_seconds,
            max_delay_seconds=settings.groq_retry_max_seconds,
            operation_name="youtube_story_metadata", semaphore=semaphore, cooldown=cooldown,
            max_inline_retry_after_seconds=settings.groq_max_inline_retry_after_seconds,
            sensitive_texts=(story, topic, text), model_id=settings.groq_model,
        )

    response = await invoke(prompt)
    try:
        metadata = _parse(response, expected_language=canonical_language)
        return metadata.model_dump()
    except Exception as exc:
        # Exactly one validation repair; provider retries remain controlled by shared Groq policy.
        validation_code = _safe_validation_code(exc)
        logger.warning("YouTube metadata validation requested one bounded repair", extra=log_context(
            operation_name="youtube_story_metadata", validation_error_code=validation_code,
            validation_error_fields=_safe_validation_fields(exc),
        ))
        repair = (prompt + "\n\nYour previous result failed validation: " + str(exc)[:400] +
                 ". Return a complete corrected JSON object matching the same schema; no prose.")
        response = await invoke(repair)
        try:
            metadata = _parse(response, expected_language=canonical_language)
        except Exception as repair_error:
            logger.error("YouTube metadata bounded repair did not validate", extra=log_context(
                operation_name="youtube_story_metadata",
                validation_error_code=_safe_validation_code(repair_error),
                validation_error_fields=_safe_validation_fields(repair_error),
            ))
            fallback = _fallback_metadata(topic=topic, genre=genre, language=language)
            logger.warning("YouTube metadata using deterministic safe fallback", extra=log_context(
                operation_name="youtube_story_metadata", validation_error_code=_safe_validation_code(repair_error),
                validation_error_fields=_safe_validation_fields(repair_error),
                audience_classification="uncertain",
            ))
            return fallback
        return metadata.model_dump()
