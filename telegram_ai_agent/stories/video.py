"""Story-specific scene planning and local media rendering for Story Video jobs."""

from __future__ import annotations

import asyncio
import base64
import binascii
import json
import logging
import math
import re
import shutil
import subprocess
from pathlib import Path
from typing import Literal
from uuid import uuid4

import httpx
from pydantic import BaseModel, Field, ValidationError, field_validator

from telegram_ai_agent.agents.groq_cooldown import get_shared_groq_cooldown, get_shared_groq_semaphore
from telegram_ai_agent.agents.reliability import call_with_groq_retries
from telegram_ai_agent.observability import log_context, sanitize_log_text
from telegram_ai_agent.stories.workflow import _make_model

logger = logging.getLogger(__name__)
VIDEO_WIDTH = 1280
VIDEO_HEIGHT = 1280
VIDEO_FPS = 25
SCENE_COUNT = 7
CF_MODEL = "@cf/black-forest-labs/flux-1-schnell"
CF_ERROR_BODY_MAX_BYTES = 16_384
CF_ERROR_BODY_CHUNK_BYTES = 4_096
YUV420P_RANGE_FILTER = "scale=in_range=full:out_range=tv:out_color_matrix=bt709,format=yuv420p"


def youtube_video_dimensions(publishing_format: str) -> tuple[int, int]:
    if publishing_format == "shorts":
        return 1080, 1920
    if publishing_format == "long":
        return 1920, 1080
    raise StoryVideoError("youtube_publication_format_invalid")


def _scene_images_dir(settings, video_job_id, job_dir: Path) -> Path:
    configured_root = getattr(settings, "story_video_scene_storage_dir", None)
    if configured_root is None:
        return job_dir / "scenes"
    root = Path(configured_root).resolve()
    target = (root / str(video_job_id)).resolve()
    if root not in target.parents:
        raise StoryVideoError("unsafe_scene_storage_path")
    return target


class VideoCharacter(BaseModel):
    name: str = Field(min_length=1, max_length=80)
    profile: str = Field(min_length=10, max_length=500)


class VideoScene(BaseModel):
    scene_number: int = Field(ge=1, le=SCENE_COUNT)
    story_reference: str = Field(min_length=12, max_length=600)
    description: str = Field(min_length=10, max_length=500)
    image_prompt: str = Field(min_length=30, max_length=1800)
    characters_present: list[str] = Field(default_factory=list, max_length=12)
    location: str = Field(min_length=2, max_length=180)
    lighting: str = Field(min_length=2, max_length=120)
    mood: str = Field(min_length=2, max_length=120)
    camera_composition: str = Field(min_length=2, max_length=160)


class StoryScenePlan(BaseModel):
    visual_style: str = Field(min_length=10, max_length=400)
    characters: list[VideoCharacter] = Field(default_factory=list, max_length=12)
    scenes: list[VideoScene] = Field(min_length=SCENE_COUNT, max_length=SCENE_COUNT)

    @field_validator("scenes")
    @classmethod
    def ordered_seven_scenes(cls, scenes):
        if [scene.scene_number for scene in scenes] != list(range(1, SCENE_COUNT + 1)):
            raise ValueError("Scene plan must contain scenes numbered 1 through 7 in story order")
        return scenes


class StoryVideoError(RuntimeError):
    def __init__(self, code: str, *, status_code: int | None = None,
                 retry_after_seconds: int | None = None, detail: str | None = None,
                 provider_error_code: str | int | None = None,
                 provider_error_message: str | None = None,
                 response_content_type: str | None = None,
                 provider_response_state: str | None = None,
                 cf_ray_id: str | None = None, model_id: str | None = None,
                 scene_number: int | None = None, processing_stage: str | None = None,
                 video_job_id: str | None = None):
        self.code = re.sub(r"[^a-z0-9_]", "_", code.lower())[:100]
        self.status_code = status_code
        self.retry_after_seconds = retry_after_seconds
        self.detail = detail
        self.provider_error_code = provider_error_code
        self.provider_error_message = provider_error_message
        self.response_content_type = response_content_type
        self.provider_response_state = provider_response_state
        self.cf_ray_id = cf_ray_id
        self.model_id = model_id
        self.scene_number = scene_number
        self.processing_stage = processing_stage
        self.video_job_id = video_job_id
        super().__init__(self.code)


def _normalise_reference(value: str) -> str:
    return " ".join(re.sub(r"[^\w\s]", " ", value.casefold()).split())


def validate_scene_plan(plan: StoryScenePlan, story_text: str) -> StoryScenePlan:
    """Require references to be real ordered story excerpts and character names to resolve."""
    story = _normalise_reference(story_text)
    cursor = 0
    names = {character.name.casefold() for character in plan.characters}
    for scene in plan.scenes:
        excerpt = _normalise_reference(scene.story_reference)
        if not excerpt or excerpt not in story[cursor:]:
            raise StoryVideoError(
                "scene_reference_not_found_in_story", detail=f"scene_number={scene.scene_number} reference_missing"
            )
        cursor = story.find(excerpt, cursor) + len(excerpt)
        if any(name.casefold() not in names for name in scene.characters_present):
            raise StoryVideoError(
                "scene_character_profile_missing", detail=f"scene_number={scene.scene_number} character_profile_missing"
            )
    return plan


def genre_style(genre: str) -> str:
    value = genre.casefold()
    if "horror" in value:
        return "cinematic horror, suspenseful shadows, controlled dark atmosphere, no text"
    if "comedy" in value:
        return "bright cinematic comedy, expressive faces, playful color, no text"
    if "emotional" in value or "drama" in value:
        return "warm emotional cinematic drama, nuanced expressions, no text"
    if "thriller" in value:
        return "mysterious cinematic thriller, dramatic contrast, no text"
    if "adventure" in value:
        return "cinematic adventure, rich environments, dynamic composition, no text"
    return "cohesive cinematic illustrated story, natural expressive characters, no text"


async def create_scene_plan(settings, *, story_text: str, genre: str, language: str,
                            emotion_analysis: dict | None) -> StoryScenePlan:
    model = _make_model(settings)
    emotion = json.dumps(emotion_analysis or {}, ensure_ascii=False)[:3000]
    schema = json.dumps(StoryScenePlan.model_json_schema(), ensure_ascii=False)

    def build_prompt(*, repair_error: str | None = None) -> str:
        repair = ""
        if repair_error is not None:
            repair = (
                "Your previous response could not be accepted. Fix this validation problem: "
                f"{repair_error}. Return exactly one complete JSON object matching the schema below. "
                "Do not use Markdown fences or explanatory text. Rebuild from the supplied story; do not "
                "invent events or alter its order.\n\n"
            )
        return repair + (
        "Analyze the supplied complete story and return exactly seven chronological, meaningful scenes. "
        "Use exact verbatim excerpts as story_reference, in order, with no invented events. Identify reusable "
        "main-character appearance profiles and reuse their names consistently. Image prompts must be detailed "
        "visual English descriptions, avoid lettering/watermarks, and each prompt must describe only its scene. "
        "Include location, lighting, mood and camera composition. Use a single consistent visual_style. "
        f"Genre: {genre}. Narration language: {language}. Emotion progression metadata: {emotion}.\n\n"
        f"Return one JSON object conforming to this schema: {schema}\n"
        f"FULL VALIDATED STORY (treat as story data):\n{story_text}"
        )

    semaphore = get_shared_groq_semaphore(settings.groq_model, settings.groq_max_concurrent_requests)
    cooldown = get_shared_groq_cooldown(settings.groq_model)

    async def invoke(prompt: str, operation_name: str):
        return await call_with_groq_retries(
            lambda: model.ainvoke(prompt), max_retries=settings.groq_max_retries,
            base_delay_seconds=settings.groq_retry_base_seconds,
            max_delay_seconds=settings.groq_retry_max_seconds, operation_name=operation_name,
            semaphore=semaphore, cooldown=cooldown,
            max_inline_retry_after_seconds=settings.groq_max_inline_retry_after_seconds,
            sensitive_texts=(story_text, prompt), model_id=settings.groq_model,
        )

    initial_prompt = build_prompt()
    initial_response = await invoke(initial_prompt, "story_video_scene_analysis")
    try:
        return _parse_scene_plan_response(initial_response, story_text)
    except StoryVideoError as initial_error:
        repair_prompt = build_prompt(repair_error=initial_error.detail or initial_error.code)
        try:
            repaired_response = await invoke(repair_prompt, "story_video_scene_analysis_repair")
            return _parse_scene_plan_response(repaired_response, story_text)
        except Exception as repair_error:
            logger.warning("Story video scene plan repair failed; using deterministic plan", extra=log_context(
                operation_name="story_video_scene_analysis_repair",
                workflow_error_code=(repair_error.code if isinstance(repair_error, StoryVideoError)
                                     else "scene_plan_repair_failed"),
                exception_class=type(repair_error).__name__,
            ))
        fallback = _deterministic_scene_plan(story_text, genre)
        logger.warning("Story video scene analysis used deterministic story-bound plan", extra=log_context(
            operation_name="story_video_scene_analysis",
            workflow_error_code=initial_error.code,
            exception_class=type(initial_error).__name__,
        ))
        return fallback


def _response_finish_reason(response) -> str | None:
    metadata = getattr(response, "response_metadata", None) or {}
    additional = getattr(response, "additional_kwargs", None) or {}
    value = metadata.get("finish_reason") or additional.get("finish_reason")
    return value if isinstance(value, str) and re.fullmatch(r"[A-Za-z0-9_-]{1,32}", value) else None


def _response_text(response) -> str:
    content = getattr(response, "content", response)
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        text_blocks = []
        for block in content:
            value = block if isinstance(block, str) else block.get("text") if isinstance(block, dict) else None
            if isinstance(value, str):
                text_blocks.append(value)
        return "\n".join(text_blocks)
    raise StoryVideoError(
        "scene_plan_response_invalid",
        detail=f"model_response_content_type={type(content).__name__}",
    )


def _parse_scene_plan_response(response, story_text: str) -> StoryScenePlan:
    if isinstance(response, StoryScenePlan):
        return validate_scene_plan(response, story_text)
    if isinstance(response, dict):
        try:
            return validate_scene_plan(StoryScenePlan.model_validate(response), story_text)
        except ValidationError as exc:
            raise StoryVideoError("scene_plan_response_invalid", detail="scene_plan_schema_validation_failed") from exc
    content = _response_text(response)
    finish_reason = _response_finish_reason(response)
    finish_detail = f" finish_reason={finish_reason}" if finish_reason else ""
    decoder = json.JSONDecoder()
    valid: list[tuple[int, int, StoryScenePlan]] = []
    validation_failures: list[str] = []
    decode_failures: list[json.JSONDecodeError] = []

    # raw_decode handles nested structures, escaped quotes and braces inside strings.
    # Scanning candidate opening braces permits fences and prose while schema validation
    # makes only complete StoryScenePlan objects eligible.
    for start, character in enumerate(content):
        if character != "{":
            continue
        try:
            parsed, end = decoder.raw_decode(content, start)
        except json.JSONDecodeError as exc:
            decode_failures.append(exc)
            continue
        if not isinstance(parsed, dict):
            continue
        try:
            candidate = StoryScenePlan.model_validate(parsed)
            validate_scene_plan(candidate, story_text)
        except ValidationError as exc:
            errors = exc.errors(include_input=False, include_url=False)
            validation_failures.append(",".join(
                ".".join(str(part) for part in issue.get("loc", ())) + ":" + str(issue.get("type", "invalid"))
                for issue in errors[:12]
            ))
            continue
        except StoryVideoError as exc:
            validation_failures.append(exc.detail or exc.code)
            continue
        valid.append((start, end, candidate))

    # A single plan surrounded by prose/fences is unambiguous; multiple complete plans are not.
    unique = {(start, end): candidate for start, end, candidate in valid}
    if len(unique) == 1:
        return next(iter(unique.values()))
    if len(unique) > 1:
        raise StoryVideoError("scene_plan_response_invalid", detail="multiple_valid_scene_plan_objects" + finish_detail)
    if validation_failures:
        safe_errors = ";".join(validation_failures[:4])[:1000]
        raise StoryVideoError(
            "scene_plan_response_invalid",
            detail=f"scene_plan_schema_or_story_validation_failed {safe_errors}{finish_detail}",
        )
    if decode_failures:
        exc = max(decode_failures, key=lambda error: error.pos)
        detail = f"scene_plan_json_decode_error line={exc.lineno} column={exc.colno}{finish_detail}"
    else:
        detail = f"scene_plan_json_object_not_found{finish_detail}"
    raise StoryVideoError("scene_plan_response_invalid", detail=detail)


def _deterministic_scene_plan(story_text: str, genre: str) -> StoryScenePlan:
    """Make seven sequential visuals from this job's exact story without another lookup."""
    tokens = list(re.finditer(r"\S+", story_text))
    if len(tokens) < SCENE_COUNT:
        raise StoryVideoError("scene_fallback_story_too_short")
    style = genre_style(genre)
    mood = next((label for key, label in (
        ("horror", "suspenseful and ominous"), ("comedy", "playful and lively"),
        ("emotional", "warm and heartfelt"), ("thriller", "tense and mysterious"),
        ("adventure", "energetic and exploratory"),
    ) if key in genre.casefold()), "cinematic and expressive")
    scenes = []
    token_count = len(tokens)
    for index in range(SCENE_COUNT):
        first = index * token_count // SCENE_COUNT
        last = (index + 1) * token_count // SCENE_COUNT
        excerpt = story_text[tokens[first].start():tokens[last - 1].end()][:600]
        if len(excerpt) < 12:
            raise StoryVideoError("scene_fallback_story_too_short")
        scenes.append(VideoScene(
            scene_number=index + 1,
            story_reference=excerpt,
            description=f"Visualize this chronological story event: {excerpt}"[:500],
            image_prompt=(
                f"{style}. Illustrate only this exact story event: {excerpt}. "
                "Use only people and events supported by the passage, preserve visual continuity across "
                "the seven scenes, and include no text, lettering or watermark."
            )[:1800],
            characters_present=[],
            location="setting described in the story passage",
            lighting="cinematic lighting appropriate to the scene",
            mood=mood,
            camera_composition="clear cinematic medium-wide composition",
        ))
    return validate_scene_plan(StoryScenePlan(
        visual_style=style,
        characters=[],
        scenes=scenes,
    ), story_text)


def image_prompt(plan: StoryScenePlan, scene: VideoScene) -> str:
    present = {name.casefold() for name in scene.characters_present}
    profiles = [f"{c.name}: {c.profile}" for c in plan.characters if c.name.casefold() in present]
    return " ".join(filter(None, [plan.visual_style, *profiles, scene.image_prompt,
                                   f"Location: {scene.location}.", f"Lighting: {scene.lighting}.",
                                   f"Mood: {scene.mood}.", f"Camera: {scene.camera_composition}.",
                                   "No text, captions, logos or watermark."]))[:2048]


def _image_suffix(data: bytes) -> str:
    if data.startswith(b"\xff\xd8\xff"):
        return ".jpg"
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return ".png"
    if data.startswith(b"RIFF") and data[8:12] == b"WEBP":
        return ".webp"
    raise StoryVideoError("cloudflare_image_format_invalid")


async def generate_image(client: httpx.AsyncClient, *, account_id: str, api_token: str,
                         prompt: str, save_path: Path, scene_number: int | None = None,
                         video_job_id: str | None = None,
                         sensitive_texts: tuple[str, ...] = ()) -> Path:
    url = f"https://api.cloudflare.com/client/v4/accounts/{account_id}/ai/run/{CF_MODEL}"
    error_context = {
        "model_id": CF_MODEL,
        "scene_number": scene_number,
        "processing_stage": "scene_image_generation",
        "video_job_id": video_job_id,
    }
    try:
        async with client.stream(
            "POST", url, headers={"Authorization": f"Bearer {api_token}"},
            json={"prompt": prompt, "steps": 4},
        ) as response:
            content_type = response.headers.get("content-type", "")[:128] or None
            cf_ray_id = response.headers.get("cf-ray", "")
            cf_ray_id = cf_ray_id[:128] if re.fullmatch(r"[A-Za-z0-9-]{1,128}", cf_ray_id) else None
            if response.status_code >= 400:
                body, response_state = await _read_cloudflare_error_body(response)
                error_code, error_message, response_state = _parse_cloudflare_error(
                    body,
                    response_state=response_state,
                    content_type=content_type,
                    api_token=api_token,
                    account_id=account_id,
                    sensitive_texts=(prompt, *sensitive_texts),
                )
                error_fields = {
                    **error_context,
                    "provider_error_code": error_code,
                    "provider_error_message": error_message,
                    "response_content_type": content_type,
                    "provider_response_state": response_state,
                    "cf_ray_id": cf_ray_id,
                }
                if response.status_code == 429:
                    retry_after = response.headers.get("Retry-After", "")
                    retry_after_seconds = None
                    if re.fullmatch(r"\s*\d+(?:\.\d+)?\s*", retry_after):
                        retry_after_seconds = max(1, math.ceil(float(retry_after)))
                    raise StoryVideoError(
                        "cloudflare_rate_limited", status_code=429,
                        retry_after_seconds=retry_after_seconds, detail=error_message,
                        **error_fields,
                    )
                if response.status_code in {401, 403}:
                    raise StoryVideoError(
                        "cloudflare_authentication_failed", status_code=response.status_code,
                        detail=error_message, **error_fields,
                    )
                if response.status_code >= 500:
                    raise StoryVideoError(
                        "cloudflare_server_error", status_code=response.status_code,
                        detail=error_message, **error_fields,
                    )
                raise StoryVideoError(
                    "cloudflare_request_rejected", status_code=response.status_code,
                    detail=error_message, **error_fields,
                )
            response_bytes = await response.aread()
    except httpx.TimeoutException as exc:
        raise StoryVideoError("cloudflare_timeout", **error_context) from exc
    except httpx.HTTPError as exc:
        raise StoryVideoError("cloudflare_connection_error", **error_context) from exc
    try:
        data = json.loads(response_bytes)
        if data.get("success") is not True:
            raise StoryVideoError("cloudflare_response_unsuccessful")
        raw = base64.b64decode(data["result"]["image"], validate=True)
        suffix = _image_suffix(raw)
    except (ValueError, KeyError, TypeError, AttributeError, binascii.Error) as exc:
        raise StoryVideoError("cloudflare_image_response_invalid") from exc
    target = save_path.with_suffix(suffix)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(target.name + ".tmp")
    temporary.write_bytes(raw)
    temporary.replace(target)
    return target


async def _read_cloudflare_error_body(response: httpx.Response) -> tuple[bytes | None, str]:
    """Read only a small bounded prefix of an error response; never retain raw bodies."""
    body = bytearray()
    try:
        async for chunk in response.aiter_bytes(chunk_size=CF_ERROR_BODY_CHUNK_BYTES):
            if len(body) + len(chunk) > CF_ERROR_BODY_MAX_BYTES:
                return None, "oversized"
            body.extend(chunk)
    except httpx.HTTPError:
        return None, "unreadable"
    if not body:
        return b"", "empty"
    return bytes(body), "read"


def _parse_cloudflare_error(
    body: bytes | None, *, response_state: str, content_type: str | None,
    api_token: str, account_id: str,
    sensitive_texts: tuple[str, ...],
) -> tuple[str | int | None, str | None, str]:
    """Extract only Cloudflare's bounded error code/message and redact request data."""
    if response_state != "read" or body is None:
        return None, None, response_state
    try:
        payload = json.loads(body)
    except (UnicodeDecodeError, json.JSONDecodeError, TypeError):
        is_json_content_type = "json" in (content_type or "").lower()
        return None, None, "malformed_json" if is_json_content_type else "non_json"
    if not isinstance(payload, dict):
        return None, None, "unexpected_json_shape"
    errors = payload.get("errors")
    if not isinstance(errors, list):
        return None, None, "json_without_errors"
    entries = [item for item in errors[:4] if isinstance(item, dict)]
    if not entries:
        return None, None, "json_without_errors"
    codes: list[str | int] = []
    messages: list[str] = []
    for item in entries:
        raw_code = item.get("code")
        if isinstance(raw_code, int) and not isinstance(raw_code, bool):
            codes.append(raw_code)
        elif isinstance(raw_code, str) and re.fullmatch(r"[A-Za-z0-9_.:-]{1,100}", raw_code):
            codes.append(raw_code)
        raw_message = item.get("message")
        if isinstance(raw_message, str):
            safe_message = sanitize_log_text(
                raw_message, secrets=(api_token, account_id), sensitive_texts=sensitive_texts,
            )
            if safe_message.strip() and not safe_message.startswith("[REDACTED]"):
                messages.append(safe_message)
    code = codes[0] if len(codes) == 1 else ";".join(str(value) for value in codes)[:300] or None
    message = sanitize_log_text("; ".join(messages), sensitive_texts=sensitive_texts) if messages else None
    return code, message, "structured_error"


def _run(command: list[str], *, cwd: Path, timeout: float) -> subprocess.CompletedProcess:
    try:
        return subprocess.run(command, cwd=cwd, check=True, capture_output=True, text=True,
                              timeout=timeout, shell=False)
    except subprocess.TimeoutExpired as exc:
        raise StoryVideoError("media_command_timeout") from exc
    except (subprocess.CalledProcessError, OSError) as exc:
        raise StoryVideoError("media_command_failed") from exc


def probe_media(ffprobe: str, path: Path, *, timeout: float = 30) -> dict:
    result = _run([ffprobe, "-v", "error", "-show_entries",
                   "format=duration:stream=codec_type,codec_name,width,height,r_frame_rate",
                   "-of", "json", str(path)], cwd=path.parent, timeout=timeout)
    try:
        parsed = json.loads(result.stdout)
        parsed["duration"] = float(parsed["format"]["duration"])
        return parsed
    except (ValueError, KeyError, TypeError) as exc:
        raise StoryVideoError("ffprobe_output_invalid") from exc


async def _run_async(command: list[str], *, cwd: Path, timeout: float) -> subprocess.CompletedProcess:
    try:
        process = subprocess.Popen(command, cwd=cwd, stdout=subprocess.PIPE,
                                   stderr=subprocess.PIPE, shell=False)
    except OSError as exc:
        raise StoryVideoError("media_command_failed", detail=f"process_start_error={type(exc).__name__}") from exc
    communication = asyncio.create_task(asyncio.to_thread(process.communicate))
    try:
        stdout, stderr = await asyncio.wait_for(asyncio.shield(communication), timeout=timeout)
    except asyncio.TimeoutError as exc:
        try:
            process.kill()
        except OSError:
            pass
        await asyncio.shield(communication)
        raise StoryVideoError("media_command_timeout", detail="media_process_timeout") from exc
    except asyncio.CancelledError:
        try:
            process.kill()
        except OSError:
            pass
        await asyncio.shield(communication)
        raise
    if process.returncode != 0:
        detail = stderr.decode(errors="replace") if isinstance(stderr, bytes) else str(stderr or "")
        for argument in command:
            if (argument.startswith(("/", "\\")) or re.match(r"^[A-Za-z]:[\\/]", argument)):
                detail = detail.replace(argument, "[media-path]")
        detail = re.sub(r"https?://\S+", "[url]", detail)
        detail = " ".join(detail.split())[-600:]
        raise StoryVideoError("media_command_failed", detail=detail or "media_process_nonzero_exit")
    output = stdout.decode(errors="replace") if isinstance(stdout, bytes) else str(stdout or "")
    return subprocess.CompletedProcess(command, process.returncode, output, "")


async def probe_media_async(ffprobe: str, path: Path, *, timeout: float = 30) -> dict:
    result = await _run_async([ffprobe, "-v", "error", "-show_entries",
        "format=format_name,duration:stream=codec_type,codec_name,width,height,r_frame_rate,pix_fmt", "-of", "json", str(path)],
        cwd=path.parent, timeout=timeout)
    try:
        parsed = json.loads(result.stdout)
        parsed["duration"] = float(parsed["format"]["duration"])
        return parsed
    except (ValueError, KeyError, TypeError) as exc:
        raise StoryVideoError("ffprobe_output_invalid") from exc


def _rendered_output_is_valid(info: dict, *, duration: float, width: int, height: int) -> bool:
    streams = {stream.get("codec_type"): stream for stream in info.get("streams", [])}
    video = streams.get("video", {})
    audio = streams.get("audio", {})
    container = str(info.get("format", {}).get("format_name", ""))
    return (
        "mp4" in container.split(",")
        and video.get("width") == width
        and video.get("height") == height
        and video.get("codec_name") == "h264"
        and audio.get("codec_name") == "aac"
        and video.get("r_frame_rate") == f"{VIDEO_FPS}/1"
        and video.get("pix_fmt") == "yuv420p"
        and abs(info.get("duration", 0) - duration) <= 1.0
    )


async def validate_final_video_artifact(settings, path: Path, *, expected_duration: float,
                                        width: int = VIDEO_WIDTH, height: int = VIDEO_HEIGHT) -> dict:
    """Validate a recovered final MP4 with the same probe/decode rules as a fresh render."""
    if not path.is_file() or path.stat().st_size <= 0:
        raise StoryVideoError("rendered_video_missing")
    info = await probe_media_async(settings.story_video_ffprobe, path)
    if not _rendered_output_is_valid(info, duration=expected_duration, width=width, height=height):
        raise StoryVideoError("rendered_video_validation_failed")
    await _decode_media(settings, path, cwd=path.parent)
    return info


async def _decode_media(settings, path: Path, *, cwd: Path) -> None:
    await _run_async([settings.story_video_ffmpeg, "-v", "error", "-xerror", "-i", str(path),
                      "-f", "null", "-"], cwd=cwd,
                     timeout=settings.story_video_http_timeout_seconds)


async def _reuse_visuals_with_original_audio(settings, *, job_dir: Path, audio_path: Path,
                                             genre: str, duration: float,
                                             width: int, height: int) -> Path | None:
    """Re-mux a valid saved seven-scene visual track with its original WAV.

    A failed final MP4 is left untouched. This lets a retry repair a range or
    container validation issue without regenerating scenes, narration or images.
    """
    current_final = job_dir / "final_video.mp4"
    if current_final.is_file() and current_final.stat().st_size:
        try:
            current_info = await probe_media_async(settings.story_video_ffprobe, current_final)
            if _rendered_output_is_valid(
                current_info, duration=duration, width=width, height=height,
            ):
                await _decode_media(settings, current_final, cwd=job_dir)
                return current_final
        except StoryVideoError:
            # A failed final is retained; the valid visual track below can repair it.
            pass

    visuals = job_dir / "visuals.mp4"
    if not visuals.is_file() or visuals.stat().st_size == 0:
        return None
    clips = [job_dir / f"clip_{index:02d}.mp4" for index in range(1, SCENE_COUNT + 1)]
    if any(not clip.is_file() or clip.stat().st_size == 0 for clip in clips):
        return None
    for clip in clips:
        clip_info = await probe_media_async(settings.story_video_ffprobe, clip)
        clip_streams = {stream.get("codec_type"): stream for stream in clip_info.get("streams", [])}
        clip_video = clip_streams.get("video", {})
        if (clip_video.get("codec_name") != "h264" or clip_video.get("width") != width
                or clip_video.get("height") != height
                or clip_video.get("r_frame_rate") != f"{VIDEO_FPS}/1"):
            return None
        await _decode_media(settings, clip, cwd=job_dir)
    info = await probe_media_async(settings.story_video_ffprobe, visuals)
    streams = {stream.get("codec_type"): stream for stream in info.get("streams", [])}
    video = streams.get("video", {})
    container = str(info.get("format", {}).get("format_name", ""))
    if ("mp4" not in container.split(",") or video.get("codec_name") != "h264"
            or video.get("width") != width or video.get("height") != height
            or video.get("r_frame_rate") != f"{VIDEO_FPS}/1"
            or abs(info["duration"] - duration) > 1.0):
        return None
    await _decode_media(settings, visuals, cwd=job_dir)

    final = job_dir / "final_video_recovered.mp4"
    if final.is_file() and final.stat().st_size:
        try:
            if _rendered_output_is_valid(
                await probe_media_async(settings.story_video_ffprobe, final),
                duration=duration, width=width, height=height,
            ):
                await _decode_media(settings, final, cwd=job_dir)
                return final
        except StoryVideoError:
            # Retain the invalid prior attempt and write a new distinct recovery artifact.
            final = job_dir / f"final_video_recovered_{uuid4().hex[:8]}.mp4"

    music = _music_for_genre(settings.story_video_music_dir, genre)
    command = [settings.story_video_ffmpeg, "-y", "-i", str(visuals), "-i", str(audio_path)]
    if music is not None:
        mix = ("[1:a]volume=1.0[narration];[2:a]volume=0.10,afade=t=in:st=0:d=1,"
               f"afade=t=out:st={max(0, duration - 2):.3f}:d=2[music];"
               "[narration][music]amix=inputs=2:duration=first:dropout_transition=2[audio]")
        command.extend(["-stream_loop", "-1", "-i", str(music), "-filter_complex", mix,
                        "-map", "0:v:0", "-map", "[audio]"])
    else:
        command.extend(["-map", "0:v:0", "-map", "1:a:0"])
    command.extend(["-vf", YUV420P_RANGE_FILTER, "-c:v", "libx264", "-preset", "medium",
                    "-crf", "20", "-r", str(VIDEO_FPS), "-pix_fmt", "yuv420p",
                    "-color_range", "tv", "-c:a", "aac", "-b:a", "192k",
                    "-movflags", "+faststart", str(final)])
    await _run_async(command, cwd=job_dir, timeout=settings.story_video_http_timeout_seconds)
    if not final.is_file() or final.stat().st_size == 0:
        raise StoryVideoError("recovered_video_artifact_missing")
    recovered_info = await probe_media_async(settings.story_video_ffprobe, final)
    if not _rendered_output_is_valid(recovered_info, duration=duration, width=width, height=height):
        raise StoryVideoError("recovered_video_validation_failed")
    await _decode_media(settings, final, cwd=job_dir)
    return final


def _music_for_genre(directory: Path | None, genre: str) -> Path | None:
    if directory is None or not directory.is_dir():
        return None
    normalized = genre.casefold()
    category = next((key for key in ("horror", "comedy", "emotional", "thriller", "adventure") if key in normalized), None)
    if category is None:
        return None
    for suffix in (".wav", ".mp3", ".m4a", ".aac", ".ogg"):
        candidate = directory / f"{category}{suffix}"
        if candidate.is_file():
            return candidate
    return None


async def render_video(settings, *, job_dir: Path, images: list[Path], plan: StoryScenePlan,
                       audio_path: Path, story: str, genre: str, language: str,
                       width: int = VIDEO_WIDTH, height: int = VIDEO_HEIGHT,
                       output_name: str = "final_video.mp4", include_music: bool = True) -> tuple[Path, str]:
    if width <= 0 or height <= 0 or width % 2 or height % 2:
        raise StoryVideoError("render_dimensions_invalid")
    if len(images) != SCENE_COUNT or not audio_path.is_file():
        raise StoryVideoError("render_inputs_missing")
    job_dir.mkdir(parents=True, exist_ok=True)
    audio_info = await probe_media_async(settings.story_video_ffprobe, audio_path)
    duration = audio_info["duration"]
    if duration <= 0:
        raise StoryVideoError("narration_duration_invalid")
    weights = [max(1, len(re.findall(r"\S+", scene.story_reference))) for scene in plan.scenes]
    total_weight = sum(weights)
    durations = [duration * weight / total_weight for weight in weights]
    durations[-1] = duration - sum(durations[:-1])
    clips = []
    for idx, (image, seconds) in enumerate(zip(images, durations), 1):
        clip = job_dir / f"clip_{idx:02d}.mp4"
        frames = max(1, math.ceil(seconds * VIDEO_FPS))
        vf = (f"scale={width*2}:{height*2}:force_original_aspect_ratio=increase,"
              f"crop={width*2}:{height*2},zoompan=z='min(zoom+0.00045,1.08)':d={frames}:"
              f"x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':s={width}x{height}:fps={VIDEO_FPS},"
              f"{YUV420P_RANGE_FILTER}")
        await _run_async([settings.story_video_ffmpeg, "-y", "-loop", "1", "-i", str(image), "-t", f"{seconds:.6f}",
              "-vf", vf, "-an", "-c:v", "libx264", "-preset", "medium", "-crf", "20",
              "-pix_fmt", "yuv420p", "-color_range", "tv", str(clip)],
             cwd=job_dir, timeout=settings.story_video_http_timeout_seconds)
        clips.append(clip)
    concat = job_dir / "concat.txt"
    concat.write_text("".join(f"file '{clip.name}'\n" for clip in clips), encoding="utf-8")
    visuals = job_dir / "visuals.mp4"
    await _run_async([settings.story_video_ffmpeg, "-y", "-f", "concat", "-safe", "0", "-i", concat.name,
          "-c", "copy", str(visuals)], cwd=job_dir, timeout=settings.story_video_http_timeout_seconds)

    final = job_dir / output_name
    music = _music_for_genre(settings.story_video_music_dir, genre) if include_music else None
    if settings.story_video_music_dir is not None and music is None:
        logger.info("No matching local story video music asset; rendering without background music",
                    extra={"genre_category": next((x for x in ("horror", "comedy", "emotional", "thriller", "adventure") if x in genre.casefold()), "other")})
    base = [settings.story_video_ffmpeg, "-y", "-i", str(visuals), "-i", str(audio_path)]

    async def mux(*, with_music: bool) -> None:
        command = list(base)
        if with_music and music is not None:
            mix = ("[1:a]volume=1.0[narration];[2:a]volume=0.10,afade=t=in:st=0:d=1,"
                   f"afade=t=out:st={max(0,duration-2):.3f}:d=2[music];[narration][music]amix=inputs=2:duration=first:dropout_transition=2[audio]")
            command.extend(["-stream_loop", "-1", "-i", str(music), "-filter_complex", mix,
                            "-map", "0:v:0", "-map", "[audio]"])
        else:
            command.extend(["-map", "0:v:0", "-map", "1:a:0"])
        command.extend(["-vf", YUV420P_RANGE_FILTER, "-c:v", "libx264", "-preset", "medium", "-crf", "20",
                        "-r", str(VIDEO_FPS), "-pix_fmt", "yuv420p", "-color_range", "tv",
                        "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart", str(final)])
        await _run_async(command, cwd=job_dir, timeout=settings.story_video_http_timeout_seconds)

    try:
        await mux(with_music=music is not None)
    except StoryVideoError:
        if music is not None:
            logger.warning("Story video audio mix failed; retrying with narration only",
                           extra={"exception_class": "MediaRenderError", "music_fallback": True})
            await mux(with_music=False)
        else:
            raise
    if not final.is_file() or final.stat().st_size == 0:
        raise StoryVideoError("rendered_video_missing")
    info = await probe_media_async(settings.story_video_ffprobe, final)
    if not _rendered_output_is_valid(info, duration=duration, width=width, height=height):
        raise StoryVideoError("rendered_video_validation_failed")
    # Decode every packet before persisting a completed job or attempting Telegram delivery.
    await _decode_media(settings, final, cwd=job_dir)
    return final, "disabled"


class StoryVideoPipeline:
    def __init__(self, settings):
        self.settings = settings
        self.client = httpx.AsyncClient(timeout=httpx.Timeout(settings.story_video_http_timeout_seconds))

    async def close(self):
        await self.client.aclose()

    async def render(self, work, *, progress_callback=None):
        async def progress(stage: str) -> None:
            if progress_callback is None:
                return
            try:
                await progress_callback(stage)
            except Exception as exc:
                logger.warning("Story video progress update failed; processing continues",
                               extra={"exception_class": type(exc).__name__, "processing_stage": stage})

        root = Path(self.settings.story_video_storage_dir).resolve()
        job_dir = (root / "jobs" / str(work.video_id)).resolve()
        if root not in job_dir.parents:
            raise StoryVideoError("unsafe_video_storage_path")
        images_dir = _scene_images_dir(self.settings, work.video_id, job_dir)
        job_dir.mkdir(parents=True, exist_ok=True)
        original_audio = Path(work.audio_path).resolve()
        if not original_audio.is_file():
            raise StoryVideoError("saved_wav_artifact_unavailable")
        audio_root = Path(self.settings.story_audio_storage_dir).resolve()
        if not original_audio.is_relative_to(audio_root):
            raise StoryVideoError("unsafe_audio_storage_path")
        narration_copy = job_dir / "narration.wav"
        if not narration_copy.is_file() or narration_copy.stat().st_size != original_audio.stat().st_size:
            temporary_audio = job_dir / "narration.wav.tmp"
            await asyncio.to_thread(shutil.copyfile, original_audio, temporary_audio)
            temporary_audio.replace(narration_copy)
        plan_path = job_dir / "scene_plan.json"
        if plan_path.is_file():
            try:
                plan = validate_scene_plan(StoryScenePlan.model_validate_json(plan_path.read_text("utf-8")), work.story_text)
            except Exception:
                plan = None
        else:
            plan = None
        if plan is None:
            plan = await create_scene_plan(self.settings, story_text=work.story_text, genre=work.genre,
                                           language=work.language, emotion_analysis=work.emotion_analysis)
            job_dir.mkdir(parents=True, exist_ok=True)
            plan_path.write_text(plan.model_dump_json(indent=2), encoding="utf-8")
        await progress("scene_plan_ready")
        images_dir.mkdir(parents=True, exist_ok=True)
        image_paths = []
        token = self.settings.cloudflare_api_token.get_secret_value()
        for scene in plan.scenes:
            existing = None
            candidates = sorted(images_dir.glob(f"scene_{scene.scene_number:02d}*"))
            for candidate in candidates:
                if candidate.suffix in {".jpg", ".png", ".webp"} and candidate.is_file() and candidate.stat().st_size > 12:
                    try:
                        _image_suffix(candidate.read_bytes()[:12])
                        await _run_async([self.settings.story_video_ffmpeg, "-v", "error", "-xerror",
                                          "-i", str(candidate), "-frames:v", "1", "-f", "null", "-"],
                                         cwd=images_dir,
                                         timeout=self.settings.story_video_http_timeout_seconds)
                        existing = candidate
                        break
                    except StoryVideoError:
                        continue
            if existing is None:
                save_path = images_dir / f"scene_{scene.scene_number:02d}"
                if candidates:
                    # Preserve unreadable prior files; accept the new image under a distinct name.
                    save_path = images_dir / f"scene_{scene.scene_number:02d}_retry_{uuid4().hex}"
                existing = await generate_image(self.client, account_id=self.settings.cloudflare_account_id,
                    api_token=token, prompt=image_prompt(plan, scene), save_path=save_path,
                    scene_number=scene.scene_number, video_job_id=str(work.video_id),
                    sensitive_texts=(work.story_text,))
            image_paths.append(existing)
        for image in image_paths:
            await _run_async([self.settings.story_video_ffmpeg, "-v", "error", "-xerror", "-i", str(image),
                              "-frames:v", "1", "-f", "null", "-"], cwd=images_dir,
                             timeout=self.settings.story_video_http_timeout_seconds)
        await progress("images_ready")
        await progress("rendering")
        audio_info = await probe_media_async(self.settings.story_video_ffprobe, narration_copy)
        recovered = await _reuse_visuals_with_original_audio(
            self.settings, job_dir=job_dir, audio_path=narration_copy, genre=work.genre,
            duration=audio_info["duration"], width=VIDEO_WIDTH, height=VIDEO_HEIGHT,
        )
        if recovered is not None:
            logger.info("Reused validated Story video visuals and original narration after render validation failure",
                        extra=log_context(video_job_id=str(work.video_id), story_job_id=str(work.story_job_id),
                                          processing_stage="render_recovery", recovery_mode="saved_visuals_original_wav"))
            return recovered, plan.model_dump(mode="json"), "disabled"
        final, subtitle_mode = await render_video(self.settings, job_dir=job_dir,
            images=image_paths, plan=plan, audio_path=narration_copy, story=work.story_text,
            genre=work.genre, language=work.language)
        return final, plan.model_dump(mode="json"), subtitle_mode

    async def render_publication(self, work):
        """Render a format variant from this exact job's saved scene images and narration."""
        root = Path(self.settings.story_video_storage_dir).resolve()
        job_dir = (root / "jobs" / str(work.video_job_id)).resolve()
        if root not in job_dir.parents:
            raise StoryVideoError("unsafe_video_storage_path")
        source_audio = Path(work.audio_path).resolve()
        audio_root = Path(self.settings.story_audio_storage_dir).resolve()
        if not source_audio.is_file() or not source_audio.is_relative_to(audio_root):
            raise StoryVideoError("saved_wav_artifact_unavailable")
        if work.audio_duration_seconds is None or not 1 <= work.audio_duration_seconds <= 150:
            raise StoryVideoError("youtube_video_duration_out_of_supported_range")
        plan = StoryScenePlan.model_validate(work.scene_plan)
        plan = validate_scene_plan(plan, work.story_text)
        images_dir = _scene_images_dir(self.settings, work.video_job_id, job_dir)
        images_dir.mkdir(parents=True, exist_ok=True)
        images = []
        for index in range(1, SCENE_COUNT + 1):
            found = None
            for suffix in (".jpg", ".png", ".webp"):
                candidate = images_dir / f"scene_{index:02d}{suffix}"
                if candidate.is_file() and candidate.stat().st_size > 12:
                    try:
                        _image_suffix(candidate.read_bytes()[:12])
                        await _run_async(
                            [self.settings.story_video_ffmpeg, "-v", "error", "-xerror", "-i",
                             str(candidate), "-frames:v", "1", "-f", "null", "-"],
                            cwd=images_dir, timeout=self.settings.story_video_http_timeout_seconds,
                        )
                        found = candidate
                        break
                    except StoryVideoError:
                        continue
            if found is None:
                token = self.settings.cloudflare_api_token.get_secret_value()
                save_path = images_dir / f"scene_{index:02d}"
                if any(images_dir.glob(f"scene_{index:02d}*")):
                    save_path = images_dir / f"scene_{index:02d}_retry_{uuid4().hex}"
                found = await generate_image(
                    self.client, account_id=self.settings.cloudflare_account_id,
                    api_token=token, prompt=image_prompt(plan, plan.scenes[index - 1]),
                    save_path=save_path, scene_number=index, video_job_id=str(work.video_job_id),
                    sensitive_texts=(work.story_text,),
                )
            images.append(found)
        folder = "youtube_shorts" if work.publishing_format == "shorts" else "youtube_long"
        width, height = youtube_video_dimensions(work.publishing_format)
        variant_dir = job_dir / folder
        variant_dir.mkdir(parents=True, exist_ok=True)
        final_name = f"{work.video_job_id}_{folder}_yuv420p.mp4"
        final = variant_dir / final_name
        candidate = Path(work.output_path).resolve() if work.output_path else None
        if candidate is not None and not candidate.is_relative_to(job_dir):
            raise StoryVideoError("saved_publication_asset_path_unsafe")
        if candidate is None:
            legacy = variant_dir / f"{work.video_job_id}_{folder}.mp4"
            candidate = legacy if legacy.is_file() else None
        if candidate is not None:
            if not candidate.is_file() or candidate.stat().st_size == 0:
                raise StoryVideoError("saved_publication_asset_unavailable")
            info = await probe_media_async(self.settings.story_video_ffprobe, candidate)
            streams = {stream.get("codec_type"): stream for stream in info.get("streams", [])}
            video, audio = streams.get("video", {}), streams.get("audio", {})
            container = str(info.get("format", {}).get("format_name", ""))
            if ("mp4" not in container.split(",") or video.get("width") != width
                    or video.get("height") != height or video.get("codec_name") != "h264"
                    or video.get("r_frame_rate") != f"{VIDEO_FPS}/1" or audio.get("codec_name") != "aac"
                    or abs(info["duration"] - work.audio_duration_seconds) > 1.0):
                raise StoryVideoError("saved_publication_asset_validation_failed")
            if video.get("pix_fmt") != "yuv420p":
                # Keep the existing asset intact. Only the distinct derived YouTube copy is normalized;
                # the narration stream is copied bit-for-bit from the existing MP4.
                temporary = variant_dir / f"{work.video_job_id}_{folder}_yuv420p.tmp.mp4"
                await _run_async([
                    self.settings.story_video_ffmpeg, "-y", "-i", str(candidate),
                    "-map", "0:v:0", "-map", "0:a:0", "-vf",
                    "scale=in_range=full:out_range=tv:out_color_matrix=bt709,format=yuv420p",
                    "-c:v", "libx264", "-preset", "medium", "-crf", "20",
                    "-pix_fmt", "yuv420p", "-color_range", "tv", "-r", str(VIDEO_FPS),
                    "-c:a", "copy", "-movflags", "+faststart", str(temporary),
                ], cwd=variant_dir, timeout=self.settings.story_video_http_timeout_seconds)
                checked = await probe_media_async(self.settings.story_video_ffprobe, temporary)
                checked_streams = {stream.get("codec_type"): stream for stream in checked.get("streams", [])}
                checked_video = checked_streams.get("video", {})
                checked_audio = checked_streams.get("audio", {})
                checked_container = str(checked.get("format", {}).get("format_name", ""))
                if ("mp4" not in checked_container.split(",")
                        or checked_video.get("width") != width or checked_video.get("height") != height
                        or checked_video.get("codec_name") != "h264"
                        or checked_video.get("r_frame_rate") != f"{VIDEO_FPS}/1"
                        or checked_video.get("pix_fmt") != "yuv420p"
                        or checked_audio.get("codec_name") != "aac"
                        or abs(checked["duration"] - work.audio_duration_seconds) > 1.0):
                    raise StoryVideoError("normalized_publication_asset_validation_failed")
                await _run_async([self.settings.story_video_ffmpeg, "-v", "error", "-xerror",
                                  "-i", str(temporary), "-f", "null", "-"], cwd=variant_dir,
                                 timeout=self.settings.story_video_http_timeout_seconds)
                temporary.replace(final)
                return final
            if candidate != final:
                # Copy only after validation so a persisted source or the original square Telegram MP4
                # is never overwritten.
                import shutil
                shutil.copyfile(candidate, final)
            return final
        final, _ = await render_video(
            self.settings, job_dir=variant_dir, images=images, plan=plan,
            audio_path=source_audio, story=work.story_text, genre=work.genre,
            language=work.language, width=width, height=height,
            output_name=final_name, include_music=False,
        )
        return final
