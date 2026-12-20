"""Gemini TTS rendering and safe persistent WAV artifact creation."""

import asyncio
import base64
import binascii
from dataclasses import dataclass
import hashlib
import io
import os
from pathlib import Path
import wave
from uuid import UUID, uuid4

from telegram_ai_agent.config import Settings

GEMINI_TTS_MODEL = "gemini-3.8-flash-tts"
GEMINI_TTS_VOICE = "Kore"
_CLOSED_GENAI_CLIENT_REFS: list[tuple[object, object]] = []


def release_closed_genai_client_refs_after_loop() -> None:
    """Release explicitly closed SDK instances only after the app loop has stopped."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        _CLOSED_GENAI_CLIENT_REFS.clear()


class StoryAudioError(RuntimeError):
    """Safe machine-readable audio failure without provider text or payloads."""

    def __init__(self, code: str, *, exception_class: str | None = None):
        self.code = code
        self.exception_class = exception_class
        super().__init__(code)


@dataclass(frozen=True)
class RenderedAudio:
    path: Path
    duration_seconds: float
    file_size_bytes: int
    checksum_sha256: str
    style_metadata: dict[str, str]
    mime_type: str = "audio/wav"
    audio_format: str = "wav"


def select_narration_style(genre: str | None, emotion_analysis: dict | None) -> dict[str, str]:
    """Choose one overall style from saved genre and emotion data; do not infer sentence alignment."""
    normalized_genre = (genre or "").strip().casefold().replace("_", "-")
    genre_styles = {
        "horror": "Deep, suspenseful, dramatic narration with controlled pauses and restrained intensity.",
        "comedy": "Cheerful, energetic, expressive narration with light comic timing.",
        "emotional": "Soft, warm, expressive narration with gentle pacing.",
        "romance": "Warm, intimate, expressive narration with gentle pacing.",
        "thriller": "Intense, mysterious, cinematic narration with controlled tension.",
        "adventure": "Energetic, engaging, powerful narration with a sense of momentum.",
        "mystery": "Measured, curious, atmospheric narration with restrained suspense.",
        "sci-fi": "Clear, engaging, cinematic narration with a sense of wonder.",
        "motivational": "Confident, warm, uplifting narration with purposeful emphasis.",
    }
    base = genre_styles.get(
        normalized_genre,
        "Natural, clear, engaging storytelling with expressive but measured delivery.",
    )

    report = emotion_analysis if isinstance(emotion_analysis, dict) else {}
    dominant = _safe_label(report.get("dominant_emotion"), 64)
    overall_tone = _safe_label(report.get("overall_tone"), 96)
    timeline = report.get("emotion_timeline")
    progression = []
    if isinstance(timeline, list):
        for moment in timeline[:5]:
            if not isinstance(moment, dict):
                continue
            stage = _safe_label(moment.get("stage"), 24)
            emotion = _safe_label(moment.get("emotion"), 48)
            intensity = moment.get("intensity")
            if stage and emotion:
                level = "" if not isinstance(intensity, (float, int)) else f" ({max(0, min(1, intensity)):.1f})"
                progression.append(f"{stage}: {emotion}{level}")
    instructions = [base]
    if dominant:
        instructions.append(f"Keep the overall emotional color {dominant}.")
    if overall_tone:
        instructions.append(f"Overall tone: {overall_tone}.")
    if progression:
        instructions.append(
            "The saved story emotion analysis describes an overall progression of "
            + "; ".join(progression)
            + ". Use this only as broad guidance across the narration, not as sentence-level alignment."
        )
    return {
        "instruction": " ".join(instructions),
        "genre": normalized_genre or "unknown",
        "dominant_emotion": dominant or "unknown",
        "overall_tone": overall_tone or "unknown",
        "emotion_progression": "; ".join(progression) or "unavailable",
    }


def _safe_label(value: object, limit: int) -> str:
    if not isinstance(value, str):
        return ""
    normalized = " ".join(value.split())
    return "".join(
        character for character in normalized[:limit]
        if character.isalnum() or character in " -_'’"
    ).strip()


class GeminiStoryTTS:
    """Async Gemini TTS provider plus validated persistent WAV artifact creation."""

    def __init__(self, settings: Settings, *, client=None):
        self.settings = settings
        self._sync_client = client
        self._owns_client = client is None
        self._closed = False
        if client is None:
            if settings.gemini_api_key is None:
                raise ValueError("GEMINI_API_KEY is not configured")
            try:
                from google import genai
                from google.genai import types
            except ImportError as exc:
                raise RuntimeError("google-genai dependency is unavailable") from exc
            self._sync_client = genai.Client(
                api_key=settings.gemini_api_key.get_secret_value(),
                http_options=types.HttpOptions(api_version="v1beta"),
            )
        self._async_client = self._sync_client.aio

    async def close(self) -> None:
        if not self._owns_client or self._closed:
            return
        async_client, sync_client = self._async_client, self._sync_client
        close_error = None
        try:
            close_async = getattr(async_client, "aclose", None)
            if close_async is not None:
                await close_async()
        except BaseException as exc:
            close_error = exc
        try:
            close_sync = getattr(sync_client, "close", None)
            if close_sync is not None:
                close_sync()
        except BaseException as exc:
            if close_error is None:
                close_error = exc
        finally:
            # google-genai's destructors schedule aclose() even after explicit closure.
            # Keep the closed SDK objects alive until interpreter teardown so they
            # cannot enqueue a second, un-awaited cleanup task during loop shutdown.
            _CLOSED_GENAI_CLIENT_REFS.append((sync_client, async_client))
            self._closed = True
        if close_error is not None:
            raise close_error

    async def render(
        self,
        *,
        story_id: UUID,
        story_text: str,
        genre: str | None,
        emotion_analysis: dict | None,
        storage_dir: Path,
    ) -> RenderedAudio:
        if not story_text.strip():
            raise StoryAudioError("empty_story_audio_input")
        await asyncio.to_thread(storage_dir.mkdir, parents=True, exist_ok=True)
        style = select_narration_style(genre, emotion_analysis)
        final_path = storage_dir / f"{story_id.hex}.wav"

        # Recovery after a crash between atomic rename and the database commit:
        # validate and reuse the canonical file rather than calling Gemini again.
        if final_path.is_file():
            try:
                return await asyncio.to_thread(_inspect_wav, final_path, style)
            except StoryAudioError:
                await asyncio.to_thread(final_path.unlink, missing_ok=True)

        response = await self._request_audio(story_text, style["instruction"])
        wav_bytes = _decode_wav_response(response)
        nonce = uuid4().hex
        temporary_path = storage_dir / f".{story_id.hex}.{nonce}.wav.tmp"
        try:
            await asyncio.to_thread(temporary_path.write_bytes, wav_bytes)
            result = await asyncio.to_thread(_inspect_wav, temporary_path, style)
            await asyncio.to_thread(os.replace, temporary_path, final_path)
            return RenderedAudio(
                path=final_path,
                duration_seconds=result.duration_seconds,
                file_size_bytes=result.file_size_bytes,
                checksum_sha256=result.checksum_sha256,
                style_metadata=style,
            )
        finally:
            await asyncio.to_thread(temporary_path.unlink, missing_ok=True)

    async def _request_audio(self, story_text: str, style: str):
        request = self._async_client.interactions.create(
            model=GEMINI_TTS_MODEL,
            input=[{
                "type": "user_input",
                "content": [{
                    "type": "text",
                    "text": story_text,
                    "annotations": [{"type": "speech_metadata", "style": style}],
                }],
            }],
            response_format={"type": "audio"},
            generation_config={"speech_config": [{"voice": GEMINI_TTS_VOICE}]},
        )
        try:
            return await asyncio.wait_for(request, timeout=self.settings.gemini_tts_timeout_seconds)
        except TimeoutError as exc:
            raise StoryAudioError("gemini_tts_timeout", exception_class=type(exc).__name__) from None
        except Exception as exc:
            raise StoryAudioError("gemini_tts_provider_error", exception_class=type(exc).__name__) from None


def _decode_wav_response(response) -> bytes:
    audio = getattr(response, "output_audio", None)
    if audio is None:
        raise StoryAudioError("gemini_tts_missing_audio")
    mime_type = getattr(audio, "mime_type", None)
    encoded = getattr(audio, "data", None)
    normalized_mime = mime_type.casefold().split(";", 1)[0].strip() if isinstance(mime_type, str) else None
    if not isinstance(encoded, str) or (
        normalized_mime and normalized_mime not in {"audio/wav", "audio/x-wav"}
    ):
        raise StoryAudioError("gemini_tts_unexpected_audio_format")
    try:
        decoded = base64.b64decode(encoded, validate=True)
    except (binascii.Error, ValueError):
        raise StoryAudioError("gemini_tts_invalid_audio_encoding") from None
    if not decoded:
        raise StoryAudioError("gemini_tts_empty_audio")
    _validate_wav(decoded)
    return decoded


def _validate_wav(data: bytes) -> None:
    if len(data) < 12 or data[:4] != b"RIFF" or data[8:12] != b"WAVE":
        raise StoryAudioError("gemini_tts_invalid_wav_signature")
    try:
        with wave.open(io.BytesIO(data), "rb") as wav:
            if wav.getnframes() <= 0 or wav.getframerate() <= 0 or wav.getnchannels() <= 0:
                raise StoryAudioError("gemini_tts_invalid_wav")
            expected_frame_bytes = wav.getnframes() * wav.getnchannels() * wav.getsampwidth()
            if len(wav.readframes(wav.getnframes())) != expected_frame_bytes:
                raise StoryAudioError("gemini_tts_incomplete_wav")
    except (wave.Error, EOFError):
        raise StoryAudioError("gemini_tts_invalid_wav") from None


def _inspect_wav(path: Path, style: dict[str, str]) -> RenderedAudio:
    if not path.is_file() or path.stat().st_size <= 0:
        raise StoryAudioError("wav_artifact_missing_or_empty")
    try:
        data = path.read_bytes()
        _validate_wav(data)
        with wave.open(io.BytesIO(data), "rb") as wav:
            duration = wav.getnframes() / wav.getframerate()
    except OSError:
        raise StoryAudioError("wav_artifact_unreadable") from None
    except wave.Error:
        raise StoryAudioError("wav_artifact_invalid") from None
    try:
        digest = hashlib.sha256(data).hexdigest()
    except Exception:
        raise StoryAudioError("wav_checksum_failed") from None
    return RenderedAudio(
        path=path,
        duration_seconds=duration,
        file_size_bytes=path.stat().st_size,
        checksum_sha256=digest,
        style_metadata=style,
    )
