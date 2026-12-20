import asyncio
import base64
import io
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4
import wave

import pytest

from telegram_ai_agent.stories.audio import (
    GEMINI_TTS_MODEL,
    GEMINI_TTS_VOICE,
    GeminiStoryTTS,
    StoryAudioError,
    _decode_wav_response,
    select_narration_style,
)


def _wav_bytes() -> bytes:
    output = io.BytesIO()
    with wave.open(output, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(24000)
        wav.writeframes(b"\x00\x00" * 240)
    return output.getvalue()


@pytest.mark.parametrize(
    ("genre", "emotion", "expected"),
    [
        ("horror", {"dominant_emotion": "fear"}, "Deep, suspenseful"),
        ("comedy", {"dominant_emotion": "joy"}, "Cheerful, energetic"),
        ("emotional", {"overall_tone": "warm"}, "Soft, warm"),
        ("thriller", {"emotion_timeline": [{"stage": "opening", "emotion": "curiosity", "intensity": 0.4}]}, "Intense, mysterious"),
        ("adventure", {}, "Energetic, engaging"),
        ("unknown", None, "Natural, clear"),
        (None, None, "Natural, clear"),
    ],
)
def test_narration_style_uses_genre_and_available_emotion(genre, emotion, expected):
    style = select_narration_style(genre, emotion)
    assert expected in style["instruction"]
    assert "sentence-level alignment" not in style["instruction"] or "broad guidance" in style["instruction"]


def test_gemini_audio_response_base64_is_decoded_and_wav_validated():
    wav = _wav_bytes()
    response = SimpleNamespace(
        output_audio=SimpleNamespace(mime_type="audio/wav", data=base64.b64encode(wav).decode("ascii"))
    )
    assert _decode_wav_response(response) == wav


@pytest.mark.parametrize(
    "response",
    [
        SimpleNamespace(output_audio=None),
        SimpleNamespace(output_audio=SimpleNamespace(mime_type="audio/l16", data="YWJj")),
        SimpleNamespace(output_audio=SimpleNamespace(mime_type="audio/wav", data="%%%")),
    ],
)
def test_gemini_audio_response_rejects_missing_wrong_or_invalid_payload(response):
    with pytest.raises(StoryAudioError):
        _decode_wav_response(response)


@pytest.mark.asyncio
async def test_render_validates_and_persists_canonical_wav_without_conversion(tmp_path):
    wav = _wav_bytes()
    observed = {}
    call_count = 0

    class Interactions:
        async def create(self, **kwargs):
            nonlocal call_count
            call_count += 1
            observed.update(kwargs)
            return SimpleNamespace(
                output_audio=SimpleNamespace(mime_type="audio/wav", data=base64.b64encode(wav).decode("ascii"))
            )

    fake_client = SimpleNamespace(aio=SimpleNamespace(interactions=Interactions()))
    settings = SimpleNamespace(
        gemini_api_key=None, gemini_tts_timeout_seconds=2,
    )
    tts = GeminiStoryTTS(settings, client=fake_client)
    story_id = uuid4()
    story_text = "The exact final story text, unchanged."
    rendered = await tts.render(
        story_id=story_id,
        story_text=story_text,
        genre="horror",
        emotion_analysis={"dominant_emotion": "fear"},
        storage_dir=tmp_path,
    )

    assert observed["model"] == GEMINI_TTS_MODEL
    assert observed["input"][0]["content"][0]["text"] == story_text
    assert observed["input"][0]["content"][0]["annotations"][0]["type"] == "speech_metadata"
    assert observed["generation_config"]["speech_config"] == [{"voice": GEMINI_TTS_VOICE}]
    assert rendered.path == tmp_path / f"{story_id.hex}.wav"
    assert rendered.path.read_bytes() == wav
    assert rendered.path.read_bytes().startswith(b"RIFF")
    assert rendered.audio_format == "wav" and rendered.mime_type == "audio/wav"
    assert rendered.duration_seconds == pytest.approx(0.01)
    assert rendered.file_size_bytes > 0 and len(rendered.checksum_sha256) == 64
    assert not list(tmp_path.glob("*.tmp"))

    recovered = await tts.render(
        story_id=story_id, story_text=story_text, genre="horror",
        emotion_analysis={"dominant_emotion": "fear"}, storage_dir=tmp_path,
    )
    assert recovered.path == rendered.path
    assert call_count == 1


@pytest.mark.asyncio
async def test_invalid_wav_signature_is_rejected_even_when_base64_is_valid():
    response = SimpleNamespace(
        output_audio=SimpleNamespace(mime_type="audio/wav", data=base64.b64encode(b"not a wav file").decode("ascii"))
    )
    with pytest.raises(StoryAudioError, match="invalid_wav_signature"):
        _decode_wav_response(response)


def test_truncated_wav_is_rejected():
    wav = _wav_bytes()[:-5]
    response = SimpleNamespace(
        output_audio=SimpleNamespace(mime_type="audio/wav", data=base64.b64encode(wav).decode("ascii"))
    )
    with pytest.raises(StoryAudioError):
        _decode_wav_response(response)


@pytest.mark.asyncio
async def test_tts_timeout_is_bounded():
    class Interactions:
        async def create(self, **_kwargs):
            await asyncio.sleep(1)

    client = SimpleNamespace(aio=SimpleNamespace(interactions=Interactions()))
    settings = SimpleNamespace(gemini_api_key=None, gemini_tts_timeout_seconds=0.01)
    tts = GeminiStoryTTS(settings, client=client)
    with pytest.raises(StoryAudioError, match="gemini_tts_timeout"):
        await tts._request_audio("story text", "warm narration")


@pytest.mark.asyncio
async def test_owned_genai_client_closes_async_then_sync_once_and_is_retained(monkeypatch):
    from unittest.mock import AsyncMock, Mock
    from pydantic import SecretStr
    from google import genai
    from telegram_ai_agent.stories import audio as audio_module

    async_client = SimpleNamespace(aclose=AsyncMock())
    sync_client = SimpleNamespace(aio=async_client, close=Mock())
    monkeypatch.setattr(genai, "Client", lambda **_kwargs: sync_client)
    settings = SimpleNamespace(gemini_api_key=SecretStr("local-test-only"))
    before = len(audio_module._CLOSED_GENAI_CLIENT_REFS)
    tts = GeminiStoryTTS(settings)

    await tts.close()
    await tts.close()

    async_client.aclose.assert_awaited_once_with()
    sync_client.close.assert_called_once_with()
    assert len(audio_module._CLOSED_GENAI_CLIENT_REFS) == before + 1
    assert audio_module._CLOSED_GENAI_CLIENT_REFS[-1] == (sync_client, async_client)


@pytest.mark.asyncio
async def test_audio_worker_waits_for_active_generation_before_closing_genai_client():
    import asyncio
    from unittest.mock import AsyncMock
    from telegram_ai_agent.stories.audio_worker import StoryAudioWorker

    worker = StoryAudioWorker.__new__(StoryAudioWorker)
    worker.settings = SimpleNamespace(
        story_audio_max_concurrent_jobs=1, story_audio_job_lease_seconds=30,
        gemini_tts_max_attempts=1, story_worker_poll_seconds=0.01,
    )
    worker.repository = SimpleNamespace(
        claim_next_story_audio_generation=AsyncMock(return_value=None),
        claim_next_story_audio_delivery=AsyncMock(return_value=None),
    )
    worker._stopping = asyncio.Event()
    worker._tasks = set()
    worker._shutdown_complete = asyncio.Event()
    worker._started = False
    worker.provider = SimpleNamespace(close=AsyncMock())
    worker._notify_completed = AsyncMock()
    worker._notify_failed = AsyncMock()
    release = asyncio.Event()
    child = asyncio.create_task(release.wait())
    worker._tasks.add(child)

    start_task = asyncio.create_task(worker.start())
    await asyncio.sleep(0)
    await worker.stop()
    await asyncio.sleep(0.01)
    worker.provider.close.assert_not_awaited()
    assert not start_task.done()

    release.set()
    await asyncio.wait_for(start_task, timeout=1)
    worker.provider.close.assert_awaited_once_with()
    assert worker._shutdown_complete.is_set()
