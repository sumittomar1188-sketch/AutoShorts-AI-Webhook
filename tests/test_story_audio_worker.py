from pathlib import Path
import hashlib
import wave
from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest
from telegram.error import BadRequest

from telegram_ai_agent.database.repository import StoryAudioWorkItem
from telegram_ai_agent.stories.audio import RenderedAudio, StoryAudioError
from telegram_ai_agent.stories.audio_worker import (
    STORY_AUDIO_COMPLETE,
    STORY_AUDIO_PROGRESS,
    StoryAudioWorker,
)


def _worker(tmp_path, bot, repository, provider):
    worker = StoryAudioWorker.__new__(StoryAudioWorker)
    worker.application = SimpleNamespace(bot=bot, bot_data={})
    worker.settings = SimpleNamespace(
        story_audio_max_concurrent_jobs=1,
        story_audio_storage_dir=tmp_path,
        gemini_tts_max_attempts=3,
        gemini_tts_retry_base_seconds=2,
    )
    worker.repository = repository
    worker.provider = provider
    worker._semaphore = __import__("asyncio").Semaphore(1)
    worker._tasks = set()
    return worker


@pytest.mark.asyncio
async def test_r2_upload_is_persisted_before_audio_job_completion(tmp_path):
    story_id = uuid4()
    work = StoryAudioWorkItem(audio_id=uuid4(), story_job_id=story_id, claim_token=uuid4(), chat_id=5,
                              story_text="story", genre="comedy", emotion_analysis=None, telegram_user_id=42)
    events = []
    audio_path = tmp_path / f"{story_id.hex}.wav"
    audio_path.write_bytes(b"synthetic-wav")
    checksum = hashlib.sha256(audio_path.read_bytes()).hexdigest()

    class Repository:
        async def set_story_audio_status_message(self, *_args):
            return True

        async def get_story_media_object(self, **_kwargs):
            return None

        async def begin_story_media_upload(self, **kwargs):
            events.append(("pending", kwargs["telegram_user_id"], kwargs["media_kind"]))
            return True

        async def complete_story_media_upload(self, **kwargs):
            events.append(("r2-complete", kwargs["media_kind"]))
            return True

        async def complete_story_audio_generation(self, *_args, **_kwargs):
            events.append(("audio-complete", None))
            return True

    class Provider:
        async def render(self, **_kwargs):
            events.append(("render", None))
            return RenderedAudio(audio_path, 12, audio_path.stat().st_size, checksum, {})

    class Store:
        async def upload_file(self, *_args, **kwargs):
            events.append(("r2-put", kwargs["content_type"]))

    worker = _worker(tmp_path, SimpleNamespace(send_message=AsyncMock(return_value=SimpleNamespace(message_id=1))),
                     Repository(), Provider())
    worker.settings.r2_enabled = True
    worker.settings.media_retention_days = 0
    worker.application.bot_data["media_store"] = Store()
    await worker._generate(work)
    assert [event[0] for event in events] == ["render", "pending", "r2-put", "r2-complete", "audio-complete"]
    assert events[1][1:] == (42, "narration_wav")


@pytest.mark.asyncio
async def test_r2_recovered_wav_avoids_unnecessary_gemini_generation(tmp_path):
    story_id = uuid4()
    work = StoryAudioWorkItem(audio_id=uuid4(), story_job_id=story_id, claim_token=uuid4(), chat_id=5,
                              story_text="story", genre="comedy", emotion_analysis=None, telegram_user_id=42)
    audio_path = tmp_path / f"{story_id.hex}.wav"
    with wave.open(str(audio_path), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(8000)
        wav.writeframes(b"\0\0" * 80)
    data = audio_path.read_bytes()
    checksum = hashlib.sha256(data).hexdigest()
    events = []

    class Repository:
        async def set_story_audio_status_message(self, *_args):
            return True

        async def get_story_media_object(self, **_kwargs):
            return SimpleNamespace(object_key="users/42/story/narration.wav", checksum_sha256=checksum,
                                   file_size_bytes=len(data), status="available")

        async def complete_story_media_upload(self, **_kwargs):
            events.append("media-complete")
            return True

        async def complete_story_audio_generation(self, *_args, **_kwargs):
            events.append("audio-complete")
            return True

    class Provider:
        async def render(self, **_kwargs):
            raise AssertionError("valid durable narration should be reused")

    class Store:
        async def download_file(self, *, destination, **_kwargs):
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(data)
            return destination

    worker = _worker(tmp_path, SimpleNamespace(send_message=AsyncMock(return_value=SimpleNamespace(message_id=1))),
                     Repository(), Provider())
    worker.settings.r2_enabled = True
    worker.settings.media_retention_days = 0
    worker.application.bot_data["media_store"] = Store()
    await worker._generate(work)
    assert events == ["media-complete", "audio-complete"]


@pytest.mark.asyncio
async def test_tts_uses_saved_final_story_and_sends_progress_before_generation(tmp_path):
    story_id = uuid4()
    work = StoryAudioWorkItem(
        audio_id=uuid4(), story_job_id=story_id, claim_token=uuid4(), chat_id=55,
        story_text="Exact final database story.", genre="horror",
        emotion_analysis={"dominant_emotion": "fear"}, generation_attempt_count=1,
    )
    events = []

    class Repository:
        async def set_story_audio_status_message(self, *_args):
            return True

        async def complete_story_audio_generation(self, *args, **kwargs):
            events.append("saved")
            return True

    class Provider:
        async def render(self, **kwargs):
            events.append("render")
            assert kwargs["story_text"] == "Exact final database story."
            assert kwargs["story_id"] == story_id
            return RenderedAudio(
                path=tmp_path / "safe.wav", duration_seconds=12, file_size_bytes=12,
                checksum_sha256="a" * 64, style_metadata={"instruction": "deep"},
            )

    async def send_message(*, text, **_kwargs):
        events.append("status")
        assert text == STORY_AUDIO_PROGRESS
        return SimpleNamespace(message_id=73)

    bot = SimpleNamespace(send_message=AsyncMock(side_effect=send_message))
    worker = _worker(tmp_path, bot, Repository(), Provider())
    await worker._generate(work)
    assert events == ["status", "render", "saved"]


@pytest.mark.asyncio
async def test_tts_failure_keeps_story_and_records_bounded_audio_failure(tmp_path):
    work = StoryAudioWorkItem(
        audio_id=uuid4(), story_job_id=uuid4(), claim_token=uuid4(), chat_id=56,
        story_text="Saved story remains untouched.", genre="comedy", emotion_analysis=None,
        generation_attempt_count=2,
    )
    recorded = []

    class Repository:
        async def set_story_audio_status_message(self, *_args):
            return True

        async def fail_story_audio_generation(self, *args, **kwargs):
            recorded.append((args, kwargs))
            return "pending"

    class Provider:
        async def render(self, **_kwargs):
            raise StoryAudioError("gemini_tts_provider_error")

    bot = SimpleNamespace(send_message=AsyncMock(return_value=SimpleNamespace(message_id=1)))
    worker = _worker(tmp_path, bot, Repository(), Provider())
    await worker._generate(work)
    assert recorded[0][1]["error_code"] == "gemini_tts_provider_error"
    assert recorded[0][1]["max_attempts"] == 3
    assert recorded[0][1]["retry_delay_seconds"] == 4
    assert not hasattr(work, "story_status")


@pytest.mark.asyncio
async def test_audio_failure_state_write_error_is_logged_without_masking_provider_error(tmp_path, caplog):
    work = StoryAudioWorkItem(
        audio_id=uuid4(), story_job_id=uuid4(), claim_token=uuid4(), chat_id=67,
        story_text="Saved final story", genre="comedy", emotion_analysis=None,
        generation_attempt_count=1,
    )

    class Repository:
        async def fail_story_audio_generation(self, *_args, **_kwargs):
            raise RuntimeError("database persistence unavailable")

    bot = SimpleNamespace(send_message=AsyncMock(return_value=SimpleNamespace(message_id=3)))
    worker = _worker(tmp_path, bot, Repository(), object())
    with caplog.at_level("ERROR", logger="telegram_ai_agent.stories.audio_worker"):
        await worker._record_generation_failure(work, StoryAudioError("gemini_tts_timeout", exception_class="TimeoutError"))
    record = next(record for record in caplog.records
                  if record.getMessage() == "Story audio failure state could not be persisted")
    assert record.error_code == "gemini_tts_timeout"
    assert record.database_exception_class == "RuntimeError"
    assert "database persistence unavailable" not in record.getMessage()


@pytest.mark.asyncio
async def test_telegram_document_failure_keeps_wav_for_retry_without_gemini_call(tmp_path):
    audio_path = tmp_path / "story.wav"
    audio_path.write_bytes(b"wav data")
    work = StoryAudioWorkItem(
        audio_id=uuid4(), story_job_id=uuid4(), claim_token=uuid4(), chat_id=57,
        story_text="", genre="horror", emotion_analysis=None,
        generation_attempt_count=1, delivery_attempt_count=1, audio_path=str(audio_path),
    )
    failures = []

    class Repository:
        async def fail_story_audio_delivery(self, *args, **kwargs):
            failures.append(kwargs)
            return "pending"

    provider = SimpleNamespace(render=AsyncMock())
    bot = SimpleNamespace(send_document=AsyncMock(side_effect=BadRequest("send failed")))
    worker = _worker(tmp_path, bot, Repository(), provider)
    await worker._deliver(work)
    provider.render.assert_not_awaited()
    assert audio_path.read_bytes() == b"wav data"
    assert failures[0]["error_code"] == "telegram_audio_delivery_failed"


@pytest.mark.asyncio
async def test_successful_audio_send_then_sends_completion_message_once(tmp_path):
    audio_path = tmp_path / "story.wav"
    audio_path.write_bytes(b"validated wav fixture")
    work = StoryAudioWorkItem(
        audio_id=uuid4(), story_job_id=uuid4(), claim_token=uuid4(), chat_id=58,
        story_text="", genre="adventure", emotion_analysis=None,
        audio_path=str(audio_path),
    )
    claimed = []
    completed = []

    class Repository:
        async def complete_story_audio_delivery(self, *args, **kwargs):
            completed.append(kwargs)
            return True

        async def claim_story_audio_completion_notice(self):
            if claimed:
                return None
            claimed.append(True)
            from telegram_ai_agent.database.repository import StoryAudioNotice
            return StoryAudioNotice(work.audio_id, work.chat_id, "completed", "sent")

        async def mark_story_audio_completion_notice_sent(self, audio_id):
            return audio_id == work.audio_id

    async def send_document(**kwargs):
        upload = kwargs["document"]
        assert upload.mimetype == "audio/wav"
        assert upload.filename == f"story_audio_{work.story_job_id.hex}.wav"
        assert upload.input_file_content.read() == b"validated wav fixture"
        return SimpleNamespace(document=SimpleNamespace(file_id="telegram-file-id"))

    bot = SimpleNamespace(
        send_document=AsyncMock(side_effect=send_document),
        send_message=AsyncMock(),
    )
    worker = _worker(tmp_path, bot, Repository(), object())
    await worker._deliver(work)
    await worker._notify_completed()
    await worker._notify_completed()
    assert bot.send_document.await_args.kwargs["document"].mimetype == "audio/wav"
    assert bot.send_document.await_args.kwargs["document"].filename == f"story_audio_{work.story_job_id.hex}.wav"
    assert completed == [{"telegram_file_id": "telegram-file-id"}]
    assert bot.send_message.await_count == 1
    assert bot.send_message.await_args.kwargs["text"] == STORY_AUDIO_COMPLETE
