from pathlib import Path
import asyncio
import logging
import shutil
from types import SimpleNamespace
from uuid import uuid4
from unittest.mock import AsyncMock

import pytest

from telegram_ai_agent.database.repository import StoryVideoWorkItem
from telegram_ai_agent.stories.video import StoryVideoError
from telegram_ai_agent.stories.video_worker import StoryVideoWorker, VIDEO_PROGRESS_TEXT, story_video_failure_message


def work_item(create_file=False, storage_root=None):
    output = None
    if create_file:
        output = Path(storage_root or Path.cwd()) / f"video-worker-test-{uuid4().hex}.mp4"
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_bytes(b"video")
    return StoryVideoWorkItem(
        video_id=uuid4(), story_job_id=uuid4(), audio_asset_id=uuid4(), claim_token=uuid4(),
        telegram_user_id=42, chat_id=99, conversation_id=uuid4(), story_text="story",
        genre="adventure", language="en", emotion_analysis={}, audio_path="narration.wav",
        story_duration_seconds=60, attempt_count=1, delivery_attempt_count=1,
        output_path=str(output) if output else None,
    )


_WORKER_ROOTS = []


@pytest.fixture(autouse=True)
def cleanup_worker_storage():
    yield
    for root in _WORKER_ROOTS:
        shutil.rmtree(root, ignore_errors=True)
    _WORKER_ROOTS.clear()


def worker(storage_root=None):
    app = SimpleNamespace(bot_data={"session_factory": object()}, bot=SimpleNamespace())
    root = storage_root or (Path.cwd() / ".tmp" / f"video-worker-test-{uuid4().hex}")
    _WORKER_ROOTS.append(root)
    settings = SimpleNamespace(story_video_max_concurrent_jobs=1, story_video_lease_seconds=900,
        story_video_max_attempts=3, story_video_storage_dir=root,
        story_video_http_timeout_seconds=1, cloudflare_api_token=None, cloudflare_account_id=None)
    instance = StoryVideoWorker(app, settings)
    return instance


@pytest.mark.asyncio
async def test_video_delivery_sends_to_job_chat_and_persists_file_id():
    instance = worker()
    item = work_item(create_file=True, storage_root=instance.settings.story_video_storage_dir)
    sent = SimpleNamespace(video=SimpleNamespace(file_id="telegram-file"))
    bot = SimpleNamespace(send_video=AsyncMock(return_value=sent))
    instance.application.bot = bot
    calls = []

    async def complete(*args, **kwargs):
        calls.append((args, kwargs))
        return True

    instance.repository.complete_story_video_delivery = complete
    await instance._deliver(item)
    assert bot.send_video.await_args.kwargs["chat_id"] == item.chat_id
    assert bot.send_video.await_args.kwargs["supports_streaming"] is True
    assert "caption" not in bot.send_video.await_args.kwargs
    assert not hasattr(bot, "send_message")
    assert calls[0][1]["telegram_file_id"] == "telegram-file"
    await instance.pipeline.close()
    Path(item.output_path).unlink()


@pytest.mark.asyncio
async def test_video_delivery_failure_keeps_completed_artifact_and_schedules_retry():
    instance = worker()
    item = work_item(create_file=True, storage_root=instance.settings.story_video_storage_dir)
    bot = SimpleNamespace(send_video=AsyncMock(side_effect=RuntimeError("upload failed")))
    instance.application.bot = bot
    calls = []

    async def fail(*args, **kwargs):
        calls.append((args, kwargs))
        return "pending"

    instance.repository.fail_story_video_delivery = fail
    await instance._deliver(item)
    assert calls[0][0][0] == item.video_id
    assert calls[0][1]["error_code"] == "telegram_video_delivery_failed"
    assert calls[0][1]["retry_delay_seconds"] > 0
    await instance.pipeline.close()
    Path(item.output_path).unlink()


@pytest.mark.asyncio
async def test_render_failure_records_video_error_without_touching_story_or_audio():
    item = work_item()
    instance = worker()

    async def render(_work, *, progress_callback=None):
        raise StoryVideoError("cloudflare_rate_limited", status_code=429, retry_after_seconds=17)

    instance.pipeline.render = render
    calls = []

    async def fail(*args, **kwargs):
        calls.append(kwargs)
        return "queued"

    instance.repository.fail_story_video_generation = fail
    await instance._render(item)
    assert calls[0]["error_code"] == "cloudflare_rate_limited"
    assert calls[0]["max_attempts"] == instance.settings.story_video_max_attempts
    assert calls[0]["retry_delay_seconds"] >= 17
    assert not hasattr(instance.repository, "fail_story_job")
    await instance.pipeline.close()


@pytest.mark.asyncio
async def test_video_worker_persists_r2_asset_before_completing_render(tmp_path, monkeypatch, caplog):
    async def fake_probe(*_args, **_kwargs):
        return {"duration": 12.0}

    monkeypatch.setattr("telegram_ai_agent.stories.video.probe_media_async", fake_probe)
    instance = worker(tmp_path / "video")
    item = work_item()
    events = []
    instance.settings.r2_enabled = True
    instance.settings.media_retention_days = 0
    instance.settings.story_audio_storage_dir = tmp_path / "audio"
    instance.settings.story_video_ffprobe = "ffprobe"

    class Store:
        async def upload_file(self, path, **kwargs):
            events.append(("put", path.name, kwargs["content_type"]))

    instance.application.bot_data["media_store"] = Store()
    instance.repository.get_story_media_object = AsyncMock(return_value=None)

    async def begin(**kwargs):
        events.append(("pending", kwargs["media_kind"], kwargs["telegram_user_id"]))
        return True

    async def complete_media(**kwargs):
        events.append(("r2-complete", kwargs["media_kind"]))
        return True

    async def complete_video(*_args, **_kwargs):
        events.append(("video-complete", None))
        return True

    instance.repository.begin_story_media_upload = begin
    instance.repository.complete_story_media_upload = complete_media
    instance.repository.complete_story_video_generation = complete_video
    failure_calls = []

    async def failed(*_args, **kwargs):
        failure_calls.append(kwargs)
        return "pending"

    instance.repository.fail_story_video_generation = failed

    async def render(_work, *, progress_callback=None):
        final = instance.settings.story_video_storage_dir / "jobs" / str(item.video_id) / "final_video.mp4"
        final.parent.mkdir(parents=True, exist_ok=True)
        final.write_bytes(b"synthetic-mp4")
        return final, {"scenes": ["saved"]}, "disabled"

    instance.pipeline.render = render
    await instance._render(item)
    assert not failure_calls, (failure_calls, getattr(caplog.records[-1], "exception_class", None),
                               getattr(caplog.records[-1], "error_code", None),
                               getattr(caplog.records[-1], "processing_stage", None))
    assert [event[0] for event in events] == ["pending", "put", "r2-complete", "video-complete"]
    assert events[0][1:] == ("final_video_mp4", item.telegram_user_id)
    await instance.pipeline.close()


@pytest.mark.asyncio
async def test_progress_updates_follow_render_stages_and_remove_after_delivery():
    instance = worker()
    item = work_item()
    item = item.__class__(**{**item.__dict__, "status_message_id": 777})
    bot = SimpleNamespace(
        edit_message_text=AsyncMock(),
        send_video=AsyncMock(return_value=SimpleNamespace(video=SimpleNamespace(file_id="file"))),
        delete_message=AsyncMock(),
    )
    instance.application.bot = bot

    async def render(_work, *, progress_callback):
        for stage in ("scene_plan_ready", "images_ready", "rendering"):
            await progress_callback(stage)
        await progress_callback("scene_plan_ready")
        output = instance.settings.story_video_storage_dir / f"progress-video-{uuid4().hex}.mp4"
        output.write_bytes(b"video")
        return output, {"scenes": []}, "disabled"

    saved_paths = []

    async def complete(*_args, **kwargs):
        saved_paths.append(kwargs["output_path"])
        return True

    instance.pipeline.render = render
    instance.repository.complete_story_video_generation = complete
    await instance._render(item)
    expected = [VIDEO_PROGRESS_TEXT[key] for key in (
        "job_created", "scene_plan_ready", "images_ready", "rendering"
    )]
    assert [call.kwargs["text"] for call in bot.edit_message_text.await_args_list] == expected
    Path(saved_paths[0]).unlink()
    restarted = worker(instance.settings.story_video_storage_dir)
    restarted.application.bot.edit_message_text = AsyncMock()
    await restarted._update_progress(item, "job_created")
    restarted.application.bot.edit_message_text.assert_not_awaited()
    await restarted.pipeline.close()
    item = work_item(create_file=True, storage_root=instance.settings.story_video_storage_dir)
    item = item.__class__(**{**item.__dict__, "status_message_id": 777})
    instance._progress_message_ids[item.video_id] = 777
    instance.repository.complete_story_video_delivery = AsyncMock(return_value=True)
    await instance._deliver(item)
    bot.delete_message.assert_awaited_once_with(chat_id=item.chat_id, message_id=777)
    await instance.pipeline.close()


@pytest.mark.asyncio
async def test_render_failure_logs_safe_details_and_never_completes_video(caplog):
    item = work_item()
    instance = worker()

    async def render(_work, *, progress_callback=None):
        raise StoryVideoError("scene_plan_response_invalid", detail="scene_plan_schema_validation_failed field=scenes")

    completed = AsyncMock(return_value=True)
    failed = AsyncMock(return_value="failed")
    instance.pipeline.render = render
    instance.repository.complete_story_video_generation = completed
    instance.repository.fail_story_video_generation = failed
    with caplog.at_level(logging.ERROR, logger="telegram_ai_agent.stories.video_worker"):
        await instance._render(item)
    assert failed.await_count == 1
    completed.assert_not_awaited()
    record = next(record for record in caplog.records if record.message == "Story video render failed")
    assert record.processing_stage == "scene_analysis"
    assert record.correlation_id == str(item.video_id)
    assert record.story_job_id == str(item.story_job_id)
    assert record.video_job_id == str(item.video_id)
    assert record.attempt_number == item.attempt_count
    assert record.exception_message == "scene_plan_schema_validation_failed field=scenes"
    assert record.traceback
    assert "story_text" not in record.__dict__ and "audio_path" not in record.__dict__
    await instance.pipeline.close()


@pytest.mark.asyncio
async def test_terminal_cloudflare_failure_notifies_original_chat_once_with_safe_reason():
    item = work_item()
    item = item.__class__(**{**item.__dict__, "story_text": "PRIVATE_STORY_CONTENT_8aa91"})
    instance = worker()
    instance._update_progress = AsyncMock()
    bot = SimpleNamespace(send_message=AsyncMock())
    instance.application.bot = bot
    states = ["failed", None]
    failure_calls = []

    async def render(_work, *, progress_callback):
        await progress_callback("scene_plan_ready")
        raise StoryVideoError(
            "cloudflare_request_rejected", status_code=400,
            provider_error_code=10042,
            provider_error_message="prompt field rejected: invalid value",
            response_content_type="application/json", provider_response_state="structured_error",
            cf_ray_id="safe-ray-id", model_id="@cf/black-forest-labs/flux-1-schnell",
            scene_number=5, processing_stage="scene_image_generation",
            video_job_id=str(item.video_id),
        )

    async def fail(*_args, **kwargs):
        failure_calls.append(kwargs)
        return states.pop(0)

    instance.pipeline.render = render
    instance.repository.fail_story_video_generation = fail
    await instance._render(item)
    await instance._render(item)  # A lost/cleared claim cannot send a duplicate notice.

    assert len(failure_calls) == 2
    assert failure_calls[0]["max_attempts"] == item.attempt_count
    assert bot.send_message.await_count == 1
    notice = bot.send_message.await_args.kwargs
    assert notice["chat_id"] == item.chat_id
    assert "scene image generation" in notice["text"]
    assert "10042" in notice["text"] and "prompt field rejected" in notice["text"]
    assert "not automatically retried" in notice["text"]
    assert item.story_text not in notice["text"]
    await instance.pipeline.close()


@pytest.mark.asyncio
async def test_transient_cloudflare_failure_is_bounded_and_not_notified_before_exhaustion():
    item = work_item()
    instance = worker()
    instance._update_progress = AsyncMock()
    bot = SimpleNamespace(send_message=AsyncMock())
    instance.application.bot = bot
    recorded = []

    async def render(_work, *, progress_callback):
        await progress_callback("scene_plan_ready")
        raise StoryVideoError("cloudflare_server_error", status_code=503,
                              provider_error_code=1010, provider_error_message="capacity unavailable")

    async def fail(*_args, **kwargs):
        recorded.append(kwargs)
        return "queued" if len(recorded) == 1 else "failed"

    instance.pipeline.render = render
    instance.repository.fail_story_video_generation = fail
    await instance._render(item)
    assert bot.send_message.await_count == 0
    await instance._render(item)
    assert bot.send_message.await_count == 1
    assert len(recorded) == 2
    assert all(call["max_attempts"] == instance.settings.story_video_max_attempts for call in recorded)
    await instance.pipeline.close()


@pytest.mark.asyncio
async def test_failure_notice_send_error_does_not_change_persisted_job_state(caplog):
    item = work_item()
    instance = worker()
    instance._update_progress = AsyncMock()
    bot = SimpleNamespace(send_message=AsyncMock(side_effect=RuntimeError("private Telegram error")))
    instance.application.bot = bot
    persisted = {"status": None}

    async def render(_work, *, progress_callback):
        await progress_callback("scene_plan_ready")
        raise StoryVideoError("cloudflare_authentication_failed", status_code=403)

    async def fail(*_args, **_kwargs):
        persisted["status"] = "failed"
        return persisted["status"]

    instance.pipeline.render = render
    instance.repository.fail_story_video_generation = fail
    await instance._render(item)
    assert persisted["status"] == "failed"
    assert bot.send_message.await_count == 1
    assert "private Telegram error" not in caplog.text
    await instance.pipeline.close()


def test_story_video_failure_message_handles_missing_provider_reason_without_guessing():
    error = StoryVideoError("cloudflare_request_rejected", status_code=400)
    message = story_video_failure_message(error, "scene_plan_ready")
    assert "scene image generation" in message
    assert "reason could not be determined" in message
    assert "not automatically retried" in message


@pytest.mark.asyncio
async def test_failure_persistence_error_does_not_hide_original_render_failure(caplog):
    item = work_item()
    instance = worker()

    async def render(_work, *, progress_callback=None):
        raise StoryVideoError("rendered_video_validation_failed")

    async def fail(*_args, **_kwargs):
        raise RuntimeError("database persistence unavailable")

    instance.pipeline.render = render
    instance.repository.fail_story_video_generation = fail
    with caplog.at_level(logging.ERROR, logger="telegram_ai_agent.stories.video_worker"):
        await instance._render(item)
    messages = [record.getMessage() for record in caplog.records]
    assert "Story video failure state could not be persisted" in messages
    assert "Story video render failed" in messages
    record = next(r for r in caplog.records if r.getMessage() == "Story video render failed")
    assert record.error_code == "rendered_video_validation_failed"
    assert record.processing_stage == "scene_analysis"
    assert "database persistence unavailable" not in record.getMessage()
    await instance.pipeline.close()


@pytest.mark.asyncio
async def test_explicit_video_recovery_uses_worker_render_path_and_exact_job_ids(tmp_path):
    from datetime import datetime, timezone

    instance = worker()
    item = work_item()
    output = instance.settings.story_video_storage_dir / "recovered.mp4"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_bytes(b"validated recovered video")
    instance.repository.claim_failed_story_video_for_recovery = AsyncMock(return_value=item)
    instance.repository.complete_story_video_generation = AsyncMock(return_value=True)

    async def render(_work, *, progress_callback=None):
        return output, {"scene_count": 7}, "disabled"

    instance.pipeline.render = render
    cutoff = datetime(2026, 1, 1, tzinfo=timezone.utc)
    recovered = await instance.recover_failed_job_once(
        item.video_id, expected_story_job_id=item.story_job_id,
        expected_audio_asset_id=item.audio_asset_id,
        expected_error_code="rendered_video_validation_failed", created_after=cutoff,
    )
    claim = instance.repository.claim_failed_story_video_for_recovery.await_args.kwargs
    instance.repository.complete_story_video_generation.assert_awaited_once()
    assert recovered is True
    assert claim["expected_story_job_id"] == item.story_job_id
    assert claim["expected_audio_asset_id"] == item.audio_asset_id
    assert claim["expected_error_code"] == "rendered_video_validation_failed"
    assert claim["created_after"] == cutoff
    output.unlink()
    await instance.pipeline.close()


@pytest.mark.asyncio
async def test_stale_progress_message_falls_back_to_new_message_without_failing():
    item = work_item()
    item = item.__class__(**{**item.__dict__, "status_message_id": 123})
    instance = worker()
    sent = SimpleNamespace(message_id=456)
    bot = SimpleNamespace(
        edit_message_text=AsyncMock(side_effect=RuntimeError("message unavailable")),
        send_message=AsyncMock(return_value=sent),
    )
    instance.application.bot = bot
    instance.repository.set_story_audio_status_message = AsyncMock()
    await instance._update_progress(item, "job_created")
    bot.send_message.assert_awaited_once_with(chat_id=item.chat_id, text=VIDEO_PROGRESS_TEXT["job_created"])
    instance.repository.set_story_audio_status_message.assert_awaited_once_with(item.audio_asset_id, 456)
    await instance.pipeline.close()


@pytest.mark.asyncio
async def test_progress_delivery_failures_do_not_block_render_or_final_video_upload():
    instance = worker()
    item = work_item()
    item = item.__class__(**{**item.__dict__, "status_message_id": 123})
    bot = SimpleNamespace(
        edit_message_text=AsyncMock(side_effect=RuntimeError("edit rejected")),
        send_message=AsyncMock(side_effect=RuntimeError("send rejected")),
        send_video=AsyncMock(return_value=SimpleNamespace(video=SimpleNamespace(file_id="uploaded"))),
    )
    instance.application.bot = bot
    output = instance.settings.story_video_storage_dir / f"progress-failure-video-{uuid4().hex}.mp4"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_bytes(b"video")

    async def render(_work, *, progress_callback):
        await progress_callback("scene_plan_ready")
        await progress_callback("images_ready")
        await progress_callback("rendering")
        return output, {"scenes": []}, "disabled"

    instance.pipeline.render = render
    instance.repository.complete_story_video_generation = AsyncMock(return_value=True)
    instance.repository.complete_story_video_delivery = AsyncMock(return_value=True)
    await instance._render(item)
    delivery = item.__class__(**{**item.__dict__, "output_path": str(output)})
    await instance._deliver(delivery)
    assert instance.repository.complete_story_video_generation.await_count == 1
    assert bot.send_video.await_count == 1
    assert instance.repository.complete_story_video_delivery.await_count == 1
    output.unlink()
    await instance.pipeline.close()


@pytest.mark.asyncio
async def test_long_video_work_renews_lease_to_prevent_duplicate_claims():
    item = work_item()
    instance = worker()
    instance.settings.story_video_lease_seconds = 3
    renewals = []

    async def renew(video_id, token, lease):
        renewals.append((video_id, token, lease))
        return True

    instance.repository.renew_story_video_generation_lease = renew
    owner = asyncio.current_task()
    task = asyncio.create_task(instance._maintain_lease(item, delivery=False, owner=owner))
    await asyncio.sleep(1.1)
    task.cancel()
    await asyncio.gather(task, return_exceptions=True)
    await instance.pipeline.close()
    assert renewals == [(item.video_id, item.claim_token, 3)]
