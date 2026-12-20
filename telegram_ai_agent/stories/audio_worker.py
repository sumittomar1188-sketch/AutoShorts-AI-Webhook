"""Durable, bounded worker for Story Agent TTS generation and audio delivery."""

import asyncio
import logging
import math
from pathlib import Path
from uuid import uuid4

from telegram import InputFile
from telegram.error import RetryAfter

from telegram_ai_agent.database.repository import Repository, StoryAudioWorkItem
from telegram_ai_agent.database.schema_diagnostics import safe_story_schema_diagnostic
from telegram_ai_agent.observability import log_context, safe_database_error_fields
from telegram_ai_agent.stories.audio import (
    GEMINI_TTS_MODEL,
    GEMINI_TTS_VOICE,
    GeminiStoryTTS,
    StoryAudioError,
    _inspect_wav,
    select_narration_style,
)
from telegram_ai_agent.stories.media_storage import object_key, sha256_file

logger = logging.getLogger(__name__)
AUDIO_DRAIN_GRACE_SECONDS = 30
AUDIO_CANCEL_TIMEOUT_SECONDS = 10
STORY_AUDIO_PROGRESS = "Aapki story ka audio generate ho raha hai... \U0001f399\ufe0f"
STORY_AUDIO_COMPLETE = "Aapki story ka audio successfully generate ho gaya hai! \U0001f3a7"


class StoryAudioWorker:
    def __init__(self, application, settings):
        self.application = application
        self.settings = settings
        self.repository = Repository(application.bot_data["session_factory"])
        self.provider = GeminiStoryTTS(settings)
        self.worker_id = uuid4().hex
        self._stopping = asyncio.Event()
        self._tasks: set[asyncio.Task] = set()
        self._shutdown_complete = asyncio.Event()
        self._started = False
        self._semaphore = asyncio.Semaphore(settings.story_audio_max_concurrent_jobs)

    async def start(self) -> None:
        self._started = True
        self._stopping.clear()
        try:
            while not self._stopping.is_set():
                claimed = False
                try:
                    while (
                        not self._stopping.is_set()
                        and len(self._tasks) < self.settings.story_audio_max_concurrent_jobs
                    ):
                        work = await self.repository.claim_next_story_audio_generation(
                            self.worker_id,
                            self.settings.story_audio_job_lease_seconds,
                            self.settings.gemini_tts_max_attempts,
                        )
                        if work is not None:
                            self._track(asyncio.create_task(self._generate(work)))
                            claimed = True
                            continue
                        work = await self.repository.claim_next_story_audio_delivery(
                            self.worker_id,
                            self.settings.story_audio_job_lease_seconds,
                            self.settings.gemini_tts_max_attempts,
                        )
                        if work is None:
                            break
                        self._track(asyncio.create_task(self._deliver(work)))
                        claimed = True
                    await self._notify_completed()
                    await self._notify_failed()
                    if not claimed:
                        await asyncio.sleep(self.settings.story_worker_poll_seconds)
                except asyncio.CancelledError:
                    break
                except Exception as exc:
                    diagnostic = safe_story_schema_diagnostic(exc)
                    fields = safe_database_error_fields(exc)
                    if diagnostic and diagnostic.get("schema_object", "").startswith("story_audio_assets"):
                        logger.error(
                            "Story audio worker cannot start: apply migrations through 0005_story_audio_assets",
                            extra=diagnostic,
                        )
                        return
                    logger.error("Story audio worker poll failed", extra=fields)
                    await asyncio.sleep(self.settings.story_worker_poll_seconds)
        finally:
            drained = await self._drain_tasks()
            if drained:
                try:
                    await self.provider.close()
                except Exception as exc:
                    logger.error("Gemini TTS client cleanup failed", extra={"exception_class": type(exc).__name__})
                self._shutdown_complete.set()
                self._started = False

    async def stop(self) -> None:
        self._stopping.set()
        if not self._started and not self._shutdown_complete.is_set():
            await self.provider.close()
            self._shutdown_complete.set()

    async def _generate(self, work: StoryAudioWorkItem) -> None:
        async with self._semaphore:
            if not work.story_text:
                await self._record_generation_failure(work, StoryAudioError("empty_saved_story"))
                return
            try:
                try:
                    if work.status_message_id is not None:
                        try:
                            status = await self.application.bot.edit_message_text(
                                chat_id=work.chat_id,
                                message_id=work.status_message_id,
                                text=STORY_AUDIO_PROGRESS,
                            )
                        except Exception:
                            status = await self.application.bot.send_message(
                                chat_id=work.chat_id, text=STORY_AUDIO_PROGRESS
                            )
                    else:
                        status = await self.application.bot.send_message(
                            chat_id=work.chat_id, text=STORY_AUDIO_PROGRESS
                        )
                    await self.repository.set_story_audio_status_message(work.audio_id, status.message_id)
                except Exception as exc:
                    logger.warning(
                        "Story audio progress message failed; generation will continue",
                        extra={"exception_class": type(exc).__name__},
                    )
                storage_dir = Path(self.settings.story_audio_storage_dir)
                media_store = getattr(self.application, "bot_data", {}).get("media_store")
                style = select_narration_style(work.genre, work.emotion_analysis)
                rendered = None
                durable_recovered = False
                if getattr(self.settings, "r2_enabled", False) and media_store is not None:
                    saved = await self.repository.get_story_media_object(
                        story_job_id=work.story_job_id, telegram_user_id=work.telegram_user_id,
                        media_kind="narration_wav",
                    )
                    if saved is not None:
                        try:
                            restored = await media_store.download_file(
                                key=saved.object_key, destination=storage_dir / f"{work.story_job_id.hex}.wav",
                                expected_checksum=saved.checksum_sha256, expected_size=saved.file_size_bytes,
                                storage_root=storage_dir,
                            )
                            rendered = _inspect_wav(restored, style)
                            durable_recovered = True
                            logger.info("Recovered original narration from durable media storage", extra=log_context(
                                story_job_id=str(work.story_job_id), media_kind="narration_wav",
                                media_recovery="r2_checksum_verified",
                            ))
                        except Exception as exc:
                            logger.warning("Stored narration could not be recovered; provider generation may retry",
                                           extra=log_context(story_job_id=str(work.story_job_id),
                                                             exception_class=type(exc).__name__,
                                                             error_code=getattr(exc, "code", "audio_recovery_failed")))
                if rendered is None:
                    rendered = await self.provider.render(
                        story_id=work.story_job_id,
                        story_text=work.story_text,
                        genre=work.genre,
                        emotion_analysis=work.emotion_analysis,
                        storage_dir=storage_dir,
                    )
                if getattr(self.settings, "r2_enabled", False):
                    if media_store is None:
                        raise StoryAudioError("r2_media_store_unavailable")
                    key = object_key(work.telegram_user_id, work.story_job_id, "narration_wav")
                    if not durable_recovered:
                        prepared = await self.repository.begin_story_media_upload(
                            story_job_id=work.story_job_id, telegram_user_id=work.telegram_user_id,
                            media_kind="narration_wav", object_key=key,
                            checksum_sha256=rendered.checksum_sha256,
                            file_size_bytes=rendered.file_size_bytes,
                            duration_seconds=rendered.duration_seconds,
                            retention_days=self.settings.media_retention_days,
                        )
                        if not prepared:
                            raise StoryAudioError("r2_media_record_conflict")
                        await media_store.upload_file(rendered.path, key=key,
                                                      checksum_sha256=rendered.checksum_sha256,
                                                      content_type="audio/wav")
                    if not await self.repository.complete_story_media_upload(
                        story_job_id=work.story_job_id, telegram_user_id=work.telegram_user_id,
                        media_kind="narration_wav", object_key=key,
                        checksum_sha256=rendered.checksum_sha256,
                    ):
                        raise StoryAudioError("r2_media_completion_not_persisted")
                completed = await self.repository.complete_story_audio_generation(
                    work.audio_id,
                    work.claim_token,
                    path=str(rendered.path),
                    duration_seconds=rendered.duration_seconds,
                    file_size_bytes=rendered.file_size_bytes,
                    voice=GEMINI_TTS_VOICE,
                    model=GEMINI_TTS_MODEL,
                    style_metadata=rendered.style_metadata,
                    checksum=rendered.checksum_sha256,
                    enqueue_video=bool(getattr(self.application, "bot_data", {}).get("story_video_runtime_enabled", False)),
                    video_enqueue_after=getattr(self.settings, "story_video_enqueue_after", None),
                )
                logger.info(
                    "Story audio generation completed",
                    extra=log_context(
                        story_job_id=str(work.story_job_id), audio_status="completed",
                        audio_duration_seconds=round(rendered.duration_seconds, 3),
                        audio_file_size_bytes=rendered.file_size_bytes,
                    ),
                )
                if not completed:
                    logger.warning("Story audio generation claim was lost", extra={"story_job_id": str(work.story_job_id)})
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                await self._record_generation_failure(
                    work,
                    exc if isinstance(exc, StoryAudioError) else StoryAudioError(
                        "story_audio_generation_failed", exception_class=type(exc).__name__
                    ),
                )

    async def _record_generation_failure(self, work: StoryAudioWorkItem, error: StoryAudioError) -> None:
        delay = self._retry_delay(work)
        try:
            status = await self.repository.fail_story_audio_generation(
                work.audio_id,
                work.claim_token,
                max_attempts=self.settings.gemini_tts_max_attempts,
                retry_delay_seconds=delay,
                error_code=error.code,
            )
        except Exception as persistence_error:
            logger.error("Story audio failure state could not be persisted", extra=log_context(
                story_job_id=str(work.story_job_id), audio_asset_id=str(work.audio_id),
                error_code=error.code, **safe_database_error_fields(persistence_error),
            ))
            return
        logger.error(
            "Story audio generation failed",
            extra=log_context(
                story_job_id=str(work.story_job_id), exception_class=error.exception_class or type(error).__name__,
                error_code=error.code, final_status=status,
            ),
        )

    async def _deliver(self, work: StoryAudioWorkItem) -> None:
        async with self._semaphore:
            try:
                audio_path = Path(work.audio_path) if work.audio_path else None
                media_store = getattr(self.application, "bot_data", {}).get("media_store")
                if getattr(self.settings, "r2_enabled", False) and media_store is not None:
                    saved = await self.repository.get_story_media_object(
                        story_job_id=work.story_job_id, telegram_user_id=work.telegram_user_id,
                        media_kind="narration_wav",
                    )
                    if saved is not None and (
                        audio_path is None or not audio_path.is_file()
                        or sha256_file(audio_path) != saved.checksum_sha256
                    ):
                        root = Path(self.settings.story_audio_storage_dir).resolve()
                        audio_path = await media_store.download_file(
                            key=saved.object_key, destination=root / f"{work.story_job_id.hex}.wav",
                            expected_checksum=saved.checksum_sha256, expected_size=saved.file_size_bytes,
                            storage_root=root,
                        )
                if work.telegram_file_id:
                    document_input = work.telegram_file_id
                elif audio_path is not None and audio_path.is_file():
                    filename = f"story_audio_{work.story_job_id.hex}.wav"
                    with audio_path.open("rb") as audio_file:
                        document_input = InputFile(
                            audio_file, filename=filename, read_file_handle=False
                        )
                        document_input.mimetype = "audio/wav"
                        message = await self.application.bot.send_document(
                            chat_id=work.chat_id, document=document_input
                        )
                else:
                    raise StoryAudioError("saved_wav_artifact_unavailable")
                if work.telegram_file_id:
                    message = await self.application.bot.send_document(
                        chat_id=work.chat_id, document=document_input
                    )
                document = getattr(message, "document", None)
                file_id = getattr(document, "file_id", None)
                delivered = await self.repository.complete_story_audio_delivery(
                    work.audio_id, work.claim_token, telegram_file_id=file_id
                )
                if not delivered:
                    logger.warning("Story audio delivery claim was lost", extra={"story_job_id": str(work.story_job_id)})
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                retry_after = getattr(exc, "retry_after", None)
                if hasattr(retry_after, "total_seconds"):
                    retry_after = retry_after.total_seconds()
                if isinstance(exc, RetryAfter) and isinstance(retry_after, (int, float)):
                    delay = max(1, math.ceil(retry_after))
                else:
                    delay = self._retry_delay(work, delivery=True)
                code = "telegram_retry_after" if isinstance(exc, RetryAfter) else "telegram_audio_delivery_failed"
                try:
                    status = await self.repository.fail_story_audio_delivery(
                        work.audio_id,
                        work.claim_token,
                        max_attempts=self.settings.gemini_tts_max_attempts,
                        retry_delay_seconds=delay,
                        error_code=code,
                    )
                except Exception as persistence_error:
                    logger.error("Story audio delivery failure state could not be persisted", extra=log_context(
                        story_job_id=str(work.story_job_id), audio_asset_id=str(work.audio_id),
                        error_code=code, **safe_database_error_fields(persistence_error),
                    ))
                    return
                logger.error(
                    "Story audio delivery failed; saved WAV remains available for retry",
                    extra=log_context(
                        story_job_id=str(work.story_job_id), exception_class=type(exc).__name__,
                        error_code=code, final_status=status, retry_delay_seconds=delay,
                    ),
                )

    def _retry_delay(self, work: StoryAudioWorkItem, *, delivery: bool = False) -> int:
        attempts = work.delivery_attempt_count if delivery else work.generation_attempt_count
        base = self.settings.gemini_tts_retry_base_seconds
        # Deterministic bounded exponential scheduling; no sleeping while holding a job claim.
        return max(1, math.ceil(base * (2 ** max(0, attempts - 1))))

    async def _notify_completed(self) -> None:
        notice = await self.repository.claim_story_audio_completion_notice()
        if notice is None:
            return
        try:
            await self.application.bot.send_message(chat_id=notice.chat_id, text=STORY_AUDIO_COMPLETE)
            await self.repository.mark_story_audio_completion_notice_sent(notice.audio_id)
        except Exception as exc:
            logger.error(
                "Story audio completion message failed",
                extra={"exception_class": type(exc).__name__, "story_audio_id": str(notice.audio_id)},
            )

    async def _notify_failed(self) -> None:
        notice = await self.repository.claim_story_audio_failure_notice()
        if notice is None:
            return
        text = (
            "Aapki story ka audio generate nahi ho saka. Aapki story surakshit hai; kripya baad mein phir koshish karein."
            if notice.generation_status == "failed"
            else "Audio file tayyar hai, lekin Telegram par bheji nahi ja saki. WAV file retry ke liye surakshit rakhi gayi hai."
        )
        try:
            await self.application.bot.send_message(chat_id=notice.chat_id, text=text)
        except Exception as exc:
            logger.error(
                "Story audio failure message failed",
                extra={"exception_class": type(exc).__name__, "story_audio_id": str(notice.audio_id)},
            )

    def _track(self, task: asyncio.Task) -> None:
        self._tasks.add(task)
        task.add_done_callback(self._task_finished)

    def _task_finished(self, task: asyncio.Task) -> None:
        self._tasks.discard(task)
        if task.cancelled():
            return
        try:
            error = task.exception()
        except asyncio.CancelledError:
            return
        if error is not None:
            logger.error("Story audio worker child task failed", extra={"exception_class": type(error).__name__})

    async def _drain_tasks(self) -> bool:
        tasks = {task for task in self._tasks if not task.done()}
        if not tasks:
            return True
        _, pending = await asyncio.wait(tasks, timeout=AUDIO_DRAIN_GRACE_SECONDS)
        if pending:
            for task in pending:
                task.cancel()
            _, pending = await asyncio.wait(pending, timeout=AUDIO_CANCEL_TIMEOUT_SECONDS)
        if pending:
            logger.error(
                "Story audio tasks did not stop; worker resources remain open",
                extra={"child_task_count": len(pending)},
            )
            return False
        await asyncio.gather(*tasks, return_exceptions=True)
        return True
