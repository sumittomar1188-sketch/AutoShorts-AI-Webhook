"""Independent durable worker for Story-to-Video rendering and delivery."""

import asyncio
from dataclasses import replace
import json
import logging
import math
from pathlib import Path
import traceback
from uuid import uuid4

from telegram import InputFile
from telegram.error import RetryAfter

from telegram_ai_agent.database.repository import Repository
from telegram_ai_agent.database.schema_diagnostics import safe_story_schema_diagnostic
from telegram_ai_agent.observability import log_context, safe_database_error_fields, sanitize_log_text
from telegram_ai_agent.stories.video import (
    StoryScenePlan, StoryVideoError, StoryVideoPipeline, validate_final_video_artifact,
    validate_scene_plan,
)
from telegram_ai_agent.stories.media_storage import object_key, sha256_file

logger = logging.getLogger(__name__)
VIDEO_DRAIN_TIMEOUT = 30
VIDEO_FAILURE_STAGE_LABELS = {
    "scene_analysis": "scene analysis",
    "scene_plan_ready": "scene image generation",
    "images_ready": "video rendering",
    "rendering": "video rendering",
    "final_validation": "final video validation",
}
VIDEO_PROGRESS_TEXT = {
    "job_created": "🎬 Aapki story ka video generation start ho gaya hai!",
    "scene_plan_ready": "🎨 Aapki story ke 7 scenes plan ho gaye hain. Images generate ho rahi hain...",
    "images_ready": "🖼️ Saare 7 scenes ready hain! Video editing start ho rahi hai...",
    "rendering": "🎞️ Aapki video render ho rahi hai. Please wait...",
}


def story_video_failure_message(error: BaseException, stage: str) -> str:
    """Build a bounded, user-safe terminal failure message from provider diagnostics."""
    stage_label = VIDEO_FAILURE_STAGE_LABELS.get(stage, "video preparation")
    prefix = f"Your story video could not be prepared during {stage_label}."
    status = getattr(error, "status_code", None)
    provider_code = getattr(error, "provider_error_code", None)
    provider_message = getattr(error, "provider_error_message", None)
    if status in {401, 403}:
        return (prefix + " The image service rejected authorization. This needs a configuration or permission "
                "fix; automatic retry is disabled for this failure.")
    if status == 429:
        delay = getattr(error, "retry_after_seconds", None)
        wait = f" Wait about {int(delay)} seconds before retrying." if isinstance(delay, (int, float)) and delay > 0 else " Please try again later."
        return prefix + " The image service rate-limited the request." + wait
    if isinstance(status, int) and status >= 500:
        return prefix + " The image service is temporarily unavailable. Retrying later may work."
    if getattr(error, "code", None) in {"cloudflare_timeout", "cloudflare_connection_error"}:
        return prefix + " The image service could not be reached. Retrying later may work."
    if isinstance(status, int) and 400 <= status < 500:
        details = []
        if provider_code is not None:
            details.append(f"code {provider_code}")
        if isinstance(provider_message, str) and provider_message.strip():
            details.append(provider_message[:240])
        if details:
            reason = "; ".join(details)
            return (prefix + f" Cloudflare rejected the request ({reason}). "
                    "This client error was not automatically retried.")
        return (prefix + f" The provider returned HTTP {status}, but its reason could not be determined. "
                "This client error was not automatically retried.")
    return prefix + " The reason could not be determined. Please try again later."


class StoryVideoWorker:
    def __init__(self, application, settings):
        self.application = application
        self.settings = settings
        self.repository = Repository(application.bot_data["session_factory"])
        self.pipeline = StoryVideoPipeline(settings)
        self.worker_id = uuid4().hex
        self._stopping = asyncio.Event()
        self._tasks: set[asyncio.Task] = set()
        self._semaphore = asyncio.Semaphore(settings.story_video_max_concurrent_jobs)
        self._started = False
        self._shutdown_complete = asyncio.Event()
        self._progress_message_ids: dict[object, int] = {}
        self._progress_stages: dict[object, set[str]] = {}

    async def start(self):
        self._started = True
        self._stopping.clear()
        try:
            while not self._stopping.is_set():
                claimed = False
                try:
                    enqueue_after = self.settings.story_video_enqueue_after
                    reconciled = await self.repository.reconcile_missing_story_video_jobs(
                        created_after=enqueue_after
                    )
                    if reconciled:
                        logger.info("Reconciled durable Story video jobs", extra={"reconciled_job_count": reconciled})
                    while not self._stopping.is_set() and len(self._tasks) < self.settings.story_video_max_concurrent_jobs:
                        work = await self.repository.claim_next_story_video(
                            self.settings.story_video_lease_seconds, self.settings.story_video_max_attempts,
                            created_after=enqueue_after,
                        )
                        if work is None:
                            break
                        self._track(asyncio.create_task(self._render(work), name=f"story-video-{work.video_id}"))
                        claimed = True
                    while not self._stopping.is_set() and len(self._tasks) < self.settings.story_video_max_concurrent_jobs:
                        work = await self.repository.claim_next_story_video_delivery(
                            self.settings.story_video_lease_seconds, self.settings.story_video_max_attempts,
                            created_after=enqueue_after,
                        )
                        if work is None:
                            break
                        self._track(asyncio.create_task(self._deliver(work), name=f"story-video-delivery-{work.video_id}"))
                        claimed = True
                    if not claimed:
                        await asyncio.sleep(self.settings.story_video_poll_seconds)
                except asyncio.CancelledError:
                    break
                except Exception as exc:
                    diagnostic = safe_story_schema_diagnostic(exc)
                    if diagnostic and diagnostic.get("schema_object", "").startswith("story_video_jobs"):
                        logger.error("Story video worker stopped: apply additive migration 0006_story_video_jobs", extra=diagnostic)
                        return
                    logger.error("Story video worker poll failed", extra={
                        "exception_class": type(exc).__name__, **(diagnostic or {})
                    })
                    await asyncio.sleep(self.settings.story_video_poll_seconds)
        finally:
            drained = await self._drain()
            if drained:
                await self.pipeline.close()
                self._shutdown_complete.set()
                self._started = False

    async def stop(self):
        self._stopping.set()
        if not self._started and not self._shutdown_complete.is_set():
            await self.pipeline.close()
            self._shutdown_complete.set()

    async def recover_failed_job_once(
        self, video_id, *, expected_story_job_id, expected_audio_asset_id,
        expected_error_code: str, created_after,
    ) -> bool:
        """Run one compare-and-set recovery through the standard render worker path."""
        work = await self.repository.claim_failed_story_video_for_recovery(
            video_id, expected_story_job_id=expected_story_job_id,
            expected_audio_asset_id=expected_audio_asset_id,
            expected_error_code=expected_error_code,
            lease_seconds=self.settings.story_video_lease_seconds,
            max_attempts=self.settings.story_video_max_attempts,
            created_after=created_after,
        )
        if work is None:
            return False
        await self._render(work)
        return True

    async def _render(self, work):
        async with self._semaphore:
            owner = asyncio.current_task()
            heartbeat = asyncio.create_task(self._maintain_lease(work, delivery=False, owner=owner))
            stage = {"name": "job_created"}
            try:
                await self._update_progress(work, "job_created")

                async def progress_callback(next_stage: str) -> None:
                    stage["name"] = next_stage
                    await self._update_progress(work, next_stage)

                stage["name"] = "scene_analysis"
                media_store = self.application.bot_data.get("media_store")
                if getattr(self.settings, "r2_enabled", False) and media_store is None:
                    raise StoryVideoError("r2_media_store_unavailable")
                if getattr(self.settings, "r2_enabled", False):
                    audio_saved = await self.repository.get_story_media_object(
                        story_job_id=work.story_job_id, telegram_user_id=work.telegram_user_id,
                        media_kind="narration_wav",
                    )
                    audio_path = Path(work.audio_path)
                    if audio_saved is not None and (
                        not audio_path.is_file() or sha256_file(audio_path) != audio_saved.checksum_sha256
                    ):
                        audio_root = Path(self.settings.story_audio_storage_dir).resolve()
                        audio_path = await media_store.download_file(
                            key=audio_saved.object_key,
                            destination=audio_root / f"{work.story_job_id.hex}.wav",
                            expected_checksum=audio_saved.checksum_sha256,
                            expected_size=audio_saved.file_size_bytes, storage_root=audio_root,
                        )
                        work = replace(work, audio_path=str(audio_path))
                    mp4_saved = await self.repository.get_story_media_object(
                        story_job_id=work.story_job_id, telegram_user_id=work.telegram_user_id,
                        media_kind="final_video_mp4",
                    )
                else:
                    mp4_saved = None

                recovered_plan = None
                final = None
                recovered_mp4 = False
                subtitle_mode = "disabled"
                if mp4_saved is not None and isinstance(mp4_saved.metadata_json, dict):
                    raw_plan = mp4_saved.metadata_json.get("scene_plan")
                    if isinstance(raw_plan, dict):
                        try:
                            candidate_plan = validate_scene_plan(
                                StoryScenePlan.model_validate(raw_plan), work.story_text
                            )
                            destination = Path(self.settings.story_video_storage_dir).resolve() / "jobs" / str(work.video_id) / "final_video.mp4"
                            await media_store.download_file(
                                key=mp4_saved.object_key, destination=destination,
                                expected_checksum=mp4_saved.checksum_sha256,
                                expected_size=mp4_saved.file_size_bytes,
                                storage_root=Path(self.settings.story_video_storage_dir),
                            )
                            await validate_final_video_artifact(
                                self.settings, destination,
                                expected_duration=mp4_saved.duration_seconds,
                            )
                            final = destination
                            recovered_mp4 = True
                            recovered_plan = candidate_plan.model_dump(mode="json")
                            subtitle_mode = str(mp4_saved.metadata_json.get("subtitle_mode", "disabled"))
                            logger.info("Recovered validated final MP4 from durable media storage", extra=log_context(
                                story_job_id=str(work.story_job_id), video_job_id=str(work.video_id),
                                media_kind="final_video_mp4", media_recovery="r2_checksum_and_decode_verified",
                            ))
                        except Exception as exc:
                            logger.warning("Stored final MP4 could not be reused; render recovery will continue",
                                           extra=log_context(video_job_id=str(work.video_id),
                                                             exception_class=type(exc).__name__,
                                                             error_code=getattr(exc, "code", "video_recovery_failed")))
                            recovered_mp4 = False
                if final is None:
                    final, plan, subtitle_mode = await self.pipeline.render(
                        work, progress_callback=progress_callback
                    )
                    recovered_plan = plan
                if (getattr(self.settings, "r2_enabled", False) and final is not None
                        and recovered_mp4 and mp4_saved.status == "pending"):
                    if not await self.repository.complete_story_media_upload(
                        story_job_id=work.story_job_id, telegram_user_id=work.telegram_user_id,
                        media_kind="final_video_mp4", object_key=mp4_saved.object_key,
                        checksum_sha256=mp4_saved.checksum_sha256,
                    ):
                        raise StoryVideoError("r2_media_completion_not_persisted")
                elif getattr(self.settings, "r2_enabled", False) and final is not None and not recovered_mp4:
                    key = object_key(work.telegram_user_id, work.story_job_id, "final_video_mp4")
                    digest = await asyncio.to_thread(sha256_file, final)
                    info = await asyncio.to_thread(final.stat)
                    from telegram_ai_agent.stories.video import probe_media_async
                    media_info = await probe_media_async(self.settings.story_video_ffprobe, final)
                    prepared = await self.repository.begin_story_media_upload(
                        story_job_id=work.story_job_id, telegram_user_id=work.telegram_user_id,
                        media_kind="final_video_mp4", object_key=key, checksum_sha256=digest,
                        file_size_bytes=info.st_size, duration_seconds=media_info["duration"],
                        retention_days=self.settings.media_retention_days,
                        metadata_json={"scene_plan": recovered_plan, "subtitle_mode": subtitle_mode},
                    )
                    if not prepared:
                        raise StoryVideoError("r2_media_record_conflict")
                    await media_store.upload_file(final, key=key, checksum_sha256=digest,
                                                  content_type="video/mp4")
                    if not await self.repository.complete_story_media_upload(
                        story_job_id=work.story_job_id, telegram_user_id=work.telegram_user_id,
                        media_kind="final_video_mp4", object_key=key, checksum_sha256=digest,
                    ):
                        raise StoryVideoError("r2_media_completion_not_persisted")
                stage["name"] = "final_validation"
                saved = await self.repository.complete_story_video_generation(
                    work.video_id, work.claim_token, output_path=str(final), scene_plan=recovered_plan,
                    subtitle_mode=subtitle_mode,
                )
                logger.info("Story video render completed", extra=log_context(
                    video_job_id=str(work.video_id), scene_count=7, subtitle_mode=subtitle_mode,
                    output_file_size_bytes=final.stat().st_size if final.is_file() else 0,
                ))
                if not saved:
                    logger.warning("Story video render claim was lost", extra={"video_job_id": str(work.video_id)})
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                error_code = exc.code if isinstance(exc, StoryVideoError) else "story_video_render_failed"
                attempt_limit = self.settings.story_video_max_attempts
                if (isinstance(exc, StoryVideoError) and exc.status_code is not None
                        and exc.status_code < 500 and exc.status_code != 429):
                    # Authentication and other permanent client errors are not retried.
                    attempt_limit = work.attempt_count
                retry_after = getattr(exc, "retry_after_seconds", None)
                retry_delay = max(self._retry_delay(work.attempt_count), retry_after or 0)
                try:
                    status = await self.repository.fail_story_video_generation(
                        work.video_id, work.claim_token, max_attempts=attempt_limit,
                        retry_delay_seconds=retry_delay, error_code=error_code,
                    )
                except Exception as persistence_error:
                    status = "failure_state_persistence_failed"
                    logger.error("Story video failure state could not be persisted", extra=log_context(
                        story_job_id=str(work.story_job_id), video_job_id=str(work.video_id),
                        processing_stage=stage["name"], error_code=error_code,
                        **safe_database_error_fields(persistence_error),
                    ))
                diagnostics = self._safe_render_error_fields(exc, work)
                logger.error("Story video render failed", extra=log_context(
                    correlation_id=str(work.video_id),
                    story_job_id=str(work.story_job_id), video_job_id=str(work.video_id),
                    audio_asset_id=str(work.audio_asset_id), processing_stage=stage["name"],
                    attempt_number=work.attempt_count, exception_class=type(exc).__name__,
                    error_code=error_code, final_status=status,
                    http_status=getattr(exc, "status_code", None),
                    **diagnostics,
                ))
                if status == "failed":
                    await self._notify_terminal_generation_failure(work, exc, stage["name"])
            finally:
                heartbeat.cancel()
                await asyncio.gather(heartbeat, return_exceptions=True)

    async def _deliver(self, work):
        async with self._semaphore:
            owner = asyncio.current_task()
            heartbeat = asyncio.create_task(self._maintain_lease(work, delivery=True, owner=owner))
            try:
                if work.telegram_file_id:
                    result = await self.application.bot.send_video(
                        chat_id=work.chat_id, video=work.telegram_file_id,
                    )
                else:
                    path = Path(work.output_path or "")
                    output_root = Path(self.settings.story_video_storage_dir).resolve()
                    path = path.resolve()
                    if not path.is_relative_to(output_root) or not path.is_file():
                        media_store = self.application.bot_data.get("media_store")
                        saved = await self.repository.get_story_media_object(
                            story_job_id=work.story_job_id, telegram_user_id=work.telegram_user_id,
                            media_kind="final_video_mp4",
                        )
                        if not getattr(self.settings, "r2_enabled", False) or media_store is None or saved is None:
                            raise StoryVideoError("saved_video_artifact_unavailable")
                        path = output_root / "jobs" / str(work.video_id) / "final_video.mp4"
                        await media_store.download_file(
                            key=saved.object_key, destination=path,
                            expected_checksum=saved.checksum_sha256,
                            expected_size=saved.file_size_bytes, storage_root=output_root,
                        )
                        await validate_final_video_artifact(
                            self.settings, path, expected_duration=saved.duration_seconds,
                        )
                    with path.open("rb") as handle:
                        result = await self.application.bot.send_video(
                            chat_id=work.chat_id,
                            video=InputFile(handle, filename=f"story_{work.story_job_id.hex}.mp4", read_file_handle=False),
                            supports_streaming=True,
                        )
                video = getattr(result, "video", None)
                file_id = getattr(video, "file_id", None)
                delivered = await self.repository.complete_story_video_delivery(
                    work.video_id, work.claim_token, telegram_file_id=file_id,
                    youtube_enqueue_after=(self.settings.youtube_upload_enqueue_after
                                           if self.application.bot_data.get("youtube_runtime_enabled", False)
                                           else None),
                )
                if not delivered:
                    logger.warning("Story video delivery claim was lost", extra={"video_job_id": str(work.video_id)})
                else:
                    await self._delete_progress(work)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                retry_after = getattr(exc, "retry_after", None)
                if hasattr(retry_after, "total_seconds"):
                    retry_after = retry_after.total_seconds()
                delay = max(1, math.ceil(retry_after)) if isinstance(exc, RetryAfter) and isinstance(retry_after, (int, float)) else self._retry_delay(work.delivery_attempt_count)
                code = "telegram_retry_after" if isinstance(exc, RetryAfter) else "telegram_video_delivery_failed"
                try:
                    status = await self.repository.fail_story_video_delivery(
                        work.video_id, work.claim_token, max_attempts=self.settings.story_video_max_attempts,
                        retry_delay_seconds=delay, error_code=code,
                    )
                except Exception as persistence_error:
                    status = "failure_state_persistence_failed"
                    logger.error("Story video delivery failure state could not be persisted", extra=log_context(
                        video_job_id=str(work.video_id), error_code=code,
                        **safe_database_error_fields(persistence_error),
                    ))
                logger.error("Story video delivery failed; completed MP4 remains available for retry",
                             extra=log_context(correlation_id=str(work.video_id), video_job_id=str(work.video_id),
                                               exception_class=type(exc).__name__,
                                               error_code=code, final_status=status, retry_delay_seconds=delay))
            finally:
                heartbeat.cancel()
                await asyncio.gather(heartbeat, return_exceptions=True)

    async def _update_progress(self, work, stage: str) -> None:
        text = VIDEO_PROGRESS_TEXT.get(stage)
        if text is None:
            return
        marker = None
        sent_stages = self._progress_stages.setdefault(work.video_id, set())
        try:
            marker = self._progress_marker_path(work.video_id)
            sent_stages = await asyncio.to_thread(self._read_progress_stages, marker)
            self._progress_stages[work.video_id].update(sent_stages)
            sent_stages = self._progress_stages[work.video_id]
        except Exception as exc:
            logger.warning("Story video progress state could not be read",
                           extra=log_context(video_job_id=str(work.video_id),
                                             exception_class=type(exc).__name__))
        if stage in sent_stages:
            return
        message_id = self._progress_message_ids.get(work.video_id, work.status_message_id)
        try:
            if message_id is not None:
                try:
                    await self.application.bot.edit_message_text(
                        chat_id=work.chat_id, message_id=message_id, text=text
                    )
                except Exception:
                    message = await self.application.bot.send_message(chat_id=work.chat_id, text=text)
                    message_id = getattr(message, "message_id", None)
                    if message_id is None:
                        return
                    try:
                        await self.repository.set_story_audio_status_message(work.audio_asset_id, message_id)
                    except Exception as exc:
                        logger.warning("Story video progress message id persistence failed",
                                       extra=log_context(video_job_id=str(work.video_id),
                                                         exception_class=type(exc).__name__))
            else:
                message = await self.application.bot.send_message(chat_id=work.chat_id, text=text)
                message_id = getattr(message, "message_id", None)
                if message_id is None:
                    return
                self._progress_message_ids[work.video_id] = message_id
                try:
                    await self.repository.set_story_audio_status_message(work.audio_asset_id, message_id)
                except Exception as exc:
                    logger.warning("Story video progress message id persistence failed",
                                   extra=log_context(video_job_id=str(work.video_id),
                                                     exception_class=type(exc).__name__))
            self._progress_message_ids[work.video_id] = message_id
            sent_stages.add(stage)
            if marker is not None:
                try:
                    await asyncio.to_thread(self._write_progress_stages, marker, sent_stages)
                except Exception as exc:
                    logger.warning("Story video progress state could not be saved",
                                   extra=log_context(video_job_id=str(work.video_id),
                                                     exception_class=type(exc).__name__))
        except Exception as exc:
            logger.warning("Story video progress update failed; processing continues", extra=log_context(
                story_job_id=str(work.story_job_id), video_job_id=str(work.video_id),
                processing_stage=stage, exception_class=type(exc).__name__,
            ))

    def _progress_marker_path(self, video_id) -> Path:
        root = Path(self.settings.story_video_storage_dir).resolve()
        marker = (root / "jobs" / str(video_id) / "progress_stages.json").resolve()
        if root not in marker.parents:
            raise StoryVideoError("unsafe_video_progress_path")
        return marker

    @staticmethod
    def _read_progress_stages(marker: Path) -> set[str]:
        try:
            value = json.loads(marker.read_text(encoding="utf-8"))
            stages = value.get("stages", []) if isinstance(value, dict) else []
            return {stage for stage in stages if isinstance(stage, str) and stage in VIDEO_PROGRESS_TEXT}
        except FileNotFoundError:
            return set()

    @staticmethod
    def _write_progress_stages(marker: Path, stages: set[str]) -> None:
        marker.parent.mkdir(parents=True, exist_ok=True)
        temporary = marker.with_name(marker.name + ".tmp")
        temporary.write_text(json.dumps({"stages": sorted(stages)}), encoding="utf-8")
        temporary.replace(marker)

    async def _delete_progress(self, work) -> None:
        message_id = self._progress_message_ids.pop(work.video_id, work.status_message_id)
        if message_id is None:
            return
        try:
            await self.application.bot.delete_message(chat_id=work.chat_id, message_id=message_id)
        except Exception as exc:
            logger.info("Story video progress message cleanup failed after successful upload",
                        extra=log_context(video_job_id=str(work.video_id), exception_class=type(exc).__name__))

    def _safe_render_error_fields(self, exc, work) -> dict[str, object]:
        secrets = []
        for name in ("telegram_bot_token", "groq_api_key", "tavily_api_key", "database_url",
                     "cloudflare_api_token", "gemini_api_key"):
            secret = getattr(self.settings, name, None)
            if secret is not None:
                secrets.append(secret.get_secret_value() if hasattr(secret, "get_secret_value") else str(secret))
        sensitive = tuple(value for value in (work.story_text, work.audio_path) if value)
        cause = exc.__cause__ or exc.__context__
        if isinstance(exc, StoryVideoError):
            message = exc.detail or exc.code
        elif hasattr(exc, "errors"):
            try:
                issues = exc.errors(include_input=False, include_context=False, include_url=False)
                message = str(issues[:12])
            except Exception:
                message = type(exc).__name__
        else:
            message = str(exc)
        frames = []
        current = exc
        seen = set()
        while current is not None and id(current) not in seen:
            seen.add(id(current))
            for frame in traceback.extract_tb(current.__traceback__):
                frames.append(f"{Path(frame.filename).name}:{frame.lineno}:{frame.name}")
            current = current.__cause__ or current.__context__
        fields = {
            "root_cause_exception_class": type(cause).__name__ if cause is not None else type(exc).__name__,
            "exception_message": sanitize_log_text(message, secrets=tuple(secrets), sensitive_texts=sensitive),
            "traceback": " <- ".join(frames[-16:]),
        }
        for name in ("provider_error_code", "provider_response_state", "response_content_type",
                     "cf_ray_id", "model_id", "scene_number"):
            value = getattr(exc, name, None)
            if value is not None:
                fields[name] = value
        provider_stage = getattr(exc, "processing_stage", None)
        if provider_stage is not None:
            fields["provider_processing_stage"] = provider_stage
        provider_message = getattr(exc, "provider_error_message", None)
        if isinstance(provider_message, str) and provider_message:
            fields["provider_error_message"] = sanitize_log_text(
                provider_message, secrets=tuple(secrets), sensitive_texts=sensitive,
            )
        return fields

    async def _notify_terminal_generation_failure(self, work, error: BaseException, stage: str) -> None:
        """Notify once after the terminal DB transition; send errors never change job state."""
        try:
            await self.application.bot.send_message(
                chat_id=work.chat_id,
                text=story_video_failure_message(error, stage),
            )
        except Exception as exc:
            logger.error("Terminal Story video failure notice could not be delivered", extra=log_context(
                video_job_id=str(work.video_id), story_job_id=str(work.story_job_id),
                exception_class=type(exc).__name__,
            ))
            return
        logger.info("Terminal Story video failure notice delivered", extra=log_context(
            video_job_id=str(work.video_id), story_job_id=str(work.story_job_id),
        ))

    async def _maintain_lease(self, work, *, delivery: bool, owner):
        interval = max(1, min(30, self.settings.story_video_lease_seconds / 3))
        renew = (self.repository.renew_story_video_delivery_lease if delivery
                 else self.repository.renew_story_video_generation_lease)
        while True:
            await asyncio.sleep(interval)
            try:
                valid = await renew(work.video_id, work.claim_token, self.settings.story_video_lease_seconds)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.error("Story video lease heartbeat failed; cancelling work to avoid duplicate claims", extra={
                    "video_job_id": str(work.video_id), "exception_class": type(exc).__name__,
                    "lease_kind": "delivery" if delivery else "generation",
                })
                if owner is not None:
                    owner.cancel()
                return
            if not valid:
                logger.error("Story video lease ownership was lost; cancelling job work", extra={
                    "video_job_id": str(work.video_id), "lease_kind": "delivery" if delivery else "generation",
                })
                if owner is not None:
                    owner.cancel()
                return

    @staticmethod
    def _retry_delay(attempt):
        return min(3600, 5 * (2 ** max(0, attempt - 1)))

    def _track(self, task):
        self._tasks.add(task)
        task.add_done_callback(self._task_finished)

    def _task_finished(self, task):
        self._tasks.discard(task)
        if task.cancelled():
            return
        try:
            error = task.exception()
        except asyncio.CancelledError:
            return
        if error is not None:
            logger.error("Story video child task ended unexpectedly", extra={
                "exception_class": type(error).__name__,
            })

    async def _drain(self):
        tasks = {task for task in self._tasks if not task.done()}
        if not tasks:
            return True
        _, pending = await asyncio.wait(tasks, timeout=VIDEO_DRAIN_TIMEOUT)
        if pending:
            for task in pending:
                task.cancel()
            _, pending = await asyncio.wait(pending, timeout=10)
        if pending:
            logger.critical("Story video child tasks remain active; resources remain open",
                            extra={"child_task_count": len(pending)})
            return False
        await asyncio.gather(*tasks, return_exceptions=True)
        return True
