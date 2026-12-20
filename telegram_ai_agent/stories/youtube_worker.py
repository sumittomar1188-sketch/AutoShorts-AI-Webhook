"""Durable YouTube consent prompts and upload worker; independent of Story/Talk queues."""

import asyncio
from dataclasses import replace
import logging
import math
from pathlib import Path
from uuid import uuid4

from telegram import InlineKeyboardButton, InlineKeyboardMarkup

from telegram_ai_agent.agents.groq_cooldown import GroqCooldownActive, get_shared_groq_cooldown
from telegram_ai_agent.database.repository import Repository, YOUTUBE_PUBLICATION_MAX_RECOVERY_ATTEMPTS
from telegram_ai_agent.observability import log_context, provider_safe_fields
from telegram_ai_agent.stories.youtube import YouTubeFlowError, YouTubeService
from telegram_ai_agent.stories.video import StoryVideoError, StoryVideoPipeline, validate_final_video_artifact
from telegram_ai_agent.stories.media_storage import sha256_file
from telegram_ai_agent.stories.youtube_metadata import generate_youtube_metadata, validate_youtube_metadata

logger = logging.getLogger(__name__)
YOUTUBE_LEASE_SECONDS = 300
YOUTUBE_CONSENT_PROMPT_MAX_ATTEMPTS = 1
YOUTUBE_PROMPT = (
    "🎬 Your story video is ready!\n\n"
    "Kya aap is video ko apne YouTube channel par upload karna chahte hain?"
)


class YouTubeUploadWorker:
    def __init__(self, application, settings):
        self.application = application
        self.settings = settings
        self.repository = Repository(application.bot_data["session_factory"])
        self.service = YouTubeService(settings, self.repository)
        self.video_pipeline = StoryVideoPipeline(settings)
        self._groq_cooldown = get_shared_groq_cooldown(settings.groq_model)
        self.worker_id = uuid4().hex
        self._stopping = asyncio.Event()
        self._tasks: set[asyncio.Task] = set()
        self._semaphore = asyncio.Semaphore(1)
        self._started = False
        self._shutdown_complete = asyncio.Event()

    async def start(self):
        self._started = True
        self._stopping.clear()
        cutoff = self.settings.youtube_upload_enqueue_after
        try:
            while not self._stopping.is_set():
                did_work = False
                try:
                    await self.repository.reconcile_missing_youtube_approvals(created_after=cutoff)
                    prompt = await self.repository.claim_next_youtube_consent(
                        YOUTUBE_LEASE_SECONDS, YOUTUBE_CONSENT_PROMPT_MAX_ATTEMPTS
                    )
                    if prompt is not None:
                        await self._send_consent_prompt(prompt)
                        did_work = True
                    publication = (await self.repository.claim_next_youtube_publication(YOUTUBE_LEASE_SECONDS)
                                   if not self._tasks else None)
                    if publication is not None:
                        task = asyncio.create_task(self._prepare_publication(publication),
                                                   name=f"youtube-publication-{publication.video_job_id}")
                        self._tasks.add(task)
                        task.add_done_callback(self._publication_task_done)
                        did_work = True
                    audience = await self.repository.claim_next_youtube_audience_prompt()
                    if audience is not None:
                        await self._send_audience_prompt(audience)
                        did_work = True
                    if not self._stopping.is_set() and not self._tasks:
                        work = await self.repository.claim_next_youtube_upload(
                            YOUTUBE_LEASE_SECONDS, self.settings.youtube_max_upload_attempts
                        )
                        if work is not None:
                            task = asyncio.create_task(self._upload(work), name=f"youtube-upload-{work.video_job_id}")
                            self._tasks.add(task)
                            task.add_done_callback(self._tasks.discard)
                            did_work = True
                    if not did_work:
                        await asyncio.sleep(self.settings.story_video_poll_seconds)
                except asyncio.CancelledError:
                    break
                except Exception as exc:
                    logger.error("YouTube worker poll failed", extra=log_context(
                        exception_class=type(exc).__name__
                    ))
                    await asyncio.sleep(self.settings.story_video_poll_seconds)
        finally:
            pending = {task for task in self._tasks if not task.done()}
            if pending:
                _, pending = await asyncio.wait(pending, timeout=30)
            if pending:
                for task in pending:
                    task.cancel()
                _, pending = await asyncio.wait(pending, timeout=10)
            if pending:
                logger.critical("YouTube upload tasks remain active; client resources remain open",
                                extra={"child_task_count": len(pending)})
                return
            await asyncio.gather(*self._tasks, return_exceptions=True)
            await self.service.close()
            await self.video_pipeline.close()
            self._started = False
            self._shutdown_complete.set()

    async def stop(self):
        self._stopping.set()
        if not self._started and not self._shutdown_complete.is_set():
            await self.service.close()
            await self.video_pipeline.close()
            self._shutdown_complete.set()

    async def _send_consent_prompt(self, work):
        keyboard = InlineKeyboardMarkup([[
            InlineKeyboardButton("YES", callback_data=f"youtube:yes:{work.video_job_id}"),
            InlineKeyboardButton("NO", callback_data=f"youtube:no:{work.video_job_id}"),
        ]])
        try:
            message = await self.application.bot.send_message(
                chat_id=work.chat_id, text=YOUTUBE_PROMPT, reply_markup=keyboard
            )
            saved = await self.repository.complete_youtube_consent_prompt(
                work.approval_id, work.prompt_claim_token, message.message_id
            )
            if not saved:
                logger.warning("YouTube consent prompt claim was lost", extra=log_context(
                    video_job_id=str(work.video_job_id),
                ))
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            status = await self.repository.fail_youtube_consent_prompt(
                work.approval_id, work.prompt_claim_token,
                max_attempts=YOUTUBE_CONSENT_PROMPT_MAX_ATTEMPTS,
                retry_delay_seconds=self._retry_delay(work.prompt_attempt_count),
            )
            logger.error("YouTube consent prompt delivery failed", extra=log_context(
                video_job_id=str(work.video_job_id), exception_class=type(exc).__name__,
                final_status=status, prompt_attempt=work.prompt_attempt_count,
                manual_recovery_required=status == "unavailable",
            ))

    async def _prepare_publication(self, work):
        owner = asyncio.current_task()
        heartbeat = asyncio.create_task(self._maintain_publication_lease(work, owner))
        stage = "render"
        try:
            if getattr(self.settings, "r2_enabled", False):
                store = self.application.bot_data.get("media_store")
                saved_audio = await self.repository.get_story_media_object_for_video(
                    video_job_id=work.video_job_id, telegram_user_id=work.telegram_user_id,
                    media_kind="narration_wav",
                )
                if store is None:
                    raise StoryVideoError("r2_media_store_unavailable")
                audio_path = Path(work.audio_path)
                if saved_audio is not None and (
                    not audio_path.is_file() or sha256_file(audio_path) != saved_audio.checksum_sha256
                ):
                    audio_root = Path(self.settings.story_audio_storage_dir).resolve()
                    restored = await store.download_file(
                        key=saved_audio.object_key,
                        destination=audio_root / f"{saved_audio.story_job_id.hex}.wav",
                        expected_checksum=saved_audio.checksum_sha256,
                        expected_size=saved_audio.file_size_bytes,
                        storage_root=audio_root,
                    )
                    work = replace(work, audio_path=str(restored),
                                   audio_duration_seconds=saved_audio.duration_seconds)
            if not 1 <= work.audio_duration_seconds <= 150:
                raise ValueError("story_video_duration_out_of_supported_range")
            rendered = await self.video_pipeline.render_publication(work)
            if not await self.repository.persist_rendered_youtube_publication(
                    work.publication_id, work.claim_token, output_path=str(rendered)):
                raise RuntimeError("youtube_render_checkpoint_claim_lost")
            stage = "metadata"
            metadata = None
            if work.metadata_json:
                try:
                    metadata = validate_youtube_metadata(
                        work.metadata_json, expected_language=work.language,
                    ).model_dump()
                except Exception as exc:
                    logger.warning("Persisted YouTube metadata failed validation; regenerating bounded metadata",
                                   extra=log_context(video_job_id=str(work.video_job_id),
                                                     exception_class=type(exc).__name__))
            if metadata is None:
                generated = await generate_youtube_metadata(
                    self.settings, story=work.story_text, topic=work.topic,
                    genre=work.genre, language=work.language,
                )
                metadata = validate_youtube_metadata(
                    generated, expected_language=work.language,
                ).model_dump()
            audience_required = metadata.get("audience_classification") != "general"
            saved = await self.repository.complete_youtube_publication(
                work.publication_id, work.claim_token, output_path=str(rendered),
                metadata_json=metadata, audience_required=audience_required,
            )
            if not saved:
                logger.error("YouTube publication persistence transition was rejected", extra=log_context(
                    video_job_id=str(work.video_job_id)))
            else:
                logger.info("YouTube publication metadata persisted", extra=log_context(
                    video_job_id=str(work.video_job_id), next_stage=("audience" if audience_required else "upload_ready"),
                ))
                if not audience_required:
                    try:
                        await self._offer_oauth_if_unconnected(work)
                    except asyncio.CancelledError:
                        raise
                    except Exception as exc:
                        # OAuth notification is downstream of the persisted publication. A
                        # Telegram/OAuth prompt failure must not undo or fail video preparation.
                        logger.error("YouTube connect prompt could not be prepared safely", extra=log_context(
                            video_job_id=str(work.video_job_id),
                            exception_class=type(exc).__name__,
                        ))
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            if isinstance(exc, GroqCooldownActive):
                # Stop the lease heartbeat before persisting the longer provider deadline.
                heartbeat.cancel()
                await asyncio.gather(heartbeat, return_exceptions=True)
                cooldown = getattr(self, "_groq_cooldown", None)
                if cooldown is None:
                    cooldown = get_shared_groq_cooldown(self.settings.groq_model)
                # Use remaining time, not the original header duration, so work
                # resumes at the shared deadline without either early retries or
                # adding a second full Retry-After delay.
                remaining = cooldown.remaining_seconds()
                delay = max(1, math.ceil(remaining or 0))
                try:
                    status = await self.repository.defer_youtube_publication_for_cooldown(
                        work.publication_id, work.claim_token, retry_after_seconds=delay,
                    )
                except Exception as persist_exc:
                    status = "cooldown_deferral_failed"
                    logger.error("YouTube publication cooldown deferral failed", extra=log_context(
                        video_job_id=str(work.video_job_id), exception_class=type(persist_exc).__name__,
                    ))
                logger.warning("YouTube publication deferred for shared Groq cooldown", extra=log_context(
                    video_job_id=str(work.video_job_id), cooldown_remaining_seconds=delay,
                    retry_after_seconds=exc.retry_after_seconds, rate_limit_type=exc.limit_type or "unknown",
                    final_status=status,
                ))
                return
            safe_error = provider_safe_fields(exc, include_message=False)
            status_code = safe_error.get("http_status")
            if isinstance(exc, StoryVideoError):
                error_code = exc.code
            elif type(exc).__name__ == "APIConnectionError":
                error_code = "groq_connection_failed"
            elif status_code == 429:
                error_code = "groq_rate_limited"
            elif isinstance(status_code, int):
                error_code = f"provider_http_{status_code}"
            elif stage == "metadata" and isinstance(exc, ValueError):
                error_code = "youtube_metadata_validation_failed"
            else:
                error_code = "youtube_publication_prepare_failed"
            try:
                status = await self.repository.fail_youtube_publication(
                    work.publication_id, work.claim_token,
                    error_code=error_code, max_attempts=YOUTUBE_PUBLICATION_MAX_RECOVERY_ATTEMPTS,
                    failure_stage=stage,
                )
            except Exception as persist_exc:
                status = "failure_transition_failed"
                logger.error("YouTube publication failure state could not be persisted", extra=log_context(
                    video_job_id=str(work.video_job_id), stage=stage,
                    exception_class=type(persist_exc).__name__,
                ))
            logger.error("YouTube format render or metadata preparation failed safely", extra=log_context(
                video_job_id=str(work.video_job_id),
                error_code=error_code, stage=stage,
                **safe_error,
                final_status=status))
        finally:
            heartbeat.cancel()
            await asyncio.gather(heartbeat, return_exceptions=True)

    async def _offer_oauth_if_unconnected(self, work) -> None:
        account = await self.repository.get_youtube_account(work.telegram_user_id)
        if account is not None:
            return
        link = await self.service.begin_oauth(
            work.video_job_id, work.telegram_user_id
        )
        if link is None:
            logger.info("YouTube OAuth link was not issued for the current publication state",
                        extra=log_context(video_job_id=str(work.video_job_id)))
            return
        keyboard = InlineKeyboardMarkup([[InlineKeyboardButton("Connect YouTube", url=link)]])
        try:
            await self.application.bot.send_message(
                chat_id=work.chat_id,
                text="Your video is ready. Connect your YouTube channel to publish it.",
                reply_markup=keyboard,
            )
        except asyncio.CancelledError:
            # Delivery may have reached Telegram before cancellation. Keep the
            # one-use state valid; it expires and the existing consent callback
            # can issue a fresh link after expiry if needed.
            raise
        except Exception as exc:
            # Telegram send failures can be ambiguous. Keep the state in case
            # the message arrived; it expires after ten minutes for safe retry.
            logger.error("YouTube connect prompt delivery failed safely", extra=log_context(
                video_job_id=str(work.video_job_id),
                exception_class=type(exc).__name__,
            ))
            return
        logger.info("YouTube connect prompt delivered", extra=log_context(
            video_job_id=str(work.video_job_id),
        ))

    def _publication_task_done(self, task):
        self._tasks.discard(task)
        if task.cancelled():
            return
        try:
            exc = task.exception()
        except asyncio.CancelledError:
            return
        if exc is not None:
            logger.error("YouTube publication child task exited unexpectedly", extra=log_context(
                exception_class=type(exc).__name__,
            ))

    async def _maintain_publication_lease(self, work, owner):
        while True:
            await asyncio.sleep(30)
            try:
                valid = await self.repository.renew_youtube_publication_lease(
                    work.publication_id, work.claim_token, YOUTUBE_LEASE_SECONDS)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.error("YouTube publication lease heartbeat failed", extra=log_context(
                    video_job_id=str(work.video_job_id), exception_class=type(exc).__name__))
                owner.cancel()
                return
            if not valid:
                logger.error("YouTube publication claim was lost", extra=log_context(
                    video_job_id=str(work.video_job_id)))
                owner.cancel()
                return

    async def _send_audience_prompt(self, claim):
        video_id, user_id, chat_id, token = claim
        keyboard = InlineKeyboardMarkup([[
            InlineKeyboardButton("Yes, made for kids", callback_data=f"youtube:kidsyes:{video_id}"),
            InlineKeyboardButton("No, not made for kids", callback_data=f"youtube:kidsno:{video_id}"),
        ]])
        try:
            await self.application.bot.send_message(
                chat_id=chat_id,
                text="Is this story video made for kids? Please choose accurately for this video.",
                reply_markup=keyboard,
            )
            await self.repository.finish_youtube_audience_prompt(video_id, token, sent=True)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            # A send timeout can be ambiguous. Keep the durable claim to avoid duplicate prompts.
            logger.error("YouTube audience prompt delivery failed safely", extra=log_context(
                video_job_id=str(video_id), exception_class=type(exc).__name__))

    async def _upload(self, work):
        async with self._semaphore:
            owner = asyncio.current_task()
            heartbeat = asyncio.create_task(self._maintain_lease(work, owner))
            try:
                if getattr(self.settings, "r2_enabled", False):
                    store = self.application.bot_data.get("media_store")
                    saved_video = await self.repository.get_story_media_object_for_video(
                        video_job_id=work.video_job_id, telegram_user_id=work.telegram_user_id,
                        media_kind="final_video_mp4",
                    )
                    local_mp4 = Path(work.mp4_path)
                    if saved_video is not None and (
                        not local_mp4.is_file() or sha256_file(local_mp4) != saved_video.checksum_sha256
                    ):
                        if store is None:
                            raise YouTubeFlowError("r2_media_store_unavailable", retryable=True)
                        output_root = Path(self.settings.story_video_storage_dir).resolve()
                        recovered_path = output_root / "jobs" / str(work.video_job_id) / "final_video.mp4"
                        await store.download_file(
                            key=saved_video.object_key, destination=recovered_path,
                            expected_checksum=saved_video.checksum_sha256,
                            expected_size=saved_video.file_size_bytes, storage_root=output_root,
                        )
                        await validate_final_video_artifact(
                            self.settings, recovered_path,
                            expected_duration=saved_video.duration_seconds,
                        )
                        work = replace(work, mp4_path=str(recovered_path))
                    elif not local_mp4.is_file():
                        raise YouTubeFlowError("youtube_approved_mp4_unavailable", retryable=True)
                async def persist_session(encrypted_session: str) -> bool:
                    return await self.repository.set_youtube_resumable_session(
                        work.approval_id, work.upload_claim_token, encrypted_session
                    )

                video_id = await self.service.upload(work, persist_session)
                saved = await self.repository.complete_youtube_upload(
                    work.approval_id, work.upload_claim_token, youtube_video_id=video_id
                )
                if not saved:
                    logger.warning("YouTube upload claim was lost after provider success", extra=log_context(
                        video_job_id=str(work.video_job_id),
                    ))
                    return
                await self.application.bot.send_message(
                    chat_id=work.chat_id,
                    text=f"YouTube upload completed: https://www.youtube.com/watch?v={video_id}",
                )
                logger.info("YouTube upload completed", extra=log_context(
                    video_job_id=str(work.video_job_id), youtube_video_id=video_id,
                ))
            except asyncio.CancelledError:
                raise
            except YouTubeFlowError as exc:
                status = await self.repository.fail_youtube_upload(
                    work.approval_id, work.upload_claim_token,
                    max_attempts=self.settings.youtube_max_upload_attempts,
                    retry_delay_seconds=self._retry_delay(work.upload_attempt_count),
                    error_code=exc.code, retryable=exc.retryable,
                )
                logger.error("YouTube upload failed; delivered Telegram MP4 remains available", extra=log_context(
                    video_job_id=str(work.video_job_id), approval_id=str(work.approval_id),
                    exception_class=type(exc).__name__, error_code=exc.code,
                    http_status=exc.http_status,
                    provider_error_code=exc.provider_error_code,
                    provider_error_message=exc.provider_error_message,
                    final_status=status, attempt_number=work.upload_attempt_count,
                ))
                if status == "failed":
                    keyboard = None
                    if exc.authorization_invalid:
                        keyboard = InlineKeyboardMarkup([[
                            InlineKeyboardButton("Reconnect YouTube", callback_data=f"youtube:reconnect:{work.video_job_id}")
                        ]])
                        text = "YouTube authorization needs to be renewed. Your Telegram video is still available."
                    elif exc.retryable:
                        keyboard = InlineKeyboardMarkup([[
                            InlineKeyboardButton("Retry Upload", callback_data=f"youtube:retry:{work.video_job_id}")
                        ]])
                        text = (
                            f"YouTube upload stopped after bounded retries ({self._user_failure_reason(exc.code)}). "
                            "Your Telegram video is still available. You can start one new bounded retry cycle below."
                        )
                    else:
                        text = (
                            f"YouTube could not upload this video ({self._user_failure_reason(exc.code)}). "
                            "Your Telegram video is still available."
                        )
                    try:
                        await self.application.bot.send_message(
                            chat_id=work.chat_id,
                            text=text,
                            reply_markup=keyboard,
                        )
                    except Exception as notify_exc:
                        logger.warning("YouTube failure notice could not be delivered", extra=log_context(
                            video_job_id=str(work.video_job_id), exception_class=type(notify_exc).__name__,
                        ))
            except Exception as exc:
                status = await self.repository.fail_youtube_upload(
                    work.approval_id, work.upload_claim_token,
                    max_attempts=self.settings.youtube_max_upload_attempts,
                    retry_delay_seconds=self._retry_delay(work.upload_attempt_count),
                    error_code="youtube_upload_internal_error", retryable=True,
                )
                logger.error("YouTube upload worker failed safely", extra=log_context(
                    video_job_id=str(work.video_job_id), exception_class=type(exc).__name__,
                    final_status=status, attempt_number=work.upload_attempt_count,
                ))
                if status == "failed":
                    try:
                        await self.application.bot.send_message(
                            chat_id=work.chat_id,
                            text=("YouTube upload stopped after an internal error. Your Telegram video remains available. "
                                  "You can start one new bounded retry cycle below."),
                            reply_markup=InlineKeyboardMarkup([[
                                InlineKeyboardButton("Retry Upload", callback_data=f"youtube:retry:{work.video_job_id}")
                            ]]),
                        )
                    except Exception as notify_exc:
                        logger.warning("YouTube failure notice could not be delivered", extra=log_context(
                            video_job_id=str(work.video_job_id), exception_class=type(notify_exc).__name__,
                        ))
            finally:
                heartbeat.cancel()
                await asyncio.gather(heartbeat, return_exceptions=True)

    async def _maintain_lease(self, work, owner):
        while True:
            await asyncio.sleep(30)
            try:
                valid = await self.repository.renew_youtube_upload_lease(
                    work.approval_id, work.upload_claim_token, YOUTUBE_LEASE_SECONDS
                )
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.error("YouTube upload lease heartbeat failed", extra=log_context(
                    video_job_id=str(work.video_job_id), exception_class=type(exc).__name__,
                ))
                owner.cancel()
                return
            if not valid:
                logger.error("YouTube upload lease was lost", extra=log_context(
                    video_job_id=str(work.video_job_id),
                ))
                owner.cancel()
                return

    @staticmethod
    def _retry_delay(attempt: int) -> int:
        return min(900, 5 * (2 ** max(0, attempt - 1)))

    @staticmethod
    def _user_failure_reason(error_code: str) -> str:
        if "timeout" in error_code or "connection_failed" in error_code:
            return "network or timeout problem"
        if "provider_unavailable" in error_code:
            return "YouTube service unavailable"
        if "rejected" in error_code:
            return "YouTube rejected the upload request"
        if "mp4_unavailable" in error_code:
            return "the approved MP4 is unavailable"
        return f"failure category {error_code[:96]}"
