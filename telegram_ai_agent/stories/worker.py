"""Durable background polling worker for Story Agent jobs."""

import asyncio
import logging
import re
import time
from uuid import uuid4

from telegram.constants import ParseMode

from telegram_ai_agent.bot.formatting import format_telegram_chunks
from telegram_ai_agent.bot.errors import classify_failure, telegram_error_message
from telegram_ai_agent.config import Settings
from telegram_ai_agent.agents.groq_cooldown import GroqCooldownActive, get_shared_groq_cooldown
from telegram_ai_agent.database.repository import Repository
from telegram_ai_agent.database.schema_diagnostics import safe_story_schema_diagnostic
from telegram_ai_agent.observability import (
    correlation_id_var,
    log_context,
    provider_safe_fields,
    safe_database_error_fields,
)
from telegram_ai_agent.stories.workflow import StoryWorkflowError, build_story_workflow

logger = logging.getLogger(__name__)

WORKER_DRAIN_GRACE_SECONDS = 10
WORKER_CHILD_CANCEL_TIMEOUT_SECONDS = 15
STORY_PROGRESS_UPDATE_SECONDS = 60


def story_failure_message(error: BaseException) -> str:
    """Map Story failures to concise, safe Telegram text."""
    if isinstance(error, StoryWorkflowError):
        if error.code.startswith("duration_validation_exhausted"):
            return "I couldn't create a complete story of your requested duration. Please try again."
        if error.code == "story_language_validation_exhausted":
            return "I couldn't complete the story in the requested language. Please try again."
        if error.code == "emotion_analysis_validation_exhausted":
            return "I couldn't complete the story analysis. Please try again."
        return "I couldn't complete your story because the AI service encountered a temporary problem. Please try again."
    category = classify_failure(error)
    if category == "rate_limit":
        return telegram_error_message(
            category,
            retry_after_seconds=getattr(error, "retry_after_seconds", None),
            limit_type=getattr(error, "limit_type", None),
            wait_known=getattr(error, "wait_known", True),
        )
    if category == "timeout":
        return "Story generation took too long. Please try again."
    if category == "connection" or category == "provider_unavailable":
        return "I couldn't generate your story because the AI service encountered a temporary problem. Please try again."
    if category == "invalid_response":
        return "The AI service returned a story I couldn't use. Please try again."
    return "I couldn't complete your story because the AI service encountered a temporary problem. Please try again."


def _telegram_bad_request_category(error: BaseException) -> str:
    """Map Telegram's error text to a fixed diagnostic label without logging it."""
    message = str(error).lower()
    patterns = (
        ("message is not modified", "message_not_modified"),
        ("message to edit not found", "message_to_edit_not_found"),
        ("message can't be edited", "message_cannot_be_edited"),
        ("message can\u2019t be edited", "message_cannot_be_edited"),
        ("message is too long", "message_too_long"),
        ("text is too long", "message_too_long"),
        ("can't parse entities", "invalid_message_entities"),
        ("can\u2019t parse entities", "invalid_message_entities"),
        ("text must be non-empty", "empty_message"),
    )
    return next((category for text, category in patterns if text in message), "other_bad_request")

class StoryCancelled(Exception):
    pass


class StoryOwnershipLost(Exception):
    pass


class StoryJobWorker:
    def __init__(self, application, settings: Settings):
        self.application = application
        self.settings = settings
        self.repository = Repository(application.bot_data["session_factory"])
        self.graph = build_story_workflow(settings, application.bot_data["checkpointer"])
        self.worker_id = uuid4().hex
        self._stopping = asyncio.Event()
        self._tasks: set[asyncio.Task] = set()
        self._progress_locks: dict[object, asyncio.Lock] = {}
        self._semaphore = asyncio.Semaphore(settings.story_max_concurrent_jobs)
        self._groq_cooldown = get_shared_groq_cooldown(settings.groq_model)
        self._claimed_any = False
        self._shutdown_complete = asyncio.Event()

    async def start(self) -> None:
        self._stopping.clear()
        try:
            while not self._stopping.is_set():
                try:
                    await self.repository.fail_expired_story_jobs_at_attempt_limit(
                        self.settings.story_max_job_attempts
                    )
                    await self.repository.recover_stale_story_deliveries()
                    await self._notify_delivery_failure()
                    claimed = False
                    while not self._stopping.is_set() and len(self._tasks) < self.settings.story_max_concurrent_jobs:
                        cooldown_remaining = self._groq_cooldown.remaining_seconds()
                        if cooldown_remaining > 0:
                            logger.info(
                                "Story jobs waiting for shared Groq cooldown",
                                extra={
                                    "cooldown_remaining_seconds": round(cooldown_remaining, 3),
                                    "rate_limit_type": self._groq_cooldown.limit_type or "unknown",
                                },
                            )
                            break
                        job = await self.repository.claim_story_job(
                            self.worker_id,
                            self.settings.story_job_lease_seconds,
                            self.settings.story_max_job_attempts,
                        )
                        if job is None:
                            break
                        self._claimed_any = True
                        claimed = True
                        task = asyncio.create_task(self._process(job))
                        self._track(task)
                    if len(self._tasks) < self.settings.story_max_concurrent_jobs:
                        completed = await self.repository.claim_next_story_delivery(
                            self.settings.story_job_lease_seconds
                        )
                        if completed is not None:
                            claimed = True
                            self._track(asyncio.create_task(self._deliver_claimed(completed)))
                    if not claimed:
                        await asyncio.sleep(self.settings.story_worker_poll_seconds)
                except asyncio.CancelledError:
                    break
                except Exception as exc:
                    details = safe_database_error_fields(exc)
                    schema_diagnostic = safe_story_schema_diagnostic(exc)
                    if schema_diagnostic is not None:
                        details.update(schema_diagnostic)
                        logger.error(
                            "Story worker cannot start: required Story database schema is missing; "
                            "apply migrations through 0004_story_delivery_leases",
                            extra=details,
                        )
                        return
                    logger.error("Story worker poll failed", extra=details)
                    await asyncio.sleep(self.settings.story_worker_poll_seconds)
        finally:
            drained = await self._drain_child_tasks()
            if drained:
                if self._claimed_any:
                    try:
                        await self.repository.release_story_claims(
                            self.worker_id, self.settings.story_max_job_attempts
                        )
                    except Exception as exc:
                        logger.error(
                            "Story worker could not release active claims",
                            extra={
                                **safe_database_error_fields(exc),
                            },
                        )
                        return
                self._shutdown_complete.set()

    async def _drain_child_tasks(self) -> bool:
        tasks = {task for task in self._tasks if not task.done()}
        if not tasks:
            return True
        done, pending = await asyncio.wait(tasks, timeout=WORKER_DRAIN_GRACE_SECONDS)
        if pending:
            logger.warning(
                "Story worker shutdown is cancelling unfinished child tasks",
                extra={"child_task_count": len(pending)},
            )
            for task in pending:
                task.cancel()
            done_after_cancel, pending = await asyncio.wait(
                pending, timeout=WORKER_CHILD_CANCEL_TIMEOUT_SECONDS
            )
            done |= done_after_cancel
        if pending:
            logger.error(
                "Story worker child tasks did not stop; claims remain protected by their leases",
                extra={"child_task_count": len(pending)},
            )
            return False
        await asyncio.gather(*done, return_exceptions=True)
        return True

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
            logger.error(
                "Story worker task failed",
                extra={"exception_class": type(error).__name__},
            )

    async def stop(self) -> None:
        self._stopping.set()

    async def _progress(self, job, text: str) -> None:
        if not hasattr(self, "_progress_locks"):
            self._progress_locks = {}
        lock = self._progress_locks.setdefault(job.id, asyncio.Lock())
        async with lock:
            if getattr(job, "_last_progress_text", None) == text:
                logger.info("Duplicate story progress edit skipped", extra={"category": "message_not_modified"})
                return
            try:
                if job.progress_message_id is None:
                    message = await self.application.bot.send_message(chat_id=job.chat_id, text=text)
                    await self.repository.save_story_progress_message(job.id, message.message_id)
                    job.progress_message_id = message.message_id
                else:
                    await self.application.bot.edit_message_text(
                        chat_id=job.chat_id,
                        message_id=job.progress_message_id,
                        text=text,
                    )
                job._last_progress_text = text
            except Exception as exc:
                category = _telegram_bad_request_category(exc) if type(exc).__name__ == "BadRequest" else "other"
                logger.warning(
                    "Story progress delivery failed; story execution will continue",
                    extra={"exception_class": type(exc).__name__, "category": category},
                )

    async def _run_graph(self, job, claim_token):
        initial_state = {
            "story_job_id": str(job.id),
            "correlation_id": correlation_id_var.get(),
            "request_text": job.original_request,
            "forced_genre": job.genre,
            "topic": job.topic,
            "genre": job.genre,
            "language": job.language,
            "tone": job.tone,
            "additional_instructions": job.additional_instructions,
        }
        result = {}
        async for node_update in self.graph.astream(
            initial_state,
            config={"configurable": {"thread_id": job.checkpoint_thread_id}},
            stream_mode="updates",
        ):
            state = await self.repository.story_job_claim_state(job.id, claim_token)
            if state == "cancelled":
                raise StoryCancelled()
            if state != "active":
                raise StoryOwnershipLost()
            for node_name, values in node_update.items():
                result.update(values)
                if node_name == "generate_story":
                    await self._progress(job, "The story draft is ready. Checking its narration length…")
                elif node_name == "validate_duration" and result.get("estimated_duration_seconds"):
                    await self._progress(job, "The story length is validated. Analyzing its emotional flow…")
        return result

    async def _process(self, job) -> None:
        async with self._semaphore:
            correlation_token = correlation_id_var.set(uuid4().hex)
            token = job.claim_token
            lost_ownership = asyncio.Event()
            heartbeat = asyncio.create_task(self._keep_lease(job, token, lost_ownership))
            graph_task = None
            try:
                state = await self.repository.story_job_claim_state(job.id, token)
                if state == "cancelled":
                    await self.repository.mark_story_job_cancelled(job.id, self.worker_id, token)
                    await self._progress(job, "Story creation was cancelled.")
                    return
                if state != "active":
                    return
                await self._progress(job, "Your story is being created…")
                graph_task = asyncio.create_task(self._run_graph(job, token))
                lost_wait = asyncio.create_task(lost_ownership.wait())
                done, _ = await asyncio.wait(
                    {graph_task, lost_wait}, return_when=asyncio.FIRST_COMPLETED
                )
                if lost_wait in done and lost_ownership.is_set() and not graph_task.done():
                    graph_task.cancel()
                    await asyncio.gather(graph_task, return_exceptions=True)
                    current = await self.repository.story_job_claim_state(job.id, token)
                    if current == "cancelled":
                        await self.repository.mark_story_job_cancelled(job.id, self.worker_id, token)
                        await self._progress(job, "Story creation was cancelled.")
                    else:
                        logger.warning("Story worker lost its lease; stale result discarded", extra={"job_id": str(job.id)})
                    return
                lost_wait.cancel()
                await asyncio.gather(lost_wait, return_exceptions=True)
                result = await graph_task
                emotion_analysis = result.get("emotion_analysis")
                if emotion_analysis is None:
                    logger.warning("Story completed without optional emotion analysis", extra=log_context(
                        story_job_id=str(job.id), story_stage="emotion_analysis",
                    ))
                saved = await self.repository.complete_story_job(
                    job.id,
                    self.worker_id,
                    token,
                    story=result["draft"],
                    duration_seconds=result["estimated_duration_seconds"],
                    emotion_analysis=emotion_analysis,
                )
                if saved:
                    await self._deliver(job.id)
                else:
                    current = await self.repository.story_job_claim_state(job.id, token)
                    if current == "cancelled":
                        await self.repository.mark_story_job_cancelled(job.id, self.worker_id, token)
                    elif current != "active":
                        logger.warning("Story completion rejected after claim loss", extra={"job_id": str(job.id)})
            except StoryCancelled:
                await self.repository.mark_story_job_cancelled(job.id, self.worker_id, token)
                await self._progress(job, "Story creation was cancelled.")
            except StoryOwnershipLost:
                logger.warning("Story worker lost its lease; stale result discarded", extra={"job_id": str(job.id)})
            except GroqCooldownActive as exc:
                limit_type = exc.limit_type if exc.limit_type in {"RPM", "TPM", "RPD", "TPD"} else "unknown"
                error_code = f"rate_limit_{limit_type.lower()}"
                try:
                    deferred = await self.repository.defer_story_job_for_rate_limit(
                        job.id, self.worker_id, token, error_code
                    )
                    logger.warning(
                        "Story job returned to durable queue during Groq cooldown",
                        extra=log_context(
                            story_job_id=str(job.id), exception_class=type(exc).__name__,
                            category="rate_limit", rate_limit_type=limit_type,
                            cooldown_remaining_seconds=exc.retry_after_seconds,
                            status="queued" if deferred else "claim_lost",
                        ),
                    )
                    if deferred:
                        if exc.wait_known and exc.retry_after_seconds > 0:
                            wait_seconds = int(exc.retry_after_seconds + 0.999)
                            wait_label = (
                                f"about {wait_seconds} seconds"
                                if wait_seconds < 60 else f"about {(wait_seconds + 59) // 60} minutes"
                            )
                            update_text = (
                                "The AI service is temporarily rate-limited. Your story is saved and queued to resume "
                                f"after about {wait_label}. This is an estimate."
                            )
                        else:
                            update_text = (
                                "The AI service is temporarily rate-limited. Your story is saved and queued to resume "
                                "when requests are available again; the wait time is unknown."
                            )
                        await self._progress(
                            job, update_text,
                        )
                except Exception as defer_exc:
                    logger.error(
                        "Story job cooldown deferral failed",
                        extra={"exception_class": type(defer_exc).__name__},
                    )
            except asyncio.CancelledError:
                try:
                    await asyncio.wait_for(
                        self._progress(
                            job,
                            "Story processing was interrupted during shutdown. The bot will retry it if possible; otherwise, please submit /story again.",
                        ),
                        timeout=2.0,
                    )
                except Exception as progress_exc:
                    logger.warning(
                        "Story interruption progress update failed",
                        extra=log_context(
                            story_job_id=str(job.id), exception_class=type(progress_exc).__name__,
                            category="progress_delivery",
                        ),
                    )
                raise
            except Exception as exc:
                workflow_code = None
                workflow_diagnostics = {}
                if isinstance(exc, StoryWorkflowError):
                    candidate = getattr(exc, "code", str(exc.args[0]) if exc.args else "unknown_workflow_error")
                    if re.fullmatch(r"[a-z0-9_]{1,100}", candidate):
                        workflow_code = candidate
                    workflow_diagnostics = getattr(exc, "diagnostics", {})
                try:
                    job_max_attempts = (
                        1 if isinstance(exc, StoryWorkflowError)
                        else self.settings.story_max_job_attempts
                    )
                    provider_diagnostics = provider_safe_fields(exc, include_message=False)
                    provider_diagnostics.pop("exception_class", None)
                    final = await self.repository.fail_or_retry_story_job(
                        job.id,
                        self.worker_id,
                        token,
                        job_max_attempts,
                        workflow_code or classify_failure(exc),
                    )
                    logger.error(
                        "Story job execution failed",
                        extra=log_context(
                            story_job_id=str(job.id), exception_class=type(exc).__name__,
                            status=final, workflow_error_code=workflow_code,
                            category=classify_failure(exc),
                            **provider_diagnostics,
                            **workflow_diagnostics,
                        ),
                    )
                    if final == "failed":
                        await self._progress(job, story_failure_message(exc))
                    elif final == "cancelled":
                        await self._progress(job, "Story creation was cancelled.")
                except Exception as status_exc:
                    logger.error("Story job status update failed", extra={"exception_class": type(status_exc).__name__})
            finally:
                if graph_task is not None and not graph_task.done():
                    graph_task.cancel()
                    await asyncio.gather(graph_task, return_exceptions=True)
                heartbeat.cancel()
                await asyncio.gather(heartbeat, return_exceptions=True)
                getattr(self, "_progress_locks", {}).pop(job.id, None)
                correlation_id_var.reset(correlation_token)

    async def _keep_lease(self, job, claim_token, ownership_lost: asyncio.Event) -> None:
        interval = max(5, self.settings.story_job_lease_seconds // 3)
        last_progress = time.monotonic()
        while True:
            await asyncio.sleep(interval)
            try:
                active = await self.repository.heartbeat_story_job(
                    job.id, self.worker_id, claim_token, self.settings.story_job_lease_seconds
                )
            except Exception as exc:
                logger.error("Story lease renewal failed", extra={"exception_class": type(exc).__name__})
                ownership_lost.set()
                return
            if not active:
                ownership_lost.set()
                return
            now = time.monotonic()
            if now - last_progress >= STORY_PROGRESS_UPDATE_SECONDS:
                await self._progress(job, "Your story is still being created. I’ll send it here when it’s ready.")
                last_progress = now

    async def _deliver(self, job_id) -> None:
        job = await self.repository.get_story_job_by_id(job_id)
        if job is None:
            return
        chunks = format_telegram_chunks(job_response_text(job), limit=3900)
        claimed = await self.repository.claim_story_delivery(
            job_id, self.settings.story_job_lease_seconds, len(chunks)
        )
        if claimed is not None:
            await self._deliver_claimed(claimed, chunks)

    async def _deliver_claimed(self, job, chunks=None) -> None:
        token = job.delivery_token
        chunks = chunks if chunks is not None else format_telegram_chunks(job_response_text(job), limit=3900)
        if not await self.repository.set_story_delivery_chunk_count(job.id, token, len(chunks)):
            return
        sent = False
        error_code = None
        try:
            for index, chunk in enumerate(chunks, start=1):
                active = await self.repository.heartbeat_story_delivery(
                    job.id, token, self.settings.story_job_lease_seconds
                )
                if not active:
                    return
                if index == 1 and job.progress_message_id is not None:
                    await self.application.bot.edit_message_text(
                        chat_id=job.chat_id,
                        message_id=job.progress_message_id,
                        text=chunk,
                        parse_mode=ParseMode.HTML,
                    )
                else:
                    await self.application.bot.send_message(
                        chat_id=job.chat_id, text=chunk, parse_mode=ParseMode.HTML
                    )
                recorded = await self.repository.record_story_delivery_chunk(
                    job.id, token, index, self.settings.story_job_lease_seconds
                )
                if not recorded:
                    return
            sent = True
        except Exception as exc:
            error_code = type(exc).__name__
            logger.error("Story result delivery failed", extra={"exception_class": error_code})
        finally:
            enqueue_audio = bool(getattr(self.application, "bot_data", {}).get("story_audio_worker"))
            try:
                finished = await self.repository.finish_story_delivery(
                    job.id,
                    token,
                    sent=sent,
                    error_code=error_code,
                    enqueue_audio=enqueue_audio,
                )
            except Exception as exc:
                logger.error(
                    "Story delivery state or audio queue persistence failed",
                    extra=log_context(
                        story_job_id=str(job.id),
                        enqueue_audio_requested=enqueue_audio,
                        **safe_database_error_fields(exc),
                    ),
                )
                raise
            if finished and sent and enqueue_audio:
                logger.info(
                    "Story audio job persisted after successful story delivery",
                    extra=log_context(story_job_id=str(job.id), audio_status="pending"),
                )
            if finished and not sent:
                await self._notify_delivery_failure()

    async def _notify_delivery_failure(self) -> None:
        job = await self.repository.claim_story_delivery_failure_notice()
        if job is None:
            return
        count = job.delivery_chunk_count or "unknown"
        text = (
            "Your story was saved, but Telegram delivery was interrupted. "
            f"The database confirms {job.delivered_chunk_count} of {count} parts; the last part may have an uncertain outcome. "
            "Use /storylast to retrieve the saved story."
        )
        try:
            await self.application.bot.send_message(chat_id=job.chat_id, text=text)
            await self.repository.mark_story_delivery_notice_sent(job.id)
        except Exception as exc:
            logger.error("Story delivery failure notice failed", extra={"exception_class": type(exc).__name__})


def job_response_text(job) -> str:
    from telegram_ai_agent.stories.workflow import format_story_report

    return format_story_report(
        {
            "draft": job.generated_story,
            "estimated_duration_seconds": job.estimated_duration_seconds,
            "emotion_analysis": job.emotion_analysis,
            "language": job.language,
        }
    )
