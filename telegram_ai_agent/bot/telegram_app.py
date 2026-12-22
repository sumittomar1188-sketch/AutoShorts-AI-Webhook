import asyncio
import importlib.util
import logging
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

from sqlalchemy import text
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from telegram.ext import Application, ApplicationBuilder, CallbackQueryHandler, MessageHandler, filters

from telegram_ai_agent.agents.graph import build_agent
from telegram_ai_agent.bot.commands import command_handlers
from telegram_ai_agent.bot.handlers import (
    error_handler,
    handle_text_message,
    story_callback,
    story_instructions_callback,
    youtube_callback,
)
from telegram_ai_agent.bot.request_queue import PerUserRequestQueue
from telegram_ai_agent.config import Settings
from telegram_ai_agent.database.connection import create_database_engine, create_session_factory
from telegram_ai_agent.database.schema_diagnostics import safe_story_schema_diagnostic
from telegram_ai_agent.observability import safe_database_error_fields
from telegram_ai_agent.bot.distributed_polling_owner import PostgresPollingOwner
from telegram_ai_agent.health_server import mark_ready

logger = logging.getLogger(__name__)
WORKER_STOP_TIMEOUT_SECONDS = 30


class StoryWorkerShutdownTimeout(RuntimeError):
    """Raised to prevent PTB from shutting down the Bot under an active worker."""


async def _stop_story_worker(application: Application) -> bool:
    workers = (
        ("story_worker", "story_worker_task", "Story worker"),
        ("story_audio_worker", "story_audio_worker_task", "Story audio worker"),
        ("story_video_worker", "story_video_worker_task", "Story video worker"),
        ("youtube_worker", "youtube_worker_task", "YouTube worker"),
        ("media_retention_worker", "media_retention_worker_task", "Media retention worker"),
    )
    for worker_key, task_key, label in workers:
        worker = application.bot_data.get(worker_key)
        worker_task = application.bot_data.get(task_key)
        if worker is not None:
            try:
                await worker.stop()
            except Exception as exc:
                logger.error(f"{label} stop signal failed", extra={"exception_class": type(exc).__name__})
                return False
        if worker_task is not None:
            if not worker_task.done():
                worker_task.cancel()
                _, pending = await asyncio.wait({worker_task}, timeout=WORKER_STOP_TIMEOUT_SECONDS)
                if pending:
                    logger.error(
                        f"{label} did not stop within the shutdown deadline; persistence resources remain open",
                        extra={"timeout_seconds": WORKER_STOP_TIMEOUT_SECONDS},
                    )
                    return False
            await asyncio.gather(worker_task, return_exceptions=True)
        if worker is not None and getattr(worker, "_tasks", None):
            unfinished = [task for task in worker._tasks if not task.done()]
            if unfinished:
                logger.error(
                    f"{label} still has unfinished child tasks; persistence resources remain open",
                    extra={"child_task_count": len(unfinished)},
                )
                return False
        application.bot_data.pop(task_key, None)
    return True


class StoryLifecycleApplication(Application):
    """Start the Story worker after PTB starts and drain it before Bot shutdown."""

    async def start(self) -> None:
        await super().start()
        owner = self.bot_data.get("postgres_polling_owner")
        if owner is not None:
            self.bot_data["postgres_polling_owner_task"] = asyncio.create_task(
                owner.monitor(self), name="postgres-polling-owner-heartbeat"
            )
        for worker_key, task_key, task_name in (
            ("story_worker", "story_worker_task", "story-job-worker"),
            ("story_audio_worker", "story_audio_worker_task", "story-audio-worker"),
            ("story_video_worker", "story_video_worker_task", "story-video-worker"),
            ("youtube_worker", "youtube_worker_task", "youtube-upload-worker"),
            ("media_retention_worker", "media_retention_worker_task", "media-retention-worker"),
        ):
            worker = self.bot_data.get(worker_key)
            if worker is None:
                continue
            task = self.bot_data.get(task_key)
            if task is None or task.done():
                self.bot_data[task_key] = asyncio.create_task(worker.start(), name=task_name)

    def stop_running(self) -> None:
        # The PTB owner monitor predates the FastAPI host. In webhook mode
        # there is no run_polling loop to stop; withdraw readiness instead.
        if self.bot_data.get("webhook_mode"):
            mark_ready(False)
            logger.critical("Webhook process lost PostgreSQL ownership; readiness withdrawn")
            return
        super().stop_running()

    async def stop(self) -> None:
        stop_error = None
        try:
            await super().stop()
        except BaseException as exc:
            stop_error = exc
        owner_task = self.bot_data.get("postgres_polling_owner_task")
        if owner_task is not None:
            owner_task.cancel()
            await asyncio.gather(owner_task, return_exceptions=True)
        oauth_server = self.bot_data.get("youtube_oauth_server")
        if oauth_server is not None:
            try:
                await oauth_server.close()
            except Exception as exc:
                logger.error("YouTube OAuth callback server cleanup failed",
                             extra={"exception_class": type(exc).__name__})
                if stop_error is None:
                    stop_error = exc
        if not await _stop_story_worker(self):
            logger.critical(
                "Fatal shutdown: Story worker did not terminate; refusing Bot and persistence shutdown"
            )
            raise StoryWorkerShutdownTimeout(
                "Story worker shutdown timed out; Bot shutdown was blocked to protect active resources"
            ) from stop_error
        if stop_error is not None:
            raise stop_error

    async def shutdown(self) -> None:
        if not await _stop_story_worker(self):
            logger.critical(
                "Fatal shutdown: Story worker is still active; refusing Bot and persistence shutdown"
            )
            raise StoryWorkerShutdownTimeout(
                "Story worker is still active; Bot shutdown was blocked to protect active resources"
            )
        await super().shutdown()


async def _post_init(application: Application) -> None:
    settings: Settings = application.bot_data["settings"]
    os.environ["LANGGRAPH_STRICT_MSGPACK"] = str(settings.langgraph_strict_msgpack).lower()
    engine = None
    saver_context = None
    saver_entered = False
    youtube_service = None
    youtube_oauth_server = None
    polling_owner = None
    try:
        engine = create_database_engine(settings.sqlalchemy_database_url)
        application.bot_data["engine"] = engine
        polling_owner = await PostgresPollingOwner.acquire(engine)
        application.bot_data["postgres_polling_owner"] = polling_owner
        application.bot_data["session_factory"] = create_session_factory(engine)
        if getattr(settings, "r2_enabled", False):
            async with engine.connect() as connection:
                await connection.execute(text("SELECT 1 FROM story_media_objects LIMIT 0"))
            from telegram_ai_agent.stories.media_storage import R2MediaStore

            application.bot_data["media_store"] = R2MediaStore(settings)
            logger.info("Private R2 canonical media storage initialized", extra={"r2_enabled": True})
        saver_context = AsyncPostgresSaver.from_conn_string(settings.checkpoint_database_url)
        saver = await saver_context.__aenter__()
        saver_entered = True
        await saver.setup()
        application.bot_data["checkpointer_context"] = saver_context
        application.bot_data["checkpointer"] = saver
        application.bot_data["agent"] = build_agent(settings, saver)
        from telegram_ai_agent.stories.worker import StoryJobWorker

        worker = StoryJobWorker(application, settings)
        application.bot_data["story_worker"] = worker
        if getattr(settings, "story_audio_enabled", False):
            storage_dir = settings.story_audio_storage_dir
            try:
                sdk_available = importlib.util.find_spec("google.genai") is not None
            except (ImportError, ModuleNotFoundError, ValueError):
                sdk_available = False
            if not sdk_available:
                logger.warning(
                    "Story audio worker disabled because a required local dependency is unavailable",
                    extra={"google_genai_available": False},
                )
            else:
                try:
                    async with engine.connect() as connection:
                        await connection.execute(text("SELECT 1 FROM story_audio_assets LIMIT 0"))
                    storage_dir.mkdir(parents=True, exist_ok=True)
                    with tempfile.NamedTemporaryFile(
                        mode="wb", prefix=".story-audio-write-check-", dir=storage_dir, delete=True
                    ) as probe:
                        probe.write(b"ok")
                        probe.flush()
                    from telegram_ai_agent.stories.audio_worker import StoryAudioWorker

                    application.bot_data["story_audio_worker"] = StoryAudioWorker(application, settings)
                except Exception as exc:
                    schema = safe_story_schema_diagnostic(exc)
                    if schema and schema.get("schema_object", "").startswith("story_audio_assets"):
                        logger.error(
                            "Story audio worker disabled: apply migration 0005_story_audio_assets",
                            extra=schema,
                        )
                    else:
                        logger.warning(
                            "Story audio worker disabled because persistent storage or database schema could not be initialized",
                            extra={
                                "exception_class": type(exc).__name__,
                                **(schema or safe_database_error_fields(exc)),
                            },
                        )
        else:
            logger.warning(
                "Story audio worker disabled because Gemini TTS configuration is incomplete",
                extra={
                    "gemini_api_key_configured": getattr(settings, "gemini_api_key", None) is not None,
                    "storage_path_configured": getattr(settings, "story_audio_storage_dir", None) is not None,
                },
            )
        if getattr(settings, "story_video_configured", False):
            try:
                if application.bot_data.get("story_audio_worker") is None:
                    raise RuntimeError("story_audio_worker_unavailable")
                async with engine.connect() as connection:
                    await connection.execute(text("SELECT 1 FROM story_video_jobs LIMIT 0"))
                storage_dir = settings.story_video_storage_dir
                storage_dir.mkdir(parents=True, exist_ok=True)
                with tempfile.NamedTemporaryFile(mode="wb", prefix=".story-video-write-check-", dir=storage_dir, delete=True) as probe:
                    probe.write(b"ok")
                    probe.flush()
                ffmpeg_path = shutil.which(settings.story_video_ffmpeg) or (settings.story_video_ffmpeg if Path(settings.story_video_ffmpeg).is_file() else None)
                ffprobe_path = shutil.which(settings.story_video_ffprobe) or (settings.story_video_ffprobe if Path(settings.story_video_ffprobe).is_file() else None)
                if not ffmpeg_path or not ffprobe_path:
                    raise RuntimeError("ffmpeg_or_ffprobe_unavailable")
                from telegram_ai_agent.stories.video_worker import StoryVideoWorker

                application.bot_data["story_video_worker"] = StoryVideoWorker(application, settings)
                application.bot_data["story_video_runtime_enabled"] = True
                logger.info("Story video worker initialized", extra={"video_worker_enabled": True})
            except Exception as exc:
                application.bot_data["story_video_runtime_enabled"] = False
                application.bot_data.pop("story_video_worker", None)
                diagnostic = safe_story_schema_diagnostic(exc)
                if diagnostic and diagnostic.get("schema_object", "").startswith("story_video_jobs"):
                    logger.error("Story video worker disabled: apply additive migration 0006_story_video_jobs", extra=diagnostic)
                else:
                    logger.warning("Story video worker disabled by failed local prerequisites",
                                   extra={"exception_class": type(exc).__name__})
        else:
            logger.info("Story video worker disabled by configuration")
        application.bot_data["youtube_runtime_enabled"] = False
        if getattr(settings, "youtube_upload_configured", False) and application.bot_data.get("story_video_runtime_enabled"):
            try:
                async with engine.connect() as connection:
                    await connection.execute(text("SELECT 1 FROM youtube_accounts LIMIT 0"))
                    await connection.execute(text("SELECT 1 FROM story_video_youtube_approvals LIMIT 0"))
                    await connection.execute(text("SELECT 1 FROM story_video_youtube_publications LIMIT 0"))
                from telegram_ai_agent.database.repository import Repository
                from telegram_ai_agent.stories.youtube import YouTubeService
                from telegram_ai_agent.stories.youtube_oauth_server import YouTubeOAuthCallbackServer
                from telegram_ai_agent.stories.youtube_worker import YouTubeUploadWorker

                youtube_repository = Repository(application.bot_data["session_factory"])
                youtube_service = YouTubeService(settings, youtube_repository)
                youtube_oauth_server = YouTubeOAuthCallbackServer(youtube_service, application.bot)
                await youtube_oauth_server.start(settings.youtube_oauth_bind_host, settings.youtube_oauth_bind_port)
                youtube_worker = YouTubeUploadWorker(application, settings)
                application.bot_data["youtube_service"] = youtube_service
                application.bot_data["youtube_oauth_server"] = youtube_oauth_server
                application.bot_data["youtube_worker"] = youtube_worker
                application.bot_data["youtube_runtime_enabled"] = True
                logger.info("YouTube consent and upload worker initialized")
            except Exception as exc:
                application.bot_data["youtube_runtime_enabled"] = False
                application.bot_data.pop("youtube_worker", None)
                application.bot_data.pop("youtube_service", None)
                application.bot_data.pop("youtube_oauth_server", None)
                if youtube_oauth_server is not None:
                    try:
                        await youtube_oauth_server.close()
                    except Exception as cleanup_exc:
                        logger.error("YouTube callback cleanup after startup failure failed",
                                     extra={"exception_class": type(cleanup_exc).__name__})
                if youtube_service is not None:
                    try:
                        await youtube_service.close()
                    except Exception as cleanup_exc:
                        logger.error("YouTube client cleanup after startup failure failed",
                                     extra={"exception_class": type(cleanup_exc).__name__})
                diagnostic = safe_story_schema_diagnostic(exc)
                if diagnostic and diagnostic.get("schema_object") == "story_video_youtube_publications":
                    logger.error("YouTube workflow disabled: apply additive migration 0008_youtube_publication_formats",
                                 extra=diagnostic)
                elif diagnostic and diagnostic.get("schema_object", "").startswith(("youtube_accounts", "story_video_youtube_approvals")):
                    logger.error("YouTube upload worker disabled: apply additive migration 0007_youtube_video_approval",
                                 extra=diagnostic)
                else:
                    logger.warning("YouTube upload workflow disabled by failed local prerequisites",
                                   extra={"exception_class": type(exc).__name__})
        else:
            youtube_configured = bool(getattr(settings, "youtube_upload_configured", False))
            video_worker_enabled = bool(application.bot_data.get("story_video_runtime_enabled", False))
            logger.info("YouTube OAuth callback server not started", extra={
                "startup_gate": "youtube_configuration_disabled" if not youtube_configured
                else "story_video_worker_unavailable",
                "youtube_upload_configured": youtube_configured,
                "story_video_runtime_enabled": video_worker_enabled,
            })
        logger.info("Database and LangGraph checkpointer initialized")
        if (getattr(settings, "media_retention_days", 0) > 0
                or getattr(settings, "local_scene_retention_days", 0) > 0):
            from telegram_ai_agent.stories.media_storage import MediaRetentionWorker

            application.bot_data["media_retention_worker"] = MediaRetentionWorker(application, settings)
    except Exception as exc:
        application.bot_data.pop("story_worker", None)
        audio_worker = application.bot_data.get("story_audio_worker")
        if audio_worker is not None:
            try:
                # post_init runs before workers are launched; stop() closes the
                # owned Gemini clients on this startup-failure path.
                await audio_worker.stop()
            except Exception as cleanup_exc:
                logger.error("Gemini TTS client cleanup after startup failure failed",
                             extra={"exception_class": type(cleanup_exc).__name__})
        application.bot_data.pop("story_audio_worker", None)
        application.bot_data.pop("story_video_worker", None)
        application.bot_data.pop("youtube_worker", None)
        application.bot_data.pop("media_retention_worker", None)
        application.bot_data.pop("youtube_service", None)
        if youtube_oauth_server is not None:
            try:
                await youtube_oauth_server.close()
            except Exception as cleanup_exc:
                logger.error("YouTube callback cleanup after startup failure failed",
                             extra={"exception_class": type(cleanup_exc).__name__})
        if youtube_service is not None:
            try:
                await youtube_service.close()
            except Exception as cleanup_exc:
                logger.error("YouTube client cleanup after startup failure failed",
                             extra={"exception_class": type(cleanup_exc).__name__})
        application.bot_data["story_video_runtime_enabled"] = False
        application.bot_data.pop("story_audio_worker_task", None)
        application.bot_data.pop("story_worker_task", None)
        application.bot_data.pop("checkpointer", None)
        application.bot_data.pop("checkpointer_context", None)
        if saver_entered and saver_context is not None:
            try:
                await saver_context.__aexit__(type(exc), exc, exc.__traceback__)
            except Exception as cleanup_exc:
                logger.error(
                    "Checkpointer cleanup after startup failure failed",
                    extra={"exception_class": type(cleanup_exc).__name__},
                )
        if polling_owner is not None:
            try:
                await polling_owner.release()
            except Exception as cleanup_exc:
                logger.error("PostgreSQL polling ownership cleanup after startup failure failed",
                             extra={"exception_class": type(cleanup_exc).__name__})
        media_store = application.bot_data.pop("media_store", None)
        if media_store is not None:
            try:
                media_store.close()
            except Exception as cleanup_exc:
                logger.error("R2 client cleanup after startup failure failed",
                             extra={"exception_class": type(cleanup_exc).__name__})
        if engine is not None:
            try:
                await engine.dispose()
            except Exception as cleanup_exc:
                logger.error(
                    "Database engine cleanup after startup failure failed",
                    extra={"exception_class": type(cleanup_exc).__name__},
                )
        mark_ready(False)
        application.bot_data.pop("engine", None)
        application.bot_data.pop("session_factory", None)
        logger.error("Application startup failed while initializing persistence (%s)", type(exc).__name__)
        raise


async def _post_shutdown(application: Application) -> None:
    mark_ready(False)
    if not await _stop_story_worker(application):
        logger.critical(
            "Fatal shutdown: persistence resources remain open because Story worker cleanup is incomplete"
        )
        raise StoryWorkerShutdownTimeout("Cannot close persistence resources while Story tasks remain active")
    oauth_server = application.bot_data.pop("youtube_oauth_server", None)
    if oauth_server is not None:
        try:
            await oauth_server.close()
        except Exception as exc:
            logger.error("YouTube OAuth callback server shutdown failed",
                         extra={"exception_class": type(exc).__name__})
    youtube_service = application.bot_data.pop("youtube_service", None)
    if youtube_service is not None:
        try:
            await youtube_service.close()
        except Exception as exc:
            logger.error("YouTube client shutdown failed", extra={"exception_class": type(exc).__name__})
    worker = application.bot_data.pop("story_worker", None)
    if worker is not None and not getattr(worker, "_shutdown_complete", asyncio.Event()).is_set():
        if getattr(worker, "_tasks", None):
            logger.error("Story worker cleanup did not complete; persistence resources remain open")
            application.bot_data["story_worker"] = worker
            return
    audio_worker = application.bot_data.pop("story_audio_worker", None)
    if audio_worker is not None and not getattr(audio_worker, "_shutdown_complete", asyncio.Event()).is_set():
        if getattr(audio_worker, "_tasks", None):
            logger.error("Story audio worker cleanup did not complete; persistence resources remain open")
            application.bot_data["story_audio_worker"] = audio_worker
            return
    video_worker = application.bot_data.pop("story_video_worker", None)
    if video_worker is not None and not getattr(video_worker, "_shutdown_complete", asyncio.Event()).is_set():
        if getattr(video_worker, "_tasks", None):
            logger.error("Story video worker cleanup did not complete; persistence resources remain open")
            application.bot_data["story_video_worker"] = video_worker
            return
    youtube_worker = application.bot_data.pop("youtube_worker", None)
    if youtube_worker is not None and not getattr(youtube_worker, "_shutdown_complete", asyncio.Event()).is_set():
        if getattr(youtube_worker, "_tasks", None):
            logger.error("YouTube worker cleanup did not complete; persistence resources remain open")
            application.bot_data["youtube_worker"] = youtube_worker
            return
    retention_worker = application.bot_data.pop("media_retention_worker", None)
    if retention_worker is not None and not getattr(retention_worker, "_stopping", asyncio.Event()).is_set():
        # The worker task is stopped by the shared lifecycle loop above.
        if application.bot_data.get("media_retention_worker_task") is not None:
            application.bot_data["media_retention_worker"] = retention_worker
            return
    polling_owner = application.bot_data.pop("postgres_polling_owner", None)
    if polling_owner is not None:
        try:
            await polling_owner.release()
        except Exception as exc:
            logger.error("PostgreSQL polling ownership release failed",
                         extra={"exception_class": type(exc).__name__})
    media_store = application.bot_data.pop("media_store", None)
    if media_store is not None:
        try:
            media_store.close()
        except Exception as exc:
            logger.error("R2 client shutdown failed", extra={"exception_class": type(exc).__name__})
    engine = application.bot_data.pop("engine", None)
    saver_context = application.bot_data.pop("checkpointer_context", None)
    cleanup_error = None
    try:
        if saver_context is not None:
            await saver_context.__aexit__(None, None, None)
    except Exception as exc:
        cleanup_error = exc
        logger.error(
            "Checkpointer shutdown failed",
            extra={"exception_class": type(exc).__name__},
        )
    finally:
        application.bot_data.pop("checkpointer", None)
        if engine is not None:
            try:
                await engine.dispose()
            except Exception as exc:
                logger.error(
                    "Database engine shutdown failed",
                    extra={"exception_class": type(exc).__name__},
                )
                if cleanup_error is None:
                    cleanup_error = exc
    if cleanup_error is not None:
        raise cleanup_error


def create_telegram_application(settings: Settings) -> Application:
    application = (
        ApplicationBuilder()
        .application_class(StoryLifecycleApplication)
        .token(settings.telegram_bot_token.get_secret_value())
        .post_init(_post_init)
        .post_shutdown(_post_shutdown)
        # Webhook requests call process_update directly, so each HTTP request
        # remains active until its handler finishes and receipt state is safe.
        .concurrent_updates(False)
        .build()
    )
    application.bot_data["settings"] = settings
    application.bot_data["webhook_mode"] = True
    application.bot_data["story_video_runtime_enabled"] = False
    application.bot_data["youtube_runtime_enabled"] = False
    application.bot_data["request_queue"] = PerUserRequestQueue()
    for handler in command_handlers():
        application.add_handler(handler)
    application.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, handle_text_message))
    application.add_handler(CallbackQueryHandler(story_callback, pattern=r"^story:genre:"))
    application.add_handler(CallbackQueryHandler(story_instructions_callback, pattern=r"^story:instructions:"))
    application.add_handler(CallbackQueryHandler(youtube_callback, pattern=r"^youtube:"))
    application.add_error_handler(error_handler)
    return application
