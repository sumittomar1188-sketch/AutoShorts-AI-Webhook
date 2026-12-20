import asyncio
import warnings
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from pydantic import SecretStr
from telegram.ext import CommandHandler, MessageHandler

from telegram.ext import Application

from telegram_ai_agent.bot.telegram_app import (
    StoryLifecycleApplication,
    StoryWorkerShutdownTimeout,
    create_telegram_application,
    _post_init,
    _post_shutdown,
)


class FakeSaver:
    def __init__(self, fail_setup=False):
        self.fail_setup = fail_setup

    async def setup(self):
        if self.fail_setup:
            raise RuntimeError("setup failed")


class FakeSaverContext:
    def __init__(self, saver=None, fail_enter=False):
        self.saver = saver or FakeSaver()
        self.fail_enter = fail_enter
        self.entered = False
        self.exit_calls = 0

    async def __aenter__(self):
        if self.fail_enter:
            raise RuntimeError("enter failed")
        self.entered = True
        return self.saver

    async def __aexit__(self, *exc_info):
        self.exit_calls += 1


class FakeEngine:
    def __init__(self):
        self.dispose = AsyncMock()


class FakePollingOwner:
    def __init__(self):
        self.release = AsyncMock()


@pytest.fixture(autouse=True)
def fake_distributed_polling_owner(monkeypatch):
    async def acquire(_engine):
        return FakePollingOwner()

    monkeypatch.setattr("telegram_ai_agent.bot.telegram_app.PostgresPollingOwner.acquire", acquire)


class FakeWorker:
    def __init__(self, application, settings):
        self.stopped = False

    async def start(self):
        return None

    async def stop(self):
        self.stopped = True


@pytest.mark.asyncio
@pytest.mark.parametrize("failure_stage", ["session_factory", "enter", "setup", "agent", "worker"])
async def test_startup_failure_closes_open_resources_and_preserves_exception(monkeypatch, failure_stage):
    engine = FakeEngine()
    context = FakeSaverContext(
        saver=FakeSaver(fail_setup=failure_stage == "setup"),
        fail_enter=failure_stage == "enter",
    )
    monkeypatch.setattr("telegram_ai_agent.bot.telegram_app.create_database_engine", lambda unused: engine)
    if failure_stage == "session_factory":
        def fail_session_factory(unused):
            raise RuntimeError("session factory failed")
        monkeypatch.setattr("telegram_ai_agent.bot.telegram_app.create_session_factory", fail_session_factory)
    else:
        monkeypatch.setattr("telegram_ai_agent.bot.telegram_app.create_session_factory", lambda unused: object())
    monkeypatch.setattr(
        "telegram_ai_agent.bot.telegram_app.AsyncPostgresSaver.from_conn_string",
        lambda unused: context,
    )
    if failure_stage == "agent":
        def fail_agent(*unused):
            raise RuntimeError("agent failed")
        monkeypatch.setattr("telegram_ai_agent.bot.telegram_app.build_agent", fail_agent)
    else:
        monkeypatch.setattr("telegram_ai_agent.bot.telegram_app.build_agent", lambda *unused: object())
    if failure_stage == "worker":
        class FailingWorker:
            def __init__(self, *unused):
                raise RuntimeError("worker failed")
        monkeypatch.setattr("telegram_ai_agent.stories.worker.StoryJobWorker", FailingWorker)
    else:
        monkeypatch.setattr("telegram_ai_agent.stories.worker.StoryJobWorker", FakeWorker)

    application = SimpleNamespace(bot_data={
        "settings": SimpleNamespace(
            langgraph_strict_msgpack=True,
            sqlalchemy_database_url="unused-test-url",
            checkpoint_database_url="unused-test-url",
        ),
    })
    with pytest.raises(RuntimeError, match="failed"):
        await _post_init(application)
    assert engine.dispose.await_count == 1
    assert context.exit_calls == (0 if failure_stage in {"enter", "session_factory"} else 1)
    assert "checkpointer_context" not in application.bot_data
    assert "engine" not in application.bot_data
    assert "session_factory" not in application.bot_data


@pytest.mark.asyncio
async def test_successful_startup_and_shutdown_are_idempotent_and_reusable(monkeypatch):
    engines = []
    contexts = []

    def make_engine(unused):
        engine = FakeEngine()
        engines.append(engine)
        return engine

    def make_context(unused):
        context = FakeSaverContext()
        contexts.append(context)
        return context

    monkeypatch.setattr("telegram_ai_agent.bot.telegram_app.create_database_engine", make_engine)
    monkeypatch.setattr("telegram_ai_agent.bot.telegram_app.create_session_factory", lambda unused: object())
    monkeypatch.setattr("telegram_ai_agent.bot.telegram_app.AsyncPostgresSaver.from_conn_string", make_context)
    monkeypatch.setattr("telegram_ai_agent.bot.telegram_app.build_agent", lambda *unused: object())
    monkeypatch.setattr("telegram_ai_agent.stories.worker.StoryJobWorker", FakeWorker)
    app = SimpleNamespace(
        bot_data={"settings": SimpleNamespace(
            langgraph_strict_msgpack=True,
            sqlalchemy_database_url="unused-test-url",
            checkpoint_database_url="unused-test-url",
        )},
    )

    await _post_init(app)
    assert "story_worker_task" not in app.bot_data
    await _post_shutdown(app)
    await _post_shutdown(app)
    await _post_init(app)
    assert "story_worker_task" not in app.bot_data
    await _post_shutdown(app)

    assert [context.exit_calls for context in contexts] == [1, 1]
    assert all(engine.dispose.await_count == 1 for engine in engines)


@pytest.mark.asyncio
async def test_story_worker_starts_only_after_application_start_without_ptb_warning(monkeypatch):
    started = asyncio.Event()
    audio_started = asyncio.Event()
    video_started = asyncio.Event()
    stopped = asyncio.Event()
    state = {"application_running_when_started": False}

    class Worker:
        async def start(self):
            state["application_running_when_started"] = app.running
            started.set()
            await stopped.wait()

        async def stop(self):
            stopped.set()

    class AudioWorker:
        async def start(self):
            audio_started.set()
            await stopped.wait()

        async def stop(self):
            stopped.set()

    class VideoWorker:
        async def start(self):
            video_started.set()
            await stopped.wait()

        async def stop(self):
            stopped.set()

    async def base_start(application):
        application._running = True

    async def base_stop(application):
        application._running = False

    monkeypatch.setattr(Application, "start", base_start)
    monkeypatch.setattr(Application, "stop", base_stop)
    app = object.__new__(StoryLifecycleApplication)
    app.bot_data = {
        "story_worker": Worker(), "story_audio_worker": AudioWorker(),
        "story_video_worker": VideoWorker(),
    }
    app._running = False

    with warnings.catch_warnings(record=True) as captured:
        warnings.simplefilter("always")
        await app.start()
        await asyncio.wait_for(started.wait(), timeout=1)
        await asyncio.wait_for(audio_started.wait(), timeout=1)
        await asyncio.wait_for(video_started.wait(), timeout=1)
        assert state["application_running_when_started"] is True
        await app.stop()
    assert not captured
    assert "story_worker_task" not in app.bot_data
    assert "story_audio_worker_task" not in app.bot_data
    assert "story_video_worker_task" not in app.bot_data


@pytest.mark.asyncio
async def test_post_init_registers_video_worker_after_schema_and_local_prerequisite_checks(
    monkeypatch, tmp_path
):
    from telegram_ai_agent.bot import telegram_app

    engine = FakeEngine()

    class Connection:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *_args):
            return None

        async def execute(self, statement):
            assert "story_" in str(statement)

    engine.connect = lambda: Connection()
    context = FakeSaverContext()
    monkeypatch.setattr(telegram_app, "create_database_engine", lambda _url: engine)
    monkeypatch.setattr(telegram_app, "create_session_factory", lambda _engine: object())
    monkeypatch.setattr(telegram_app.AsyncPostgresSaver, "from_conn_string", lambda _url: context)
    monkeypatch.setattr(telegram_app, "build_agent", lambda *_args: object())
    monkeypatch.setattr("telegram_ai_agent.stories.worker.StoryJobWorker", FakeWorker)
    monkeypatch.setattr("telegram_ai_agent.stories.audio_worker.StoryAudioWorker", FakeWorker)
    monkeypatch.setattr("telegram_ai_agent.stories.video_worker.StoryVideoWorker", FakeWorker)
    monkeypatch.setattr(telegram_app.importlib.util, "find_spec", lambda _name: object())
    monkeypatch.setattr(telegram_app.shutil, "which", lambda _name: "ffmpeg-test")
    monkeypatch.setattr(
        telegram_app.subprocess, "run",
        lambda *_args, **_kwargs: SimpleNamespace(stdout=" ... subtitles V->V\n"),
    )

    app = SimpleNamespace(bot_data={"settings": SimpleNamespace(
        langgraph_strict_msgpack=True,
        sqlalchemy_database_url="unused-test-url",
        checkpoint_database_url="unused-test-url",
        story_audio_enabled=True,
        gemini_api_key=SecretStr("test-key"),
        story_audio_storage_dir=tmp_path,
        story_video_configured=True,
        story_video_storage_dir=tmp_path,
        story_video_ffmpeg="ffmpeg",
        story_video_ffprobe="ffprobe",
        story_video_whisper_model_path=None,
    )})

    await _post_init(app)
    assert isinstance(app.bot_data.get("story_video_worker"), FakeWorker)
    assert app.bot_data["story_video_runtime_enabled"] is True
    await _post_shutdown(app)


@pytest.mark.asyncio
async def test_audio_worker_initialization_needs_no_ffmpeg_and_checks_wav_table(monkeypatch, tmp_path):
    from telegram_ai_agent.bot import telegram_app

    engine = FakeEngine()

    class Connection:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *_args):
            return None

        async def execute(self, statement):
            assert "story_audio_assets" in str(statement)

    engine.connect = lambda: Connection()
    context = FakeSaverContext()
    monkeypatch.setattr(telegram_app, "create_database_engine", lambda _url: engine)
    monkeypatch.setattr(telegram_app, "create_session_factory", lambda _engine: object())
    monkeypatch.setattr(telegram_app.AsyncPostgresSaver, "from_conn_string", lambda _url: context)
    monkeypatch.setattr(telegram_app, "build_agent", lambda *_args: object())
    monkeypatch.setattr("telegram_ai_agent.stories.worker.StoryJobWorker", FakeWorker)
    monkeypatch.setattr(telegram_app.importlib.util, "find_spec", lambda _name: object())

    class AudioWorker(FakeWorker):
        pass

    monkeypatch.setattr("telegram_ai_agent.stories.audio_worker.StoryAudioWorker", AudioWorker)
    app = SimpleNamespace(bot_data={"settings": SimpleNamespace(
        langgraph_strict_msgpack=True,
        sqlalchemy_database_url="unused-test-url",
        checkpoint_database_url="unused-test-url",
        story_audio_enabled=True,
        story_audio_storage_dir=tmp_path,
    )})

    await _post_init(app)
    assert isinstance(app.bot_data.get("story_audio_worker"), AudioWorker)
    assert not list(tmp_path.glob(".story-audio-write-check-*"))
    await _post_shutdown(app)


@pytest.mark.asyncio
async def test_post_init_failure_closes_initialized_audio_worker_before_persistence(monkeypatch, tmp_path):
    from telegram_ai_agent.bot import telegram_app

    engine = FakeEngine()

    class Connection:
        async def __aenter__(self): return self
        async def __aexit__(self, *_args): return None
        async def execute(self, _statement): return None

    engine.connect = lambda: Connection()
    context = FakeSaverContext()
    audio_worker = FakeWorker(None, None)
    monkeypatch.setattr(telegram_app, "create_database_engine", lambda _url: engine)
    monkeypatch.setattr(telegram_app, "create_session_factory", lambda _engine: object())
    monkeypatch.setattr(telegram_app.AsyncPostgresSaver, "from_conn_string", lambda _url: context)
    monkeypatch.setattr(telegram_app, "build_agent", lambda *_args: object())
    monkeypatch.setattr("telegram_ai_agent.stories.worker.StoryJobWorker", FakeWorker)
    monkeypatch.setattr(telegram_app.importlib.util, "find_spec", lambda _name: object())
    monkeypatch.setattr("telegram_ai_agent.stories.audio_worker.StoryAudioWorker",
                        lambda *_args: audio_worker)
    original_info = telegram_app.logger.info

    def fail_after_workers(message, *args, **kwargs):
        if message == "Database and LangGraph checkpointer initialized":
            raise RuntimeError("synthetic post-init failure")
        return original_info(message, *args, **kwargs)

    monkeypatch.setattr(telegram_app.logger, "info", fail_after_workers)
    app = SimpleNamespace(bot_data={"settings": SimpleNamespace(
        langgraph_strict_msgpack=True, sqlalchemy_database_url="unused-test-url",
        checkpoint_database_url="unused-test-url", story_audio_enabled=True,
        gemini_api_key=SecretStr("test-key"), story_audio_storage_dir=tmp_path,
        story_video_configured=False, youtube_upload_configured=False,
    )})
    with pytest.raises(RuntimeError, match="synthetic post-init failure"):
        await _post_init(app)
    assert audio_worker.stopped is True
    assert context.exit_calls == 1
    engine.dispose.assert_awaited_once()


@pytest.mark.asyncio
async def test_worker_is_awaited_before_post_shutdown_closes_resources(monkeypatch):
    events = []

    class Worker:
        _tasks = set()

        async def start(self):
            await asyncio.Event().wait()

        async def stop(self):
            events.append("worker_stop_requested")

    worker = Worker()

    class Engine:
        async def dispose(self):
            events.append("engine_closed")

    class SaverContext:
        async def __aexit__(self, *args):
            events.append("checkpointer_closed")

    async def base_start(application):
        application._running = True

    async def base_stop(application):
        application._running = False
        events.append("application_stopped")

    monkeypatch.setattr(Application, "start", base_start)
    monkeypatch.setattr(Application, "stop", base_stop)
    app = object.__new__(StoryLifecycleApplication)
    app._running = False
    app.bot_data = {
        "story_worker": worker,
        "engine": Engine(),
        "checkpointer_context": SaverContext(),
    }

    await app.start()
    await asyncio.sleep(0)
    await app.stop()
    events.append("worker_terminated")
    await _post_shutdown(app)

    assert events.index("application_stopped") < events.index("worker_terminated")
    assert events.index("worker_terminated") < events.index("checkpointer_closed")
    assert events.index("checkpointer_closed") < events.index("engine_closed")


@pytest.mark.asyncio
async def test_shutdown_timeout_fails_closed_and_blocks_bot_and_persistence_shutdown(monkeypatch):
    from telegram_ai_agent.bot import telegram_app

    monkeypatch.setattr(telegram_app, "WORKER_STOP_TIMEOUT_SECONDS", 0.01)
    release_child = asyncio.Event()
    release_worker = asyncio.Event()

    async def child_work():
        await release_child.wait()

    child = asyncio.create_task(child_work())
    async def stubborn_worker():
        try:
            await asyncio.Future()
        except asyncio.CancelledError:
            while not release_worker.is_set():
                try:
                    await release_worker.wait()
                except asyncio.CancelledError:
                    continue

    worker_task = asyncio.create_task(stubborn_worker())
    shutdown_called = False

    class Worker:
        _tasks = {child}

        async def stop(self):
            return None

    class Engine:
        disposed = False

        async def dispose(self):
            self.disposed = True

    class SaverContext:
        exited = False

        async def __aexit__(self, *args):
            self.exited = True

    async def base_shutdown(application):
        nonlocal shutdown_called
        shutdown_called = True

    async def base_stop(application):
        application._running = False

    monkeypatch.setattr(Application, "stop", base_stop)
    monkeypatch.setattr(Application, "shutdown", base_shutdown)
    app = object.__new__(StoryLifecycleApplication)
    app._running = True
    app.bot_data = {
        "story_worker": Worker(),
        "story_worker_task": worker_task,
        "engine": Engine(),
        "checkpointer_context": SaverContext(),
    }
    await asyncio.sleep(0)

    with pytest.raises(StoryWorkerShutdownTimeout):
        await app.stop()
    with pytest.raises(StoryWorkerShutdownTimeout):
        await app.shutdown()

    assert shutdown_called is False
    assert app.bot_data["engine"].disposed is False
    assert app.bot_data["checkpointer_context"].exited is False

    release_child.set()
    release_worker.set()
    await child
    await worker_task
    await app.shutdown()
    assert shutdown_called is True


@pytest.mark.asyncio
async def test_checkpointer_close_failure_still_disposes_engine():
    events = []

    class Worker:
        _tasks = set()
        _shutdown_complete = asyncio.Event()

        async def stop(self):
            return None

    class SaverContext:
        async def __aexit__(self, *args):
            events.append("checkpointer_close")
            raise RuntimeError("close failed")

    class Engine:
        async def dispose(self):
            events.append("engine_dispose")

    app = SimpleNamespace(bot_data={
        "story_worker": Worker(),
        "checkpointer_context": SaverContext(),
        "engine": Engine(),
    })

    with pytest.raises(RuntimeError, match="close failed"):
        await _post_shutdown(app)

    assert events == ["checkpointer_close", "engine_dispose"]


def test_application_lifecycle_override_preserves_chat_handlers():
    settings = SimpleNamespace(telegram_bot_token=SecretStr("123456:abcdefghijklmnopqrstuvwxyzABCDE123456"))

    app = create_telegram_application(settings)

    assert isinstance(app, StoryLifecycleApplication)
    registered = [handler for group in app.handlers.values() for handler in group]
    assert any(isinstance(handler, CommandHandler) and handler.commands == {"start"} for handler in registered)
    assert any(isinstance(handler, CommandHandler) and handler.commands == {"newchat"} for handler in registered)
    assert any(isinstance(handler, MessageHandler) for handler in registered)
