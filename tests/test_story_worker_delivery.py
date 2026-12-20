import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
import asyncpg
from telegram.error import BadRequest
from sqlalchemy.exc import ProgrammingError

from telegram_ai_agent.stories.worker import StoryJobWorker
from telegram_ai_agent.database.schema_diagnostics import safe_story_schema_diagnostic


@pytest.mark.asyncio
async def test_partial_chunk_failure_is_at_most_once_and_notifies_correct_chat():
    token = object()
    job = SimpleNamespace(
        id="job-a",
        delivery_token=token,
        chat_id=12345,
        progress_message_id=765,
        generated_story="The story continues. " * 1200,
        estimated_duration_seconds=130,
        language="en",
        emotion_analysis={
            "dominant_emotion": "joy",
            "secondary_emotions": [],
            "emotion_timeline": [
                {"stage": "opening", "emotion": "curiosity", "intensity": 0.3, "reason": "A mystery appears."},
                {"stage": "ending", "emotion": "joy", "intensity": 0.8, "reason": "The mystery resolves."},
            ],
            "overall_tone": "warm",
            "audience_impact": "Encouraging.",
            "confidence": 0.9,
        },
        delivered_chunk_count=1,
        delivery_chunk_count=None,
    )
    notice_job = SimpleNamespace(
        id="job-a", chat_id=12345, delivered_chunk_count=1, delivery_chunk_count=4
    )

    class FakeRepository:
        def __init__(self):
            self.recorded = []
            self.finish_args = None
            self.notice_claimed = False

        async def set_story_delivery_chunk_count(self, job_id, delivery_token, count):
            job.delivery_chunk_count = count
            return delivery_token is token

        async def heartbeat_story_delivery(self, job_id, delivery_token, lease_seconds):
            return delivery_token is token

        async def record_story_delivery_chunk(self, job_id, delivery_token, number, lease_seconds):
            if number == 1:
                self.recorded.append(number)
                return True
            return False

        async def finish_story_delivery(self, job_id, delivery_token, *, sent, error_code=None, enqueue_audio=False):
            self.finish_args = (sent, error_code)
            return True

        async def claim_story_delivery_failure_notice(self):
            if self.notice_claimed:
                return None
            self.notice_claimed = True
            return notice_job

        async def mark_story_delivery_notice_sent(self, job_id):
            return None

    sends = []

    async def send_message(*, chat_id, text, **kwargs):
        sends.append((chat_id, text))
        if "delivery was interrupted" not in text:
            raise RuntimeError("later chunk failed")

    bot = SimpleNamespace(
        edit_message_text=AsyncMock(return_value=None),
        send_message=AsyncMock(side_effect=send_message),
    )
    worker = StoryJobWorker.__new__(StoryJobWorker)
    worker.settings = SimpleNamespace(story_job_lease_seconds=120)
    worker.application = SimpleNamespace(bot=bot)
    worker.repository = FakeRepository()

    await worker._deliver_claimed(job)

    bot.edit_message_text.assert_awaited_once()
    assert bot.edit_message_text.await_args.kwargs["chat_id"] == 12345
    assert worker.repository.recorded == [1]
    assert worker.repository.finish_args == (False, "RuntimeError")
    assert len(sends) == 2  # failed chunk attempt plus one user notice; no chunk replay
    assert all(chat_id == 12345 for chat_id, _ in sends)
    assert "1 of 4 parts" in sends[-1][1]
    assert "/storylast" in sends[-1][1]




@pytest.mark.asyncio
async def test_workflow_checks_cancellation_between_graph_nodes():
    from telegram_ai_agent.stories.worker import StoryCancelled

    class FakeRepository:
        async def story_job_claim_state(self, job_id, claim_token):
            return "cancelled"

    class FakeGraph:
        async def astream(self, *args, **kwargs):
            yield {"generate_story": {"draft": "draft"}}

    worker = StoryJobWorker.__new__(StoryJobWorker)
    worker.repository = FakeRepository()
    worker.graph = FakeGraph()
    worker._progress = AsyncMock()
    job = SimpleNamespace(
        original_request="idea",
        genre="mystery",
        topic="idea",
        language="en",
        tone=None,
        additional_instructions=None,
        checkpoint_thread_id="thread-a",
        id="job-a",
    )

    with pytest.raises(StoryCancelled):
        await worker._run_graph(job, object())
    worker._progress.assert_not_awaited()


@pytest.mark.asyncio
async def test_requested_duration_is_forwarded_to_workflow_without_rewriting():
    request_text = "/story 60 seconds a mother and child"
    captured = {}

    class FakeRepository:
        async def story_job_claim_state(self, job_id, claim_token):
            return "active"

    class FakeGraph:
        async def astream(self, state, **kwargs):
            captured.update(state)
            yield {"parse_request": {"requested_duration_seconds": 60}}

    worker = StoryJobWorker.__new__(StoryJobWorker)
    worker.repository = FakeRepository()
    worker.graph = FakeGraph()
    worker._progress = AsyncMock()
    job = SimpleNamespace(
        original_request=request_text,
        genre="custom",
        topic="a mother and child",
        language="en",
        tone=None,
        additional_instructions="gentle ending",
        checkpoint_thread_id="duration-thread",
        id="duration-job",
    )

    await worker._run_graph(job, object())

    assert captured["request_text"] == request_text
    assert captured["additional_instructions"] == "gentle ending"


@pytest.mark.asyncio
async def test_worker_runs_stale_delivery_recovery_at_startup(monkeypatch):
    from telegram_ai_agent.stories import worker as worker_module

    worker = StoryJobWorker.__new__(StoryJobWorker)
    worker._stopping = asyncio.Event()
    worker._tasks = set()
    worker._claimed_any = False
    worker._shutdown_complete = asyncio.Event()
    worker.settings = SimpleNamespace(
        story_max_job_attempts=3,
        story_max_concurrent_jobs=1,
        story_job_lease_seconds=120,
        story_worker_poll_seconds=0.01,
    )

    class FakeRepository:
        recovery_calls = 0

        async def fail_expired_story_jobs_at_attempt_limit(self, unused):
            worker._stopping.set()
            return 0

        async def recover_stale_story_deliveries(self):
            self.recovery_calls += 1
            return 0

        async def claim_next_story_delivery(self, *unused):
            return None

    worker.repository = FakeRepository()
    worker._notify_delivery_failure = AsyncMock()
    monkeypatch.setattr(worker_module.asyncio, "sleep", AsyncMock())

    await worker.start()

    assert worker.repository.recovery_calls == 1
    assert worker._shutdown_complete.is_set()


@pytest.mark.asyncio
async def test_lease_renewal_error_signals_worker_to_abort(monkeypatch):
    class FakeRepository:
        async def heartbeat_story_job(self, *args):
            raise ConnectionError("database unavailable")

    worker = StoryJobWorker.__new__(StoryJobWorker)
    worker.repository = FakeRepository()
    worker.worker_id = "worker"
    worker.settings = SimpleNamespace(story_job_lease_seconds=30)
    monkeypatch.setattr("telegram_ai_agent.stories.worker.asyncio.sleep", AsyncMock())
    lost = asyncio.Event()
    task = asyncio.create_task(worker._keep_lease(SimpleNamespace(id="job"), object(), lost))
    await asyncio.wait_for(lost.wait(), timeout=1)
    await task


@pytest.mark.asyncio
async def test_long_running_generation_sends_periodic_progress_update(monkeypatch):
    from telegram_ai_agent.stories import worker as worker_module

    now = [0.0]
    sleeps = []

    async def advance_clock(seconds):
        sleeps.append(seconds)
        now[0] += seconds

    class FakeRepository:
        heartbeats = 0

        async def heartbeat_story_job(self, *args):
            self.heartbeats += 1
            return self.heartbeats <= 6

    worker = StoryJobWorker.__new__(StoryJobWorker)
    worker.repository = FakeRepository()
    worker.worker_id = "worker"
    worker.settings = SimpleNamespace(story_job_lease_seconds=30)
    worker._progress = AsyncMock()
    job = SimpleNamespace(id="long-story-job")
    lost = asyncio.Event()
    monkeypatch.setattr(worker_module.asyncio, "sleep", advance_clock)
    monkeypatch.setattr(worker_module, "time", SimpleNamespace(monotonic=lambda: now[0]))

    await worker._keep_lease(job, object(), lost)

    assert lost.is_set()
    worker._progress.assert_awaited_once_with(
        job, "Your story is still being created. I’ll send it here when it’s ready."
    )
    assert sleeps == [10] * 7


@pytest.mark.asyncio
async def test_progress_message_keeps_markdown_sensitive_text_plain(caplog):
    sent = AsyncMock(return_value=SimpleNamespace(message_id=91))
    repository = SimpleNamespace(save_story_progress_message=AsyncMock())
    worker = StoryJobWorker.__new__(StoryJobWorker)
    worker.application = SimpleNamespace(bot=SimpleNamespace(send_message=sent))
    worker.repository = repository
    worker._progress_locks = {}
    job = SimpleNamespace(id="job-format", chat_id=9, progress_message_id=None)

    await worker._progress(job, "Progress: *bold* _italic_ [link](x) <tag> & #1")

    sent.assert_awaited_once_with(
        chat_id=9, text="Progress: *bold* _italic_ [link](x) <tag> & #1"
    )
    assert "parse_mode" not in sent.await_args.kwargs
    repository.save_story_progress_message.assert_awaited_once_with("job-format", 91)


@pytest.mark.asyncio
async def test_progress_bad_request_does_not_block_final_story_delivery(monkeypatch, caplog):
    from telegram_ai_agent.stories import worker as worker_module

    bot = SimpleNamespace(
        edit_message_text=AsyncMock(side_effect=BadRequest("Message is not modified")),
        send_message=AsyncMock(return_value=None),
    )
    job = SimpleNamespace(id="job-delivery", chat_id=42, progress_message_id=7)
    repository = SimpleNamespace(
        set_story_delivery_chunk_count=AsyncMock(return_value=True),
        heartbeat_story_delivery=AsyncMock(return_value=True),
        record_story_delivery_chunk=AsyncMock(return_value=True),
        finish_story_delivery=AsyncMock(return_value=True),
    )
    worker = StoryJobWorker.__new__(StoryJobWorker)
    worker.application = SimpleNamespace(bot=bot)
    worker.repository = repository
    worker.settings = SimpleNamespace(story_job_lease_seconds=120)
    worker._progress_locks = {}
    worker._progress_locks[job.id] = asyncio.Lock()

    await worker._progress(job, "Still working…")
    monkeypatch.setattr(worker_module, "job_response_text", lambda unused: "Final story delivered")
    await worker._deliver_claimed(
        SimpleNamespace(id="job-delivery", delivery_token=object(), chat_id=42, progress_message_id=None)
    )

    assert "Story progress delivery failed" in caplog.text
    assert caplog.records[-1].category == "message_not_modified"
    bot.send_message.assert_awaited_once()
    assert bot.send_message.await_args.kwargs["text"] == "Final story delivered"
    repository.finish_story_delivery.assert_awaited_once()


@pytest.mark.asyncio
async def test_successful_story_delivery_persists_tts_job_before_worker_notification(caplog):
    caplog.set_level("INFO")
    events = []

    async def send_message(**_kwargs):
        events.append("story_sent")

    class Repository:
        async def set_story_delivery_chunk_count(self, *_args):
            return True

        async def heartbeat_story_delivery(self, *_args):
            return True

        async def record_story_delivery_chunk(self, *_args):
            return True

        async def finish_story_delivery(self, *_args, sent, enqueue_audio=False, **_kwargs):
            assert sent is True and enqueue_audio is True
            events.append("tts_job_persisted")
            return True

    worker = StoryJobWorker.__new__(StoryJobWorker)
    worker.application = SimpleNamespace(
        bot=SimpleNamespace(send_message=send_message),
        bot_data={"story_audio_worker": object()},
    )
    worker.repository = Repository()
    worker.settings = SimpleNamespace(story_job_lease_seconds=120)
    worker._progress_locks = {}
    job = SimpleNamespace(
        id="job-audio-enqueue", delivery_token=object(), chat_id=98,
        progress_message_id=None,
    )

    await worker._deliver_claimed(job, chunks=["validated story"])

    assert events == ["story_sent", "tts_job_persisted"]
    assert "Story audio job persisted after successful story delivery" in caplog.text


@pytest.mark.asyncio
async def test_tts_queue_persistence_failure_is_logged_safely_and_propagated(caplog):
    from sqlalchemy.exc import OperationalError

    class DriverError(Exception):
        sqlstate = "42P01"

    secret_marker = "do-not-log-db-secret"

    class Repository:
        async def set_story_delivery_chunk_count(self, *_args):
            return True

        async def heartbeat_story_delivery(self, *_args):
            return True

        async def record_story_delivery_chunk(self, *_args):
            return True

        async def finish_story_delivery(self, *_args, **_kwargs):
            raise OperationalError("INSERT INTO story_audio_assets", {}, DriverError(secret_marker))

    worker = StoryJobWorker.__new__(StoryJobWorker)
    worker.application = SimpleNamespace(
        bot=SimpleNamespace(send_message=AsyncMock(return_value=None)),
        bot_data={"story_audio_worker": object()},
    )
    worker.repository = Repository()
    worker.settings = SimpleNamespace(story_job_lease_seconds=120)
    worker._progress_locks = {}
    job = SimpleNamespace(
        id="job-audio-failure", delivery_token=object(), chat_id=99,
        progress_message_id=None,
    )

    with pytest.raises(OperationalError):
        await worker._deliver_claimed(job, chunks=["validated story"])

    assert "Story delivery state or audio queue persistence failed" in caplog.text
    assert secret_marker not in caplog.text
    assert caplog.records[-1].database_sqlstate == "42P01"


@pytest.mark.asyncio
async def test_story_workflow_error_code_is_logged_without_story_content(caplog):
    from telegram_ai_agent.stories.workflow import StoryWorkflowError

    class FakeRepository:
        max_attempts = None
        error_code = None

        async def story_job_claim_state(self, *unused):
            return "active"

        async def fail_or_retry_story_job(self, *unused):
            self.max_attempts = unused[3]
            self.error_code = unused[4]
            return "failed"

    worker = StoryJobWorker.__new__(StoryJobWorker)
    worker.settings = SimpleNamespace(story_job_lease_seconds=120, story_max_job_attempts=3)
    worker.repository = FakeRepository()
    worker.worker_id = "worker-test"
    worker._semaphore = asyncio.Semaphore(1)
    worker._progress_locks = {}
    worker._progress = AsyncMock()
    worker._keep_lease = AsyncMock()
    worker._run_graph = AsyncMock(side_effect=StoryWorkflowError(
        "emotion_analysis_validation_exhausted",
        diagnostics={"language": "en", "emotion_attempt_count": 2, "revision_count": 1},
    ))
    job = SimpleNamespace(id="job-workflow", claim_token=object())

    await worker._process(job)

    assert caplog.records[-1].workflow_error_code == "emotion_analysis_validation_exhausted"
    assert caplog.records[-1].exception_class == "StoryWorkflowError"
    assert caplog.records[-1].story_job_id == "job-workflow"
    assert caplog.records[-1].correlation_id != "unavailable"
    assert caplog.records[-1].language == "en"
    assert caplog.records[-1].emotion_attempt_count == 2
    assert caplog.records[-1].revision_count == 1
    assert "private" not in caplog.text
    assert worker.repository.max_attempts == 1
    assert worker.repository.error_code == "emotion_analysis_validation_exhausted"


@pytest.mark.asyncio
async def test_worker_completes_and_delivers_valid_story_when_optional_emotions_are_unavailable():
    class FakeRepository:
        saved = None

        async def story_job_claim_state(self, *_args):
            return "active"

        async def complete_story_job(self, *_args, **kwargs):
            self.saved = kwargs
            return True

    worker = StoryJobWorker.__new__(StoryJobWorker)
    worker.settings = SimpleNamespace(story_job_lease_seconds=120, story_max_job_attempts=3)
    worker.repository = FakeRepository()
    worker.worker_id = "worker-optional-emotion"
    worker._semaphore = asyncio.Semaphore(1)
    worker._progress_locks = {}
    worker._progress = AsyncMock()
    worker._keep_lease = AsyncMock()
    worker._run_graph = AsyncMock(return_value={
        "draft": "A validated story with a complete ending.",
        "estimated_duration_seconds": 60,
        "emotion_analysis": None,
    })
    worker._deliver = AsyncMock()
    job = SimpleNamespace(id="job-no-emotion", claim_token=object())

    await worker._process(job)

    assert worker.repository.saved["story"] == "A validated story with a complete ending."
    assert worker.repository.saved["emotion_analysis"] is None
    worker._deliver.assert_awaited_once_with(job.id)


def test_story_failure_messages_are_category_specific_and_do_not_leak_details():
    from telegram_ai_agent.agents.groq_cooldown import GroqCooldownActive
    from telegram_ai_agent.stories.worker import story_failure_message
    from telegram_ai_agent.stories.workflow import StoryWorkflowError

    duration = story_failure_message(StoryWorkflowError("duration_validation_exhausted_8_seconds"))
    limited = story_failure_message(GroqCooldownActive(761, limit_type="RPD"))
    provider = story_failure_message(RuntimeError("private story prompt and API key details"))

    assert duration == "I couldn't create a complete story of your requested duration. Please try again."
    assert "daily request limit" in limited
    assert "about 13 minutes" in limited
    assert "private story prompt" not in provider
    assert "API key" not in provider
    assert "temporary problem" in provider


@pytest.mark.asyncio
async def test_worker_shutdown_explains_interruption_before_releasing_story(monkeypatch):
    started = asyncio.Event()

    class FakeRepository:
        async def story_job_claim_state(self, *unused):
            return "active"

    async def blocked_graph(*unused):
        started.set()
        await asyncio.Event().wait()

    worker = StoryJobWorker.__new__(StoryJobWorker)
    worker.repository = FakeRepository()
    worker.settings = SimpleNamespace(story_job_lease_seconds=120, story_max_job_attempts=3)
    worker.worker_id = "worker-interruption"
    worker._semaphore = asyncio.Semaphore(1)
    worker._progress_locks = {}
    worker._progress = AsyncMock()
    worker._keep_lease = AsyncMock()
    worker._run_graph = blocked_graph
    job = SimpleNamespace(id="job-interrupted", claim_token=object())

    task = asyncio.create_task(worker._process(job))
    await asyncio.wait_for(started.wait(), timeout=1)
    task.cancel()
    await asyncio.gather(task, return_exceptions=True)

    assert "processing was interrupted" in worker._progress.await_args_list[-1].args[1]
    assert "retry it if possible" in worker._progress.await_args_list[-1].args[1]


@pytest.mark.asyncio
async def test_progress_edits_queued_confirmation_instead_of_sending_duplicate_message():
    events = []

    async def edit_message_text(**kwargs):
        events.append(("edit", kwargs["message_id"], kwargs["text"]))

    worker = StoryJobWorker.__new__(StoryJobWorker)
    worker.application = SimpleNamespace(bot=SimpleNamespace(edit_message_text=edit_message_text))
    worker.repository = SimpleNamespace(save_story_progress_message=AsyncMock())
    worker._progress_locks = {}
    job = SimpleNamespace(id="progress-order", chat_id=40, progress_message_id=404)

    events.append(("queued_ack", 404))
    await worker._progress(job, "Your story is being created.")
    await worker._progress(job, "Your story is being created.")

    assert events[0] == ("queued_ack", 404)
    assert events[1] == ("edit", 404, "Your story is being created.")
    assert len(events) == 2


@pytest.mark.asyncio
async def test_story_rate_limit_returns_job_to_queue_without_consuming_attempt(caplog):
    from telegram_ai_agent.agents.groq_cooldown import GroqCooldownActive

    class FakeRepository:
        def __init__(self):
            self.deferred = None
            self.failed = False

        async def story_job_claim_state(self, *unused):
            return "active"

        async def defer_story_job_for_rate_limit(self, *args):
            self.deferred = args
            return True

        async def fail_or_retry_story_job(self, *unused):
            self.failed = True
            return "failed"

    worker = StoryJobWorker.__new__(StoryJobWorker)
    worker.settings = SimpleNamespace(story_job_lease_seconds=120, story_max_job_attempts=3)
    worker.repository = FakeRepository()
    worker.worker_id = "worker-cooldown"
    worker._semaphore = asyncio.Semaphore(1)
    worker._progress_locks = {}
    worker._progress = AsyncMock()
    worker._keep_lease = AsyncMock()
    worker._run_graph = AsyncMock(side_effect=GroqCooldownActive(864, limit_type="RPD"))
    token = object()
    job = SimpleNamespace(id="job-rate-limited", claim_token=token)

    await worker._process(job)

    assert worker.repository.deferred == (job.id, worker.worker_id, token, "rate_limit_rpd")
    assert worker.repository.failed is False
    assert worker._progress.await_count == 2  # started progress plus cooldown status
    assert "temporarily rate-limited" in worker._progress.await_args_list[-1].args[1]
    assert "Story job returned to durable queue during Groq cooldown" in caplog.text


@pytest.mark.asyncio
async def test_worker_consumes_task_errors_and_logs_only_exception_class(caplog):
    worker = StoryJobWorker.__new__(StoryJobWorker)
    worker._tasks = set()

    async def fail():
        raise RuntimeError("private request contents")

    task = asyncio.create_task(fail())
    worker._track(task)
    await asyncio.gather(task, return_exceptions=True)
    await asyncio.sleep(0)

    assert task not in worker._tasks
    assert "Story worker task failed" in caplog.text
    assert caplog.records[-1].exception_class == "RuntimeError"
    assert "private request contents" not in caplog.text


@pytest.mark.asyncio
async def test_missing_story_schema_logs_actionable_sanitized_error_once(caplog):
    class FakeRepository:
        poll_count = 0

        async def fail_expired_story_jobs_at_attempt_limit(self, unused):
            self.poll_count += 1
            raise ProgrammingError(
                "UPDATE story_jobs SET ...",
                {"password": "must-not-appear", "prompt": "private content"},
                asyncpg.exceptions.UndefinedTableError('relation "story_jobs" does not exist'),
            )

        async def release_story_claims(self, *unused):
            raise AssertionError("no Story claims can exist before schema initialization")

    worker = StoryJobWorker.__new__(StoryJobWorker)
    worker.repository = FakeRepository()
    worker.settings = SimpleNamespace(story_max_job_attempts=3, story_worker_poll_seconds=0)
    worker._stopping = asyncio.Event()
    worker._tasks = set()
    worker._claimed_any = False
    worker._shutdown_complete = asyncio.Event()

    await worker.start()

    assert worker.repository.poll_count == 1
    assert worker._shutdown_complete.is_set()
    assert "required Story database schema is missing" in caplog.text
    assert "0004_story_delivery_leases" in caplog.text
    record = caplog.records[-1]
    assert record.database_sqlstate == "42P01"
    assert record.schema_object == "story_jobs"
    assert record.exception_class == "ProgrammingError"
    assert "must-not-appear" not in caplog.text
    assert "private content" not in caplog.text
    assert "UPDATE story_jobs" not in caplog.text


@pytest.mark.parametrize(
    ("error", "expected"),
    [
        (
            asyncpg.exceptions.UndefinedTableError('relation "story_jobs" does not exist'),
            {
                "database_sqlstate": "42P01",
                "schema_object": "story_jobs",
                "required_migration": "0004_story_delivery_leases",
                "schema_error": "required_story_table_missing",
            },
        ),
        (
            asyncpg.exceptions.UndefinedColumnError(
                'column "claim_token" of relation "story_jobs" does not exist'
            ),
            {
                "database_sqlstate": "42703",
                "schema_object": "story_jobs.claim_token",
                "required_migration": "0004_story_delivery_leases",
                "schema_error": "required_story_column_missing",
            },
        ),
        (
            asyncpg.exceptions.UndefinedTableError('relation "story_audio_assets" does not exist'),
            {
                "database_sqlstate": "42P01",
                "schema_object": "story_audio_assets",
                "required_migration": "0005_story_audio_assets",
                "schema_error": "required_story_table_missing",
            },
        ),
    ],
)
def test_asyncpg_schema_diagnostics_use_only_allowlisted_metadata(error, expected):
    exc = ProgrammingError(
        "sensitive SQL statement",
        {"password": "not-logged", "parameter": "private-message"},
        error,
    )

    result = safe_story_schema_diagnostic(exc)

    assert result == expected
    assert not hasattr(error, "diag") or error.diag is None
    assert "not-logged" not in str(result)
    assert "private-message" not in str(result)


@pytest.mark.asyncio
async def test_child_tasks_are_cancelled_and_drained_before_claim_cleanup(monkeypatch):
    from telegram_ai_agent.stories import worker as worker_module

    monkeypatch.setattr(worker_module, "WORKER_DRAIN_GRACE_SECONDS", 0.01)
    monkeypatch.setattr(worker_module, "WORKER_CHILD_CANCEL_TIMEOUT_SECONDS", 0.2)
    cancelled = asyncio.Event()

    async def child_work():
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            cancelled.set()
            raise

    task = asyncio.create_task(child_work())
    worker = StoryJobWorker.__new__(StoryJobWorker)
    worker._tasks = set()
    worker._track(task)

    drained = await worker._drain_child_tasks()

    assert drained is True
    assert cancelled.is_set()
    assert task.done()
    assert not worker._tasks
