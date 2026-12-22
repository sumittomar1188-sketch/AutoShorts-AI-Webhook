import os
import asyncio
from datetime import datetime, timezone
from types import SimpleNamespace
from uuid import uuid4

import pytest
from langchain_core.messages import AIMessage, HumanMessage
from sqlalchemy import delete, select, text, update
from unittest.mock import AsyncMock

from telegram_ai_agent.bot.handlers import handle_text_message
from telegram_ai_agent.bot.request_queue import PerUserRequestQueue
from telegram_ai_agent.database.connection import create_database_engine, create_session_factory
from telegram_ai_agent.database.models import Base, Conversation, Message, StoryAudioAsset, StoryJob, StoryVideoJob, TelegramUpdateProcessing, User, YouTubeAccount
from telegram_ai_agent.database.repository import Repository
from telegram_ai_agent.bot.webhook_receipts import UpdateAlreadyProcessing, WebhookReceipts

TEST_DATABASE_URL = os.getenv("TEST_DATABASE_URL")
pytestmark = pytest.mark.skipif(not TEST_DATABASE_URL, reason="Set TEST_DATABASE_URL to run PostgreSQL integration tests")


@pytest.fixture
async def repository():
    schema = f"test_{uuid4().hex}"
    admin = create_database_engine(TEST_DATABASE_URL)
    async with admin.begin() as connection:
        await connection.execute(text(f'CREATE SCHEMA "{schema}"'))
    engine = create_database_engine(TEST_DATABASE_URL)
    engine = engine.execution_options(schema_translate_map={None: schema})
    async with engine.begin() as connection:
        await connection.run_sync(Base.metadata.create_all)
    repo = Repository(create_session_factory(engine))
    try:
        yield repo
    finally:
        await engine.dispose()
        async with admin.begin() as connection:
            await connection.execute(text(f'DROP SCHEMA "{schema}" CASCADE'))
        await admin.dispose()


async def test_chat_handler_recovers_when_story_schema_is_absent():
    """Reproduce the pre-migration Story Studio lookup on an isolated chat-only schema."""
    schema = f"chat_only_{uuid4().hex}"
    admin = create_database_engine(TEST_DATABASE_URL)
    async with admin.begin() as connection:
        await connection.execute(text(f'CREATE SCHEMA "{schema}"'))
    engine = create_database_engine(TEST_DATABASE_URL).execution_options(
        schema_translate_map={None: schema}
    )
    chat_tables = [
        User.__table__, Conversation.__table__, Message.__table__, TelegramUpdateProcessing.__table__,
    ]
    async with engine.begin() as connection:
        await connection.run_sync(lambda sync: Base.metadata.create_all(sync, tables=chat_tables))

    message = SimpleNamespace(text="hii", chat_id=1234, reply_text=AsyncMock())
    update = SimpleNamespace(
        effective_user=SimpleNamespace(id=4321, username=None, first_name="Test"),
        effective_message=message,
        update_id=876543,
    )
    agent = SimpleNamespace(ainvoke=AsyncMock(return_value={
        "messages": [HumanMessage(content="hii"), AIMessage(content="Hi! How can I help?")],
    }))
    bot_data = {
        "settings": SimpleNamespace(max_message_length=4000),
        "session_factory": create_session_factory(engine),
        "request_queue": PerUserRequestQueue(),
        "story_worker": object(),
        "agent": agent,
    }
    context = SimpleNamespace(application=SimpleNamespace(bot_data=bot_data))

    try:
        await handle_text_message(update, context)
        assert agent.ainvoke.await_count == 1
        assert message.reply_text.await_count == 1
        assert message.reply_text.await_args.args[0] == "Hi! How can I help?"
        repo = Repository(bot_data["session_factory"])
        async with repo.sessions() as session:
            saved_messages = (await session.scalars(select(Message))).all()
            update_state = await session.get(TelegramUpdateProcessing, update.update_id)
        assert [(item.role, item.content) for item in saved_messages] == [
            ("user", "hii"), ("assistant", "Hi! How can I help?"),
        ]
        assert update_state.status == "completed"
    finally:
        await engine.dispose()
        async with admin.begin() as connection:
            await connection.execute(text(f'DROP SCHEMA "{schema}" CASCADE'))
        await admin.dispose()


async def test_user_conversation_messages_and_isolation(repository):
    first, created = await repository.get_or_create_active_conversation(101, "alice", "Alice")
    assert created
    resumed, created = await repository.get_or_create_active_conversation(101, "alice", "Alice")
    assert not created
    assert first.id == resumed.id
    assert await repository.save_user_message(first.id, "hello", 7001)
    assert not await repository.save_user_message(first.id, "hello", 7001)
    await repository.save_assistant_message(first.id, "hi", 7001)
    second, _ = await repository.get_or_create_active_conversation(202, "bob", "Bob")
    assert first.thread_id != second.thread_id
    async with repository.sessions() as session:
        users = (await session.scalars(select(User))).all()
        chats = (await session.scalars(select(Conversation))).all()
        messages = (await session.scalars(select(Message))).all()
    assert {u.telegram_user_id for u in users} == {101, 202}
    assert len(chats) == 2
    assert [(m.role, m.content) for m in messages] == [("user", "hello"), ("assistant", "hi")]


async def test_r2_media_object_metadata_is_user_scoped_and_idempotent(repository):
    story = (await repository.create_story_job(
        telegram_user_id=818, chat_id=1818, update_id=9818,
        original_request="synthetic media metadata test", topic="synthetic", genre="comedy", language="en",
    ))[0]
    kwargs = {
        "story_job_id": story.id, "telegram_user_id": 818, "media_kind": "narration_wav",
        "object_key": f"users/818/{story.id}/narration.wav", "checksum_sha256": "a" * 64,
        "file_size_bytes": 512, "duration_seconds": 12.5, "retention_days": 0,
    }
    assert await repository.begin_story_media_upload(**kwargs)
    assert await repository.begin_story_media_upload(**kwargs)
    saved = await repository.get_story_media_object(
        story_job_id=story.id, telegram_user_id=818, media_kind="narration_wav"
    )
    assert saved is not None and saved.status == "pending"
    assert saved.object_key == kwargs["object_key"]
    assert saved.checksum_sha256 == "a" * 64
    assert await repository.get_story_media_object(
        story_job_id=story.id, telegram_user_id=819, media_kind="narration_wav"
    ) is None
    assert await repository.complete_story_media_upload(
        story_job_id=story.id, telegram_user_id=818, media_kind="narration_wav",
        object_key=kwargs["object_key"], checksum_sha256="a" * 64,
    )
    complete = await repository.get_story_media_object(
        story_job_id=story.id, telegram_user_id=818, media_kind="narration_wav"
    )
    assert complete.status == "available"
    assert await repository.expired_story_media_objects() == []
    assert await repository.fully_rejected_video_ids_for_scene_cleanup(retention_days=1) == []


async def test_youtube_accounts_and_encrypted_credentials_are_isolated_by_telegram_user(repository):
    async with repository.sessions() as session, session.begin():
        session.add_all([
            YouTubeAccount(
                telegram_user_id=41001, channel_id="channel-a", channel_title="Channel A",
                encrypted_refresh_token="ciphertext-a", scopes="youtube.upload",
            ),
            YouTubeAccount(
                telegram_user_id=41002, channel_id="channel-b", channel_title="Channel B",
                encrypted_refresh_token="ciphertext-b", scopes="youtube.upload",
            ),
        ])

    account_a = await repository.get_youtube_account(41001)
    account_b = await repository.get_youtube_account(41002)
    assert (account_a.channel_id, account_a.encrypted_refresh_token) == ("channel-a", "ciphertext-a")
    assert (account_b.channel_id, account_b.encrypted_refresh_token) == ("channel-b", "ciphertext-b")
    assert account_a.telegram_user_id != account_b.telegram_user_id
    assert await repository.get_youtube_account(41003) is None


async def test_newchat_keeps_prior_conversation(repository):
    old, _ = await repository.get_or_create_active_conversation(303, None, "Casey")
    await repository.save_user_message(old.id, "old history", 8001)
    new = await repository.create_new_conversation(303, None, "Casey")
    assert new.thread_id != old.thread_id
    active, _ = await repository.get_or_create_active_conversation(303, None, "Casey")
    assert active.id == new.id
    async with repository.sessions() as session:
        conversations = (await session.scalars(select(Conversation).where(Conversation.user_id == new.user_id))).all()
        messages = (await session.scalars(select(Message).where(Message.conversation_id == old.id))).all()
    assert len(conversations) == 2
    assert sum(conversation.is_active for conversation in conversations) == 1
    assert messages[0].content == "old history"


async def test_failed_telegram_update_can_resume_and_completed_update_is_idempotent(repository):
    conversation, _ = await repository.get_or_create_active_conversation(404, "not-the-preferred-name", "Taylor")
    assert await repository.save_user_message(conversation.id, "Please call me Lee.", 9001)

    first = await repository.begin_or_resume_telegram_update(404, 9001, "Please call me Lee.")
    assert first.status == "processing"
    assert first.attempt_count == 1
    assert first.conversation.id == conversation.id

    await repository.mark_telegram_update_failed(9001)
    retry = await repository.begin_or_resume_telegram_update(404, 9001, "Please call me Lee.")
    assert retry.status == "processing"
    assert retry.attempt_count == 2

    await repository.save_assistant_message(conversation.id, "I’ll call you Lee.", 9001)
    duplicate = await repository.begin_or_resume_telegram_update(404, 9001, "Please call me Lee.")
    assert duplicate.status == "completed"
    assert duplicate.assistant_response == "I’ll call you Lee."

    async with repository.sessions() as session:
        state = await session.get(TelegramUpdateProcessing, 9001)
    assert state.status == "completed"
    assert state.attempt_count == 2


async def test_webhook_receipts_persist_deduplicate_concurrent_delivery_and_allow_retry(repository):
    receipts = WebhookReceipts(repository.sessions)
    update_id = 8_765_432_101

    assert await receipts.claim(update_id) == "claimed"
    concurrent_claims = await asyncio.gather(
        receipts.claim(update_id), receipts.claim(update_id), return_exceptions=True
    )
    assert all(isinstance(result, UpdateAlreadyProcessing) for result in concurrent_claims)

    # A failed handler leaves a durable retryable receipt; a successful retry
    # stays deduplicated even after a fresh repository/store wrapper is created.
    await receipts.finish(update_id, "failed")
    assert await WebhookReceipts(repository.sessions).claim(update_id) == "claimed"
    await receipts.finish(update_id, "completed")
    assert await WebhookReceipts(repository.sessions).claim(update_id) == "completed"


async def test_story_jobs_are_deduplicated_and_user_isolated(repository):
    first, created_first = await repository.create_story_job(
        telegram_user_id=701,
        chat_id=1701,
        update_id=9701,
        original_request="a fox comedy",
        topic="a fox",
        genre="comedy",
        language="en",
    )
    duplicate, created_duplicate = await repository.create_story_job(
        telegram_user_id=701,
        chat_id=1701,
        update_id=9701,
        original_request="a fox comedy",
        topic="a fox",
        genre="comedy",
        language="en",
    )
    second, created_second = await repository.create_story_job(
        telegram_user_id=702,
        chat_id=1702,
        update_id=9702,
        original_request="a moon adventure",
        topic="a moon",
        genre="adventure",
        language="en",
    )
    await repository.save_story_progress_message(first.id, 19701)
    await repository.save_story_progress_message(second.id, 19702)

    assert created_first and not created_duplicate and created_second
    assert first.id == duplicate.id
    assert first.telegram_user_id != second.telegram_user_id
    claimed = await repository.claim_story_job("test-worker", lease_seconds=60, max_attempts=3)
    assert claimed is not None
    assert claimed.telegram_user_id == 701
    assert claimed.checkpoint_thread_id != second.checkpoint_thread_id


async def test_story_audio_is_enqueued_once_after_story_delivery_and_claimed_durably(repository):
    story = (await repository.create_story_job(
        telegram_user_id=719,
        chat_id=1719,
        update_id=9719,
        original_request="a fox comedy",
        topic="a fox",
        genre="comedy",
        language="en",
    ))[0]
    delivery_token = uuid4()
    async with repository.sessions() as session, session.begin():
        await session.execute(
            update(StoryJob).where(StoryJob.id == story.id).values(
                status="completed", generated_story="The exact validated story.",
                emotion_analysis={"dominant_emotion": "joy"}, delivery_status="sending",
                delivery_token=delivery_token,
            )
        )

    assert await repository.finish_story_delivery(
        story.id, delivery_token, sent=True, enqueue_audio=True
    )
    assert not await repository.finish_story_delivery(
        story.id, delivery_token, sent=True, enqueue_audio=True
    )

    claims = await asyncio.gather(*(
        repository.claim_next_story_audio_generation(f"audio-worker-{i}", 300, 3)
        for i in range(2)
    ))
    claimed = [item for item in claims if item is not None]
    assert len(claimed) == 1
    work = claimed[0]
    assert work.story_text == "The exact validated story."
    assert work.genre == "comedy"

    # Expired generation lease is reclaimed after restart with a new fencing token.
    async with repository.sessions() as session, session.begin():
        await session.execute(
            update(StoryAudioAsset).where(StoryAudioAsset.id == work.audio_id).values(
                generation_lease_expires_at=text("now() - interval '1 second'")
            )
        )
    recovered = await repository.claim_next_story_audio_generation("audio-worker-restarted", 300, 3)
    assert recovered is not None
    assert recovered.audio_id == work.audio_id
    assert recovered.claim_token != work.claim_token
    assert recovered.generation_attempt_count == 2

    assert await repository.complete_story_audio_generation(
        recovered.audio_id, recovered.claim_token,
        path="/persistent/story.wav", duration_seconds=12.4, file_size_bytes=128,
        voice="Kore", model="gemini-3.8-flash-tts", style_metadata={"instruction": "warm"},
        checksum="a" * 64,
    )
    async with repository.sessions() as session:
        saved = await session.scalar(select(StoryAudioAsset).where(StoryAudioAsset.id == work.audio_id))
        assert saved.audio_path == "/persistent/story.wav"
        assert saved.audio_format == "wav"
        assert saved.mime_type == "audio/wav"
    audio_delivery = await repository.claim_next_story_audio_delivery("audio-delivery", 300, 3)
    assert audio_delivery is not None
    assert audio_delivery.audio_path == "/persistent/story.wav"
    assert await repository.fail_story_audio_delivery(
        audio_delivery.audio_id, audio_delivery.claim_token, max_attempts=3,
        retry_delay_seconds=1, error_code="telegram_audio_delivery_failed",
    ) == "pending"
    async with repository.sessions() as session, session.begin():
        await session.execute(
            update(StoryAudioAsset).where(StoryAudioAsset.id == work.audio_id).values(
                next_delivery_at=text("now() - interval '1 second'")
            )
        )
    retry = await repository.claim_next_story_audio_delivery("audio-delivery-retry", 300, 3)
    assert retry is not None
    assert retry.audio_path == audio_delivery.audio_path
    async with repository.sessions() as session:
        saved = await session.scalar(select(StoryAudioAsset).where(StoryAudioAsset.id == work.audio_id))
        assert saved.generation_attempt_count == 2
        assert saved.generation_status == "completed"


async def _new_story_job(repository, user_id: int, update_id: int):
    job = (await repository.create_story_job(
        telegram_user_id=user_id,
        chat_id=user_id + 1000,
        update_id=update_id,
        original_request="a story idea",
        topic="a story idea",
        genre="custom",
        language="en",
    ))[0]
    await repository.save_story_progress_message(job.id, update_id + 100000)
    return job


async def test_video_queue_is_durable_deduplicated_and_user_isolated(repository, caplog):
    story = await _new_story_job(repository, 901, 9901)
    enqueue_after = datetime(2000, 1, 1, tzinfo=timezone.utc)
    async with repository.sessions() as session, session.begin():
        await session.execute(update(StoryJob).where(StoryJob.id == story.id).values(
            status="completed", delivery_status="sent", generated_story="A final validated story.",
            estimated_duration_seconds=60, emotion_analysis={"dominant_emotion": "joy"},
        ))
        audio = StoryAudioAsset(
            story_job_id=story.id, generation_status="generating", generation_attempt_count=1,
            generation_claim_token=uuid4(),
        )
        session.add(audio)
        await session.flush()
        audio_id, audio_token = audio.id, audio.generation_claim_token

    assert await repository.complete_story_audio_generation(
        audio_id, audio_token, path="/persistent/audio/story.wav", duration_seconds=60.2,
        file_size_bytes=1024, voice="Kore", model="gemini-3.8-flash-tts",
        style_metadata={}, checksum="b" * 64, enqueue_video=True,
        video_enqueue_after=enqueue_after,
    )
    async with repository.sessions() as session:
        video = await session.scalar(select(StoryVideoJob).where(StoryVideoJob.story_job_id == story.id))
    assert video.status == "queued"
    assert video.audio_duration_seconds == 60.2
    assert video.audio_asset_id == audio_id
    assert video.audio_path == "/persistent/audio/story.wav"
    assert video.telegram_user_id == story.telegram_user_id
    assert video.chat_id == story.chat_id
    async with repository.sessions() as session, session.begin():
        await session.execute(delete(StoryVideoJob).where(StoryVideoJob.id == video.id))
    assert await repository.reconcile_missing_story_video_jobs(created_after=enqueue_after) == 1
    assert await repository.reconcile_missing_story_video_jobs(created_after=enqueue_after) == 0

    claims = await asyncio.gather(*(
        repository.claim_next_story_video(900, 3, created_after=enqueue_after) for _ in range(2)
    ))
    claimed = [item for item in claims if item is not None]
    assert len(claimed) == 1
    work = claimed[0]
    assert work.story_text == "A final validated story."
    assert work.chat_id == story.chat_id
    assert await repository.complete_story_video_generation(
        work.video_id, work.claim_token, output_path="/persistent/video/final.mp4",
        scene_plan={"scenes": []}, subtitle_mode="estimated_fallback",
    )
    # Keep delivery order: the MP4 waits until Telegram has accepted the WAV.
    assert await repository.claim_next_story_video_delivery(900, 3, created_after=enqueue_after) is None
    async with repository.sessions() as session:
        waiting = await session.get(StoryVideoJob, work.video_id)
    assert waiting.delivery_status == "pending" and waiting.error_code is None
    async with repository.sessions() as session, session.begin():
        await session.execute(update(StoryAudioAsset).where(StoryAudioAsset.id == audio_id).values(
            delivery_status="sent",
        ))
    delivery = await repository.claim_next_story_video_delivery(900, 3, created_after=enqueue_after)
    if delivery is None:
        blocked = [getattr(record, "mapping_error_code", None) for record in caplog.records
                   if record.getMessage() == "Story video delivery blocked by inconsistent association"]
        assert delivery is not None, f"delivery claim blocked: {blocked}"
    assert delivery.chat_id == story.chat_id
    assert await repository.complete_story_video_delivery(
        delivery.video_id, delivery.claim_token, telegram_file_id="safe-test-file-id"
    )


async def test_failed_video_recovery_is_explicit_bounded_and_keeps_delivery_pending(repository):
    story = await _new_story_job(repository, 905, 9905)
    cutoff = datetime(2000, 1, 1, tzinfo=timezone.utc)
    async with repository.sessions() as session, session.begin():
        await session.execute(update(StoryJob).where(StoryJob.id == story.id).values(
            status="completed", delivery_status="sent", generated_story="A complete validated story.",
            estimated_duration_seconds=60,
        ))
        audio = StoryAudioAsset(
            story_job_id=story.id, generation_status="completed", delivery_status="sent",
            audio_path="/persistent/audio/recovery.wav", duration_seconds=60,
            file_size_bytes=1024, generation_attempt_count=1,
        )
        session.add(audio)
        await session.flush()
        video = StoryVideoJob(
            story_job_id=story.id, audio_asset_id=audio.id, conversation_id=story.conversation_id,
            telegram_user_id=story.telegram_user_id, chat_id=story.chat_id,
            genre=story.genre, language=story.language, audio_path=audio.audio_path,
            audio_duration_seconds=60, status="failed", attempt_count=3,
            error_code="rendered_video_validation_failed", delivery_status="pending",
        )
        session.add(video)
        await session.flush()
        video_id, audio_id = video.id, audio.id

    recovered = await repository.claim_failed_story_video_for_recovery(
        video_id, expected_story_job_id=story.id, expected_audio_asset_id=audio_id,
        expected_error_code="rendered_video_validation_failed", lease_seconds=900,
        max_attempts=3, created_after=cutoff,
    )
    assert recovered is not None
    assert recovered.attempt_count == 4
    assert recovered.video_id == video_id and recovered.audio_asset_id == audio_id
    assert await repository.claim_failed_story_video_for_recovery(
        video_id, expected_story_job_id=story.id, expected_audio_asset_id=audio_id,
        expected_error_code="rendered_video_validation_failed", lease_seconds=900,
        max_attempts=3, created_after=cutoff,
    ) is None
    assert await repository.complete_story_video_generation(
        video_id, recovered.claim_token, output_path="/persistent/video/recovered.mp4",
        scene_plan={"scenes": []}, subtitle_mode="disabled",
    )
    async with repository.sessions() as session:
        saved = await session.get(StoryVideoJob, video_id)
    assert saved.status == "completed"
    assert saved.attempt_count == 4
    assert saved.delivery_status == "pending"
    assert saved.output_path == "/persistent/video/recovered.mp4"


async def test_missing_video_table_does_not_rollback_completed_wav(repository):
    story = await _new_story_job(repository, 902, 9902)
    async with repository.sessions() as session, session.begin():
        await session.execute(update(StoryJob).where(StoryJob.id == story.id).values(
            status="completed", delivery_status="sent", generated_story="Validated story.",
        ))
        audio = StoryAudioAsset(story_job_id=story.id, generation_status="generating",
                                generation_attempt_count=1, generation_claim_token=uuid4())
        session.add(audio)
        await session.flush()
        audio_id, token = audio.id, audio.generation_claim_token
    engine = repository.sessions.kw["bind"]
    schema = engine.get_execution_options()["schema_translate_map"][None]
    async with engine.begin() as connection:
        await connection.exec_driver_sql(f'DROP TABLE "{schema}".story_video_jobs CASCADE')

    assert await repository.complete_story_audio_generation(
        audio_id, token, path="/persistent/audio/story.wav", duration_seconds=45,
        file_size_bytes=512, voice="Kore", model="gemini-3.8-flash-tts",
        style_metadata={}, checksum="c" * 64, enqueue_video=True,
        video_enqueue_after=datetime(2000, 1, 1, tzinfo=timezone.utc),
    )
    async with repository.sessions() as session:
        saved = await session.get(StoryAudioAsset, audio_id)
    assert saved.generation_status == "completed"
    assert saved.audio_path == "/persistent/audio/story.wav"


async def test_video_reconciliation_skips_pre_activation_story(repository):
    cutoff = datetime(2026, 12, 17, 11, 50, tzinfo=timezone.utc)
    story = await _new_story_job(repository, 903, 9903)
    async with repository.sessions() as session, session.begin():
        await session.execute(update(StoryJob).where(StoryJob.id == story.id).values(
            status="completed", delivery_status="sent", generated_story="An old completed story.",
            created_at=datetime(2026, 12, 16, 10, 0, tzinfo=timezone.utc),
        ))
        session.add(StoryAudioAsset(
            story_job_id=story.id, generation_status="completed", delivery_status="sent",
            audio_path="/persistent/audio/old-story.wav", duration_seconds=60,
            generation_attempt_count=1,
        ))

    assert await repository.reconcile_missing_story_video_jobs(created_after=cutoff) == 0
    async with repository.sessions() as session:
        assert await session.scalar(select(StoryVideoJob).where(
            StoryVideoJob.story_job_id == story.id
        )) is None


async def test_pre_activation_pending_and_completed_video_jobs_are_never_claimed(repository):
    cutoff = datetime(2026, 12, 17, 11, 50, tzinfo=timezone.utc)
    story = await _new_story_job(repository, 904, 9904)
    async with repository.sessions() as session, session.begin():
        await session.execute(update(StoryJob).where(StoryJob.id == story.id).values(
            status="completed", delivery_status="sent", generated_story="Old story.",
            created_at=datetime(2026, 12, 16, 10, 0, tzinfo=timezone.utc),
        ))
        audio = StoryAudioAsset(
            story_job_id=story.id, generation_status="completed", delivery_status="sent",
            audio_path="/persistent/audio/old-story.wav", duration_seconds=60,
            generation_attempt_count=1,
        )
        session.add(audio)
        await session.flush()
        session.add(StoryVideoJob(
            story_job_id=story.id, audio_asset_id=audio.id, conversation_id=story.conversation_id,
            telegram_user_id=story.telegram_user_id, chat_id=story.chat_id, genre=story.genre,
            language=story.language, story_duration_seconds=60, audio_duration_seconds=60,
            audio_path=audio.audio_path, status="queued", delivery_status="pending",
        ))

    assert await repository.claim_next_story_video(900, 3, created_after=cutoff) is None
    assert await repository.claim_next_story_video_delivery(900, 3, created_after=cutoff) is None
    assert await repository.reconcile_missing_story_video_jobs(created_after=cutoff) == 0


async def test_already_sent_video_is_never_claimed_for_a_second_delivery(repository):
    cutoff = datetime(2000, 1, 1, tzinfo=timezone.utc)
    story = await _new_story_job(repository, 905, 9905)
    async with repository.sessions() as session, session.begin():
        await session.execute(update(StoryJob).where(StoryJob.id == story.id).values(
            status="completed", delivery_status="sent", generated_story="Delivered story.",
        ))
        audio = StoryAudioAsset(
            story_job_id=story.id, generation_status="completed", delivery_status="sent",
            audio_path="/persistent/audio/delivered.wav", duration_seconds=60,
            generation_attempt_count=1,
        )
        session.add(audio)
        await session.flush()
        session.add(StoryVideoJob(
            story_job_id=story.id, audio_asset_id=audio.id, conversation_id=story.conversation_id,
            telegram_user_id=story.telegram_user_id, chat_id=story.chat_id, genre=story.genre,
            language=story.language, story_duration_seconds=60, audio_duration_seconds=60,
            audio_path=audio.audio_path, output_path="/persistent/video/sent.mp4",
            status="completed", delivery_status="sent", delivery_attempt_count=1,
        ))

    assert await repository.claim_next_story_video_delivery(900, 3, created_after=cutoff) is None


async def test_mismatched_story_audio_video_job_is_failed_without_claim(repository):
    cutoff = datetime(2000, 1, 1, tzinfo=timezone.utc)
    story = await _new_story_job(repository, 906, 9906)
    other_story = await _new_story_job(repository, 907, 9907)
    async with repository.sessions() as session, session.begin():
        await session.execute(update(StoryJob).where(StoryJob.id.in_([story.id, other_story.id])).values(
            status="completed", delivery_status="sent", generated_story="Validated story.",
            estimated_duration_seconds=60,
        ))
        audio = StoryAudioAsset(
            story_job_id=story.id, generation_status="completed", delivery_status="sent",
            audio_path="/persistent/audio/one.wav", duration_seconds=60, generation_attempt_count=1,
        )
        wrong_audio = StoryAudioAsset(
            story_job_id=other_story.id, generation_status="completed", delivery_status="sent",
            audio_path="/persistent/audio/two.wav", duration_seconds=60, generation_attempt_count=1,
        )
        session.add_all([audio, wrong_audio])
        await session.flush()
        video = StoryVideoJob(
            story_job_id=story.id, audio_asset_id=wrong_audio.id,
            conversation_id=story.conversation_id, telegram_user_id=story.telegram_user_id,
            chat_id=story.chat_id, genre=story.genre, language=story.language,
            story_duration_seconds=60, audio_duration_seconds=60,
            audio_path=wrong_audio.audio_path, status="queued", delivery_status="pending",
        )
        session.add(video)
        await session.flush()
        video_id = video.id

    assert await repository.claim_next_story_video(900, 3, created_after=cutoff) is None
    async with repository.sessions() as session:
        failed = await session.get(StoryVideoJob, video_id)
    assert failed.status == "failed"
    assert failed.error_code == "story_audio_association_mismatch"


async def test_story_job_waits_until_queued_confirmation_is_persisted(repository):
    job = (await repository.create_story_job(
        telegram_user_id=799,
        chat_id=1799,
        update_id=9799,
        original_request="a story idea",
        topic="a story idea",
        genre="custom",
        language="en",
    ))[0]

    assert await repository.claim_story_job("worker-before-ack", 60, 3) is None
    await repository.save_story_progress_message(job.id, 19799)
    assert (await repository.claim_story_job("worker-after-ack", 60, 3)).id == job.id


async def test_cancellation_selects_latest_active_and_is_user_scoped(repository):
    active = await _new_story_job(repository, 801, 9801)
    completed = await _new_story_job(repository, 801, 9802)
    async with repository.sessions() as session, session.begin():
        await session.execute(
            update(StoryJob).where(StoryJob.id == completed.id).values(
                status="completed", created_at=text("now() + interval '1 second'")
            )
        )

    selected = await repository.latest_active_story_job(801)
    assert selected.id == active.id
    assert await repository.request_story_cancellation(active.id, 802) is None
    assert await repository.request_story_cancellation(active.id, 801) == "cancelled"
    assert (await repository.get_story_job_by_id(active.id)).status == "cancelled"


async def test_story_studio_stage_transition_is_atomic_per_user(repository):
    await repository.set_story_studio_session(861, 1861, "idea", genre="mystery")
    await repository.set_story_studio_session(862, 1862, "idea", genre="comedy")
    same_user_results = await asyncio.gather(
        repository.advance_story_studio_session(
            861, 1861, expected_stage="idea", stage="instructions", genre="mystery", idea="first idea"
        ),
        repository.advance_story_studio_session(
            861, 1861, expected_stage="idea", stage="instructions", genre="mystery", idea="second idea"
        ),
    )
    separate_user_result = await repository.advance_story_studio_session(
        862, 1862, expected_stage="idea", stage="instructions", genre="comedy", idea="independent idea"
    )
    assert sorted(same_user_results) == [False, True]
    assert separate_user_result is True
    first = await repository.get_story_studio_session(861)
    second = await repository.get_story_studio_session(862)
    assert first.idea in {"first idea", "second idea"}
    assert second.idea == "independent idea"


async def test_running_cancellation_transitions_to_cancelled_after_failure(repository):
    job = await _new_story_job(repository, 811, 9811)
    claimed = await repository.claim_story_job("worker-a", 60, 3)
    assert claimed.id == job.id
    token = claimed.claim_token
    assert await repository.request_story_cancellation(job.id, 811) == "running"
    status = await repository.fail_or_retry_story_job(
        job.id, "worker-a", token, 3, "ProviderTimeout"
    )
    assert status == "cancelled"
    current = await repository.get_story_job_by_id(job.id)
    assert current.cancel_requested is True
    assert current.claim_token is None


async def test_shutdown_releases_or_finalizes_jobs_without_unclaimable_queue(repository):
    final = await _new_story_job(repository, 821, 9821)
    await repository.claim_story_job("worker-final", 60, 1)
    await repository.release_story_claims("worker-final", 1)
    assert (await repository.get_story_job_by_id(final.id)).status == "failed"
    assert await repository.claim_story_job("worker-next", 60, 1) is None

    cancelled = await _new_story_job(repository, 822, 9822)
    claimed = await repository.claim_story_job("worker-cancel", 60, 3)
    assert claimed.id == cancelled.id
    await repository.request_story_cancellation(cancelled.id, 822)
    await repository.release_story_claims("worker-cancel", 3)
    saved = await repository.get_story_job_by_id(cancelled.id)
    assert saved.status == "cancelled"
    assert saved.claim_token is None


async def test_expired_cancelled_lease_is_cancelled_and_attempt_can_be_fenced(repository):
    cancelled = await _new_story_job(repository, 831, 9831)
    first = await repository.claim_story_job("old-worker", 60, 3)
    assert first.id == cancelled.id
    await repository.request_story_cancellation(cancelled.id, 831)
    async with repository.sessions() as session, session.begin():
        await session.execute(
            update(StoryJob).where(StoryJob.id == cancelled.id).values(
                lease_expires_at=text("now() - interval '1 second'")
            )
        )
    assert await repository.fail_expired_story_jobs_at_attempt_limit(3) == 1
    assert (await repository.get_story_job_by_id(cancelled.id)).status == "cancelled"

    job = await _new_story_job(repository, 832, 9832)
    old = await repository.claim_story_job("old-worker", 60, 3)
    assert old.id == job.id
    async with repository.sessions() as session, session.begin():
        await session.execute(
            update(StoryJob).where(StoryJob.id == job.id).values(
                lease_expires_at=text("now() - interval '1 second'")
            )
        )
    new = await repository.claim_story_job("new-worker", 60, 3)
    assert new.id == job.id
    assert new.claim_token != old.claim_token
    assert new.checkpoint_thread_id != old.checkpoint_thread_id
    assert not await repository.heartbeat_story_job(job.id, "old-worker", old.claim_token, 60)
    assert not await repository.complete_story_job(
        job.id, "old-worker", old.claim_token, story="stale", duration_seconds=130, emotion_analysis={}
    )
    assert await repository.fail_or_retry_story_job(
        job.id, "old-worker", old.claim_token, 3, "stale"
    ) is None
    assert await repository.complete_story_job(
        job.id, "new-worker", new.claim_token, story="fresh", duration_seconds=130, emotion_analysis={}
    )
    assert (await repository.get_story_job_by_id(job.id)).generated_story == "fresh"


async def test_concurrent_job_claims_are_distinct(repository):
    first = await _new_story_job(repository, 841, 9841)
    second = await _new_story_job(repository, 842, 9842)
    claimed = await asyncio.gather(
        repository.claim_story_job("worker-one", 60, 3),
        repository.claim_story_job("worker-two", 60, 3),
    )
    assert {item.id for item in claimed} == {first.id, second.id}


@pytest.mark.parametrize("confirmed_chunks", [0, 1])
async def test_stale_delivery_is_failed_once_and_story_remains_retrievable(repository, confirmed_chunks):
    job = await _new_story_job(repository, 851 + confirmed_chunks, 9851 + confirmed_chunks)
    claim = await repository.claim_story_job("story-worker", 60, 3)
    assert await repository.complete_story_job(
        job.id,
        "story-worker",
        claim.claim_token,
        story="saved story",
        duration_seconds=130,
        emotion_analysis={"dominant_emotion": "joy"},
    )
    delivery = await repository.claim_story_delivery(job.id, 60, 3)
    assert delivery is not None
    if confirmed_chunks:
        assert await repository.record_story_delivery_chunk(
            job.id, delivery.delivery_token, 1, 60
        )
    async with repository.sessions() as session, session.begin():
        await session.execute(
            update(StoryJob).where(StoryJob.id == job.id).values(
                delivery_lease_expires_at=text("now() - interval '1 second'")
            )
        )

    assert await repository.recover_stale_story_deliveries() == 1
    recovered = await repository.latest_completed_story_job(job.telegram_user_id)
    assert recovered.id == job.id
    assert await repository.latest_completed_story_job(job.telegram_user_id + 1) is None
    assert recovered.chat_id == job.telegram_user_id + 1000
    assert recovered.generated_story == "saved story"
    assert recovered.delivery_status == "failed"
    assert recovered.delivered_chunk_count == confirmed_chunks
    assert not await repository.heartbeat_story_delivery(
        job.id, delivery.delivery_token, 60
    )
    assert not await repository.record_story_delivery_chunk(
        job.id, delivery.delivery_token, confirmed_chunks + 1, 60
    )
    assert not await repository.finish_story_delivery(
        job.id, delivery.delivery_token, sent=True
    )
    notice = await repository.claim_story_delivery_failure_notice()
    assert notice.id == job.id
    assert await repository.claim_story_delivery_failure_notice() is None
