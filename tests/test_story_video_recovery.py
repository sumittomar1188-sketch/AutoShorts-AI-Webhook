from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from uuid import uuid4

import pytest
from sqlalchemy.dialects import postgresql

from telegram_ai_agent.database.repository import Repository


class _Result:
    def __init__(self, pair):
        self.pair = pair

    def first(self):
        return self.pair


class _Session:
    def __init__(self, pair):
        self.pair = pair
        self.statement = None

    async def __aenter__(self):
        return self

    async def __aexit__(self, *_args):
        return None

    def begin(self):
        return self

    async def execute(self, statement):
        self.statement = statement
        return _Result(self.pair)


def _recovery_fixture():
    story_id, audio_id, video_id, conversation_id = uuid4(), uuid4(), uuid4(), uuid4()
    story = SimpleNamespace(
        id=story_id, created_at=datetime.now(timezone.utc), status="completed",
        delivery_status="sent", generated_story="A complete validated story.",
        telegram_user_id=42, chat_id=99, conversation_id=conversation_id,
        genre="comedy", language="en", emotion_analysis={}, estimated_duration_seconds=60,
    )
    audio = SimpleNamespace(
        id=audio_id, story_job_id=story_id, generation_status="completed", delivery_status="sent",
        audio_path="C:/audio/story.wav", status_message_id=None,
    )
    video = SimpleNamespace(
        id=video_id, story_job_id=story_id, audio_asset_id=audio_id,
        status="failed", attempt_count=3, error_code="rendered_video_validation_failed",
        output_path=None, delivery_status="pending", delivery_attempt_count=0,
        telegram_file_id=None, audio_path=audio.audio_path,
        telegram_user_id=42, chat_id=99, conversation_id=conversation_id,
        genre="comedy", language="en", story_duration_seconds=60,
        claim_token=None, lease_expires_at=None, next_attempt_at=None,
    )
    return video, story, audio


@pytest.mark.asyncio
async def test_video_recovery_claim_is_explicit_scoped_bounded_and_preserves_attempt_history():
    video, story, audio = _recovery_fixture()
    session = _Session((video, story, audio))
    repository = Repository(lambda: session)
    cutoff = story.created_at - timedelta(days=1)

    work = await repository.claim_failed_story_video_for_recovery(
        video.id, expected_story_job_id=story.id, expected_audio_asset_id=audio.id,
        expected_error_code=video.error_code, lease_seconds=900, max_attempts=3,
        created_after=cutoff,
    )

    assert work.video_id == video.id and work.story_job_id == story.id and work.audio_asset_id == audio.id
    assert video.status == "running" and video.attempt_count == 4
    assert video.error_code == "rendered_video_validation_failed"
    assert video.claim_token == work.claim_token and video.lease_expires_at is not None
    sql = str(session.statement.compile(dialect=postgresql.dialect()))
    assert "SKIP LOCKED" in sql and "story_jobs.created_at" in sql


@pytest.mark.asyncio
async def test_video_recovery_refuses_cutoff_mismatch_and_nonrecoverable_error():
    video, story, audio = _recovery_fixture()
    session = _Session(None)
    repository = Repository(lambda: session)
    common = dict(
        expected_story_job_id=story.id, expected_audio_asset_id=audio.id,
        lease_seconds=900, max_attempts=3, created_after=story.created_at + timedelta(seconds=1),
    )

    assert await repository.claim_failed_story_video_for_recovery(
        video.id, expected_error_code=video.error_code, **common,
    ) is None
    assert await repository.claim_failed_story_video_for_recovery(
        video.id, expected_error_code="permanent_authentication_error", **common,
    ) is None
    assert await repository.claim_failed_story_video_for_recovery(
        video.id, expected_error_code=video.error_code, **common,
    ) is None
    assert video.status == "failed" and video.attempt_count == 3
