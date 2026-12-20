from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from uuid import UUID, uuid4

import pytest

from telegram_ai_agent.database.repository import Repository
from telegram_ai_agent.youtube_recovery import (
    APPLICATION_DATABASE,
    RECOVERY_VIDEO_IDS,
    validate_recovery_target,
)
from telegram_ai_agent.database.repository import YOUTUBE_RECOVERY_VIDEO_IDS


class Result:
    def __init__(self, pair=None, rowcount=1):
        self.pair = pair
        self.rowcount = rowcount

    def first(self):
        return self.pair


class Session:
    def __init__(self, pair, existing=None, *, insert_count=1):
        self.pair = pair
        self.existing = existing
        self.insert_count = insert_count
        self.inserted = []

    async def __aenter__(self):
        return self

    async def __aexit__(self, *_args):
        return False

    def begin(self):
        return self

    async def execute(self, statement):
        if getattr(getattr(statement, "table", None), "name", None) == "story_video_youtube_approvals":
            self.inserted.append(statement)
            return Result(rowcount=self.insert_count)
        return Result(pair=self.pair)

    async def scalar(self, _statement):
        return self.existing


def valid_pair(path: Path, video_id: str | None = None):
    video_id = UUID(video_id or RECOVERY_VIDEO_IDS[0])
    story_id, audio_id = uuid4(), uuid4()
    story = SimpleNamespace(
        id=story_id, status="completed", delivery_status="sent", generated_story="A complete story.",
        telegram_user_id=7, chat_id=70, conversation_id=None, genre="adventure", language="English",
    )
    audio = SimpleNamespace(
        id=audio_id, story_job_id=story_id, generation_status="completed", delivery_status="sent",
        audio_path="C:/audio/story.wav",
    )
    video = SimpleNamespace(
        id=video_id, story_job_id=story_id, audio_asset_id=audio_id, status="completed",
        delivery_status="sent", delivered_at=object(), telegram_user_id=7, chat_id=70,
        conversation_id=None, genre="adventure", language="English", audio_path=audio.audio_path,
        output_path=str(path),
    )
    return video, story, audio


@pytest.mark.asyncio
@pytest.mark.parametrize("video_id", RECOVERY_VIDEO_IDS)
async def test_exact_recovery_inserts_only_allowlisted_video_and_is_idempotent(tmp_path, video_id):
    mp4 = tmp_path / "already-delivered.mp4"
    mp4.write_bytes(b"verified existing MP4")
    session = Session(valid_pair(mp4, video_id))
    repository = Repository.__new__(Repository)
    repository.sessions = lambda: session

    assert await repository.recover_exact_youtube_approval(video_id) == "created"
    assert len(session.inserted) == 1
    statement = session.inserted[0]
    inserted_values = statement.compile().params
    assert inserted_values["video_job_id"] == UUID(video_id)
    assert inserted_values["status"] == "awaiting_consent"
    assert inserted_values["telegram_user_id"] == 7
    assert inserted_values["chat_id"] == 70
    assert inserted_values["mp4_path"] == str(mp4)

    existing = SimpleNamespace(telegram_user_id=7, chat_id=70, mp4_path=str(mp4))
    session = Session(valid_pair(mp4, video_id), existing=existing)
    repository.sessions = lambda: session
    assert await repository.recover_exact_youtube_approval(video_id) == "already_exists"
    assert session.inserted == []


@pytest.mark.asyncio
async def test_exact_recovery_refuses_delivery_or_association_mismatch(tmp_path):
    mp4 = tmp_path / "wrong.mp4"
    mp4.write_bytes(b"bytes")
    video_id = RECOVERY_VIDEO_IDS[0]
    video, story, audio = valid_pair(mp4, video_id)
    video.telegram_user_id = 99
    session = Session((video, story, audio))
    repository = Repository.__new__(Repository)
    repository.sessions = lambda: session

    with pytest.raises(ValueError, match="association_invalid"):
        await repository.recover_exact_youtube_approval(video_id)
    assert session.inserted == []


@pytest.mark.asyncio
async def test_exact_recovery_refuses_missing_mp4_and_mismatched_existing_record(tmp_path):
    absent = tmp_path / "absent.mp4"
    video_id = RECOVERY_VIDEO_IDS[0]
    session = Session(valid_pair(absent, video_id))
    repository = Repository.__new__(Repository)
    repository.sessions = lambda: session
    with pytest.raises(ValueError, match="mp4_unavailable"):
        await repository.recover_exact_youtube_approval(video_id)

    mp4 = tmp_path / "existing.mp4"
    mp4.write_bytes(b"bytes")
    existing = SimpleNamespace(telegram_user_id=8, chat_id=80, mp4_path=str(mp4))
    session = Session(valid_pair(mp4, video_id), existing=existing)
    repository.sessions = lambda: session
    with pytest.raises(ValueError, match="existing_approval_mismatch"):
        await repository.recover_exact_youtube_approval(video_id)


def test_recovery_cli_is_hard_scoped_to_one_video_and_application_database():
    assert set(RECOVERY_VIDEO_IDS) == {str(video_id) for video_id in YOUTUBE_RECOVERY_VIDEO_IDS}
    for video_id in RECOVERY_VIDEO_IDS:
        validate_recovery_target(video_id, f"postgresql+asyncpg://localhost/{APPLICATION_DATABASE}")
    with pytest.raises(ValueError, match="restricted"):
        validate_recovery_target(str(uuid4()), f"postgresql+asyncpg://localhost/{APPLICATION_DATABASE}")
    with pytest.raises(ValueError, match="application database"):
        validate_recovery_target(RECOVERY_VIDEO_IDS[0], "postgresql+asyncpg://localhost/telegram_ai_agent_test")


@pytest.mark.asyncio
async def test_unauthorized_video_is_rejected_before_any_database_session():
    class NoDatabase:
        def __call__(self):
            raise AssertionError("Unauthorized IDs must be rejected before opening a DB session")

    repository = Repository.__new__(Repository)
    repository.sessions = NoDatabase()
    with pytest.raises(ValueError, match="not_authorized"):
        await repository.recover_exact_youtube_approval(str(uuid4()))


@pytest.mark.asyncio
async def test_prompt_rearm_requires_an_unavailable_matching_approval(tmp_path):
    video_id = RECOVERY_VIDEO_IDS[0]
    mp4 = tmp_path / "delivered.mp4"
    mp4.write_bytes(b"bytes")
    approval = SimpleNamespace(
        telegram_user_id=7, chat_id=70, mp4_path=str(mp4), status="unavailable",
        prompt_message_id=None, error_code="youtube_consent_prompt_failed", prompt_attempt_count=1,
        prompt_claim_token=uuid4(), prompt_lease_expires_at=object(), next_prompt_at=object(),
    )
    session = Session(valid_pair(mp4, video_id), existing=approval)
    repository = Repository.__new__(Repository)
    repository.sessions = lambda: session
    assert await repository.rearm_exact_youtube_consent_prompt(video_id) == "rearmed"
    assert approval.status == "awaiting_consent"
    assert approval.prompt_attempt_count == 0
    assert approval.prompt_claim_token is None
    assert approval.error_code is None

    approval.status = "uploaded"
    with pytest.raises(ValueError, match="not_rearmable"):
        await repository.rearm_exact_youtube_consent_prompt(video_id)
