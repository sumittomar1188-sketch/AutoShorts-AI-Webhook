from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import logging
from time import perf_counter
from uuid import UUID, uuid4

from sqlalchemy import and_, case, delete, or_, select, text, update
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.exc import InterfaceError, OperationalError
from sqlalchemy.ext.asyncio import async_sessionmaker
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

from telegram_ai_agent.database.models import (
    Conversation,
    Message,
    StoryAudioAsset,
    StoryJob,
    StoryVideoJob,
    StoryVideoYouTubeApproval,
    StoryVideoYouTubePublication,
    StoryMediaObject,
    YouTubeAccount,
    StoryStudioSession,
    TelegramUpdateProcessing,
    User,
)
from telegram_ai_agent.observability import log_context, safe_database_error_fields
from telegram_ai_agent.database.schema_diagnostics import safe_story_schema_diagnostic

logger = logging.getLogger(__name__)
YOUTUBE_PUBLICATION_MAX_RECOVERY_ATTEMPTS = 6

YOUTUBE_RECOVERY_VIDEO_IDS = frozenset({
    UUID("f729b9ed-2632-4499-b296-4607db9a997e"),
    UUID("a4e4c1d9-f02c-4c1c-b244-e1444459fff4"),
})
YOUTUBE_MANUAL_RETRY_ERROR_CODES = frozenset({
    "youtube_oauth_timeout", "youtube_oauth_connection_failed", "youtube_oauth_provider_unavailable",
    "youtube_channel_check_timeout", "youtube_channel_check_failed", "youtube_channel_check_unavailable",
    "youtube_token_refresh_timeout", "youtube_token_refresh_failed", "youtube_token_refresh_unavailable",
    "youtube_upload_initialize_timeout", "youtube_upload_initialize_failed",
    "youtube_upload_initialize_provider_unavailable", "youtube_upload_provider_unavailable",
    "youtube_upload_resume_provider_unavailable",
    "youtube_upload_file_read_failed", "youtube_upload_timeout", "youtube_upload_connection_failed",
    "youtube_upload_incomplete", "youtube_upload_resume_timeout", "youtube_upload_resume_failed",
    "youtube_upload_internal_error", "youtube_upload_interrupted_at_attempt_limit",
})


@dataclass(frozen=True)
class TelegramUpdateWork:
    status: str
    conversation: Conversation | None = None
    assistant_response: str | None = None
    attempt_count: int = 0


@dataclass(frozen=True)
class StoryAudioWorkItem:
    audio_id: UUID
    story_job_id: UUID
    claim_token: UUID
    chat_id: int
    story_text: str
    genre: str
    emotion_analysis: dict | None
    telegram_user_id: int = 0
    generation_attempt_count: int = 0
    delivery_attempt_count: int = 0
    audio_path: str | None = None
    telegram_file_id: str | None = None
    status_message_id: int | None = None


@dataclass(frozen=True)
class StoryAudioNotice:
    audio_id: UUID
    chat_id: int
    generation_status: str
    delivery_status: str


@dataclass(frozen=True)
class StoryVideoWorkItem:
    video_id: UUID
    story_job_id: UUID
    audio_asset_id: UUID
    claim_token: UUID
    telegram_user_id: int
    chat_id: int
    conversation_id: UUID | None
    story_text: str
    genre: str
    language: str
    emotion_analysis: dict | None
    audio_path: str
    story_duration_seconds: int | None
    attempt_count: int = 0
    delivery_attempt_count: int = 0
    status_message_id: int | None = None
    output_path: str | None = None
    telegram_file_id: str | None = None


@dataclass(frozen=True)
class YouTubeConsentWorkItem:
    approval_id: UUID
    video_job_id: UUID
    telegram_user_id: int
    chat_id: int
    prompt_claim_token: UUID
    prompt_attempt_count: int


@dataclass(frozen=True)
class YouTubeUploadWorkItem:
    approval_id: UUID
    video_job_id: UUID
    telegram_user_id: int
    chat_id: int
    mp4_path: str
    upload_claim_token: UUID
    upload_attempt_count: int
    encrypted_refresh_token: str
    channel_id: str
    resumable_session_encrypted: str | None = None
    story_topic: str = "Story"
    genre: str = "story"
    language: str = "English"
    metadata_json: dict | None = None
    made_for_kids: bool = False
    privacy_status: str | None = None


@dataclass(frozen=True)
class YouTubePublicationWorkItem:
    publication_id: UUID
    approval_id: UUID
    video_job_id: UUID
    telegram_user_id: int
    chat_id: int
    claim_token: UUID
    publishing_format: str
    story_text: str
    topic: str
    genre: str
    language: str
    audio_path: str
    audio_duration_seconds: float
    scene_plan: dict
    video_root: str
    output_path: str | None = None
    metadata_json: dict | None = None


@dataclass(frozen=True)
class YouTubeOAuthContext:
    approval_id: UUID
    video_job_id: UUID
    telegram_user_id: int
    chat_id: int
    mp4_path: str


@dataclass(frozen=True)
class StoryMediaObjectInfo:
    story_job_id: UUID
    telegram_user_id: int
    media_kind: str
    object_key: str
    checksum_sha256: str
    file_size_bytes: int
    duration_seconds: float
    status: str
    metadata_json: dict | None = None
    id: UUID | None = None


def story_video_association_error(video: StoryVideoJob, story: StoryJob,
                                 audio: StoryAudioAsset | None) -> str | None:
    """Return a safe reason when a video row is not bound to its exact story/WAV/chat."""
    if audio is None:
        return "associated_audio_asset_missing"
    if video.story_job_id != story.id or audio.story_job_id != story.id:
        return "story_audio_association_mismatch"
    if not story.generated_story or not story.generated_story.strip():
        return "validated_story_text_missing"
    if audio.generation_status != "completed" or not audio.audio_path:
        return "completed_wav_missing"
    if video.audio_asset_id != audio.id or video.audio_path != audio.audio_path:
        return "video_wav_association_mismatch"
    if (video.telegram_user_id != story.telegram_user_id or video.chat_id != story.chat_id
            or video.conversation_id != story.conversation_id):
        return "video_chat_association_mismatch"
    if video.genre != story.genre or video.language != story.language:
        return "video_story_metadata_mismatch"
    return None


class Repository:
    def __init__(self, sessions: async_sessionmaker):
        self.sessions = sessions

    async def begin_story_media_upload(
        self, *, story_job_id: UUID, telegram_user_id: int, media_kind: str, object_key: str,
        checksum_sha256: str, file_size_bytes: int, duration_seconds: float, retention_days: int = 0,
        metadata_json: dict | None = None,
    ) -> bool:
        """Persist an idempotent pending marker before a deterministic R2 PUT."""
        if media_kind not in {"narration_wav", "final_video_mp4"}:
            raise ValueError("unsupported_story_media_kind")
        if retention_days < 0:
            raise ValueError("invalid_media_retention")
        expires_at = (datetime.now(timezone.utc) + timedelta(days=retention_days)
                      if retention_days else None)
        async with self.sessions() as session, session.begin():
            story = await session.get(StoryJob, story_job_id)
            if story is None or story.telegram_user_id != telegram_user_id:
                return False
            row = (await session.execute(
                select(StoryMediaObject).where(
                    StoryMediaObject.story_job_id == story_job_id,
                    StoryMediaObject.media_kind == media_kind,
                ).with_for_update()
            )).scalar_one_or_none()
            if row is None:
                row = StoryMediaObject(
                    story_job_id=story_job_id, telegram_user_id=telegram_user_id,
                    media_kind=media_kind, object_key=object_key, checksum_sha256=checksum_sha256,
                    file_size_bytes=file_size_bytes, duration_seconds=duration_seconds,
                    metadata_json=metadata_json, status="pending", expires_at=expires_at,
                )
                session.add(row)
                return True
            if (row.telegram_user_id != telegram_user_id or row.object_key != object_key
                    or row.checksum_sha256 != checksum_sha256 or row.file_size_bytes != file_size_bytes
                    or (row.metadata_json is not None and row.metadata_json != metadata_json)):
                return False
            row.duration_seconds = duration_seconds
            row.metadata_json = metadata_json
            row.expires_at = expires_at
            return True

    async def complete_story_media_upload(
        self, *, story_job_id: UUID, telegram_user_id: int, media_kind: str,
        object_key: str, checksum_sha256: str,
    ) -> bool:
        async with self.sessions() as session, session.begin():
            result = await session.execute(
                update(StoryMediaObject)
                .where(StoryMediaObject.story_job_id == story_job_id,
                       StoryMediaObject.telegram_user_id == telegram_user_id,
                       StoryMediaObject.media_kind == media_kind,
                       StoryMediaObject.object_key == object_key,
                       StoryMediaObject.checksum_sha256 == checksum_sha256)
                .values(status="available", updated_at=text("now()"))
            )
            return result.rowcount == 1

    async def get_story_media_object(
        self, *, story_job_id: UUID, telegram_user_id: int, media_kind: str,
    ) -> StoryMediaObjectInfo | None:
        async with self.sessions() as session:
            row = (await session.execute(
                select(StoryMediaObject).where(
                    StoryMediaObject.story_job_id == story_job_id,
                    StoryMediaObject.telegram_user_id == telegram_user_id,
                    StoryMediaObject.media_kind == media_kind,
                )
            )).scalar_one_or_none()
            if row is None:
                return None
            return StoryMediaObjectInfo(
                story_job_id=row.story_job_id, telegram_user_id=row.telegram_user_id,
                media_kind=row.media_kind, object_key=row.object_key,
                checksum_sha256=row.checksum_sha256, file_size_bytes=row.file_size_bytes,
                duration_seconds=row.duration_seconds, status=row.status, metadata_json=row.metadata_json,
                id=row.id,
            )

    async def get_story_media_object_for_video(
        self, *, video_job_id: UUID, telegram_user_id: int, media_kind: str,
    ) -> StoryMediaObjectInfo | None:
        async with self.sessions() as session:
            row = (await session.execute(
                select(StoryMediaObject)
                .join(StoryVideoJob, StoryVideoJob.story_job_id == StoryMediaObject.story_job_id)
                .where(
                    StoryVideoJob.id == video_job_id,
                    StoryVideoJob.telegram_user_id == telegram_user_id,
                    StoryMediaObject.telegram_user_id == telegram_user_id,
                    StoryMediaObject.media_kind == media_kind,
                )
            )).scalar_one_or_none()
            if row is None:
                return None
            return StoryMediaObjectInfo(
                story_job_id=row.story_job_id, telegram_user_id=row.telegram_user_id,
                media_kind=row.media_kind, object_key=row.object_key,
                checksum_sha256=row.checksum_sha256, file_size_bytes=row.file_size_bytes,
                duration_seconds=row.duration_seconds, status=row.status,
                metadata_json=row.metadata_json, id=row.id,
            )

    async def expired_story_media_objects(self, *, limit: int = 50) -> list[StoryMediaObjectInfo]:
        """Select expired media only after a durable NO/unavailable decision and no publication row."""
        async with self.sessions() as session:
            rows = (await session.execute(
                select(StoryMediaObject)
                .join(StoryJob, StoryJob.id == StoryMediaObject.story_job_id)
                .join(StoryAudioAsset, StoryAudioAsset.story_job_id == StoryJob.id)
                .join(StoryVideoJob, StoryVideoJob.story_job_id == StoryJob.id)
                .join(StoryVideoYouTubeApproval, StoryVideoYouTubeApproval.video_job_id == StoryVideoJob.id)
                .where(
                    StoryMediaObject.status == "available",
                    StoryMediaObject.expires_at <= text("now()"),
                    StoryJob.status == "completed", StoryAudioAsset.delivery_status == "sent",
                    StoryVideoJob.delivery_status == "sent",
                    StoryMediaObject.telegram_user_id == StoryJob.telegram_user_id,
                    StoryVideoJob.telegram_user_id == StoryJob.telegram_user_id,
                    StoryVideoYouTubeApproval.telegram_user_id == StoryJob.telegram_user_id,
                    StoryVideoYouTubeApproval.status.in_(("denied", "unavailable")),
                    ~select(StoryVideoYouTubePublication.id).where(
                        StoryVideoYouTubePublication.video_job_id == StoryVideoJob.id
                    ).exists(),
                ).order_by(StoryMediaObject.expires_at).limit(max(1, min(limit, 200)))
            )).scalars().all()
            return [StoryMediaObjectInfo(
                story_job_id=row.story_job_id, telegram_user_id=row.telegram_user_id,
                media_kind=row.media_kind, object_key=row.object_key,
                checksum_sha256=row.checksum_sha256, file_size_bytes=row.file_size_bytes,
                duration_seconds=row.duration_seconds, status=row.status,
                metadata_json=row.metadata_json, id=row.id,
            ) for row in rows]

    async def fully_rejected_video_ids_for_scene_cleanup(self, *, retention_days: int, limit: int = 50) -> list[UUID]:
        if retention_days <= 0:
            return []
        async with self.sessions() as session:
            rows = (await session.execute(
                select(StoryVideoJob.id)
                .join(StoryJob, StoryJob.id == StoryVideoJob.story_job_id)
                .join(StoryVideoYouTubeApproval, StoryVideoYouTubeApproval.video_job_id == StoryVideoJob.id)
                .where(
                    StoryVideoJob.delivery_status == "sent",
                    StoryVideoJob.telegram_user_id == StoryJob.telegram_user_id,
                    StoryVideoYouTubeApproval.telegram_user_id == StoryJob.telegram_user_id,
                    StoryVideoJob.delivered_at <= text(f"now() - interval '{int(retention_days)} days'"),
                    StoryVideoYouTubeApproval.status.in_(("denied", "unavailable")),
                    ~select(StoryVideoYouTubePublication.id).where(
                        StoryVideoYouTubePublication.video_job_id == StoryVideoJob.id
                    ).exists(),
                ).order_by(StoryVideoJob.delivered_at).limit(max(1, min(limit, 200)))
            )).scalars().all()
            return list(rows)

    async def delete_story_media_object(self, media_id: UUID) -> bool:
        async with self.sessions() as session, session.begin():
            result = await session.execute(delete(StoryMediaObject).where(StoryMediaObject.id == media_id))
            return result.rowcount == 1

    @asynccontextmanager
    async def user_request_lock(self, telegram_user_id: int):
        """Serialize turns for one user across processes without storing session state in memory."""
        engine = self.sessions.kw["bind"]
        wait_started = perf_counter()
        async with engine.connect() as connection:
            await connection.execute(text("SELECT pg_advisory_lock(:user_id)"), {"user_id": telegram_user_id})
            acquired_at = perf_counter()
            logger.info(
                "PostgreSQL advisory lock acquired",
                extra=log_context(advisory_lock_wait_seconds=round(acquired_at - wait_started, 6)),
            )
            try:
                yield
            finally:
                unlock_started = perf_counter()
                try:
                    await connection.execute(text("SELECT pg_advisory_unlock(:user_id)"), {"user_id": telegram_user_id})
                except Exception as exc:
                    logger.error(
                        "PostgreSQL advisory lock release failed",
                        extra=log_context(
                            exception_class=type(exc).__name__,
                            lock_hold_seconds=round(unlock_started - acquired_at, 6),
                        ),
                    )
                    raise
                logger.info(
                    "PostgreSQL advisory lock released",
                    extra=log_context(
                        lock_hold_seconds=round(unlock_started - acquired_at, 6),
                        unlock_duration_seconds=round(perf_counter() - unlock_started, 6),
                    ),
                )

    @retry(
        retry=retry_if_exception_type((OperationalError, InterfaceError, TimeoutError)),
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=0.2, min=0.2, max=1.5),
        reraise=True,
    )
    async def get_or_create_active_conversation(
        self, telegram_user_id: int, username: str | None, first_name: str | None
    ) -> tuple[Conversation, bool]:
        async with self.sessions() as session, session.begin():
            user = await session.scalar(
                insert(User)
                .values(telegram_user_id=telegram_user_id, username=username, first_name=first_name)
                .on_conflict_do_update(
                    index_elements=[User.telegram_user_id],
                    set_={"username": username, "first_name": first_name},
                )
                .returning(User)
            )
            conversation = await session.scalar(
                select(Conversation)
                .where(Conversation.user_id == user.id, Conversation.is_active.is_(True))
                .with_for_update()
            )
            created = conversation is None
            if created:
                conversation = Conversation(user_id=user.id)
                session.add(conversation)
                await session.flush()
            return conversation, created

    async def create_new_conversation(self, telegram_user_id: int, username: str | None, first_name: str | None) -> Conversation:
        async with self.sessions() as session, session.begin():
            user = await session.scalar(
                insert(User)
                .values(telegram_user_id=telegram_user_id, username=username, first_name=first_name)
                .on_conflict_do_update(
                    index_elements=[User.telegram_user_id],
                    set_={"username": username, "first_name": first_name},
                )
                .returning(User)
            )
            await session.execute(
                update(Conversation)
                .where(Conversation.user_id == user.id, Conversation.is_active.is_(True))
                .values(is_active=False)
            )
            conversation = Conversation(user_id=user.id)
            session.add(conversation)
            await session.flush()
            return conversation

    @retry(
        retry=retry_if_exception_type((OperationalError, InterfaceError, TimeoutError)),
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=0.2, min=0.2, max=1.5),
        reraise=True,
    )
    async def save_user_message(self, conversation_id: UUID, content: str, update_id: int) -> bool:
        async with self.sessions() as session, session.begin():
            existing = await session.scalar(select(Message.id).where(Message.telegram_update_id == update_id))
            if existing is not None:
                return False
            session.add(Message(
                conversation_id=conversation_id,
                role="user",
                content=content,
                telegram_update_id=update_id,
            ))
            await session.execute(
                update(Conversation).where(Conversation.id == conversation_id).values(updated_at=text("now()"))
            )
            return True

    async def get_assistant_response(self, update_id: int) -> str | None:
        async with self.sessions() as session:
            return await session.scalar(
                select(Message.content).where(Message.in_reply_to_update_id == update_id)
            )

    async def failed_telegram_update_ids(self, conversation_id: UUID) -> list[int]:
        """Return failed user updates whose unfinished turns must be removed from checkpoints."""
        async with self.sessions() as session:
            result = await session.scalars(
                select(Message.telegram_update_id)
                .join(
                    TelegramUpdateProcessing,
                    TelegramUpdateProcessing.telegram_update_id == Message.telegram_update_id,
                )
                .where(
                    Message.conversation_id == conversation_id,
                    Message.role == "user",
                    TelegramUpdateProcessing.status == "failed",
                )
            )
            return [update_id for update_id in result.all() if update_id is not None]

    async def begin_or_resume_telegram_update(
        self,
        telegram_user_id: int,
        update_id: int,
        content: str,
    ) -> TelegramUpdateWork:
        """Claim a saved update, reconciling prior assistant saves before retrying."""
        async with self.sessions() as session, session.begin():
            user_message = await session.scalar(
                select(Message).where(Message.telegram_update_id == update_id).with_for_update()
            )
            if user_message is None or user_message.content != content:
                return TelegramUpdateWork(status="conflict")

            conversation = await session.scalar(
                select(Conversation)
                .join(User, User.id == Conversation.user_id)
                .where(
                    Conversation.id == user_message.conversation_id,
                    User.telegram_user_id == telegram_user_id,
                )
            )
            if conversation is None:
                return TelegramUpdateWork(status="conflict")

            processing = await session.scalar(
                select(TelegramUpdateProcessing)
                .where(TelegramUpdateProcessing.telegram_update_id == update_id)
                .with_for_update()
            )
            if processing is not None and processing.conversation_id != conversation.id:
                return TelegramUpdateWork(status="conflict")
            assistant_response = await session.scalar(
                select(Message.content).where(Message.in_reply_to_update_id == update_id)
            )
            if assistant_response is not None:
                if processing is None:
                    processing = TelegramUpdateProcessing(
                        telegram_update_id=update_id,
                        conversation_id=conversation.id,
                        status="completed",
                        attempt_count=1,
                    )
                    session.add(processing)
                else:
                    processing.conversation_id = conversation.id
                    processing.status = "completed"
                    processing.updated_at = text("now()")
                return TelegramUpdateWork(
                    status="completed",
                    conversation=conversation,
                    assistant_response=assistant_response,
                    attempt_count=processing.attempt_count,
                )

            if processing is None:
                processing = TelegramUpdateProcessing(
                    telegram_update_id=update_id,
                    conversation_id=conversation.id,
                    status="processing",
                    attempt_count=1,
                )
                session.add(processing)
            else:
                processing.status = "processing"
                processing.attempt_count += 1
                processing.updated_at = text("now()")
            return TelegramUpdateWork(
                status="processing",
                conversation=conversation,
                attempt_count=processing.attempt_count,
            )

    async def mark_telegram_update_failed(self, update_id: int) -> None:
        async with self.sessions() as session, session.begin():
            await session.execute(
                update(TelegramUpdateProcessing)
                .where(
                    TelegramUpdateProcessing.telegram_update_id == update_id,
                    TelegramUpdateProcessing.status != "completed",
                )
                .values(status="failed", updated_at=text("now()"))
            )

    @retry(
        retry=retry_if_exception_type((OperationalError, InterfaceError, TimeoutError)),
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=0.2, min=0.2, max=1.5),
        reraise=True,
    )
    async def save_assistant_message(self, conversation_id: UUID, content: str, update_id: int) -> None:
        async with self.sessions() as session, session.begin():
            await session.execute(
                insert(Message)
                .values(conversation_id=conversation_id, role="assistant", content=content,
                        in_reply_to_update_id=update_id)
                .on_conflict_do_nothing(index_elements=[Message.in_reply_to_update_id])
            )
            await session.execute(
                update(Conversation).where(Conversation.id == conversation_id).values(updated_at=text("now()"))
            )
            await session.execute(
                update(TelegramUpdateProcessing)
                .where(TelegramUpdateProcessing.telegram_update_id == update_id)
                .values(status="completed", updated_at=text("now()"))
            )

    async def get_story_studio_session(self, telegram_user_id: int) -> StoryStudioSession | None:
        async with self.sessions() as session:
            return await session.get(StoryStudioSession, telegram_user_id)

    async def set_story_studio_session(
        self,
        telegram_user_id: int,
        chat_id: int,
        stage: str,
        genre: str | None = None,
        idea: str | None = None,
        last_update_id: int | None = None,
    ) -> StoryStudioSession:
        async with self.sessions() as session, session.begin():
            await session.execute(
                insert(StoryStudioSession)
                .values(
                    telegram_user_id=telegram_user_id,
                    chat_id=chat_id,
                    stage=stage,
                    genre=genre,
                    idea=idea,
                    last_update_id=last_update_id,
                )
                .on_conflict_do_update(
                    index_elements=[StoryStudioSession.telegram_user_id],
                    set_={
                        "chat_id": chat_id,
                        "stage": stage,
                        "genre": genre,
                        "idea": idea,
                        "last_update_id": last_update_id,
                        "updated_at": text("now()"),
                    },
                )
            )
            return await session.get(StoryStudioSession, telegram_user_id)

    async def advance_story_studio_session(
        self,
        telegram_user_id: int,
        chat_id: int,
        *,
        expected_stage: str,
        stage: str,
        genre: str | None = None,
        idea: str | None = None,
        update_id: int | None = None,
    ) -> bool:
        async with self.sessions() as session, session.begin():
            result = await session.execute(
                update(StoryStudioSession)
                .where(
                    StoryStudioSession.telegram_user_id == telegram_user_id,
                    StoryStudioSession.chat_id == chat_id,
                    StoryStudioSession.stage == expected_stage,
                )
                .values(
                    stage=stage,
                    genre=genre,
                    idea=idea,
                    last_update_id=update_id,
                    updated_at=text("now()"),
                )
            )
            return result.rowcount == 1

    async def clear_story_studio_session(
        self, telegram_user_id: int, *, expected_stage: str | None = None, chat_id: int | None = None
    ) -> bool:
        async with self.sessions() as session, session.begin():
            query = StoryStudioSession.__table__.delete().where(
                StoryStudioSession.telegram_user_id == telegram_user_id
            )
            if expected_stage is not None:
                query = query.where(StoryStudioSession.stage == expected_stage)
            if chat_id is not None:
                query = query.where(StoryStudioSession.chat_id == chat_id)
            result = await session.execute(query)
            return result.rowcount == 1

    async def create_story_job(
        self,
        *,
        telegram_user_id: int,
        chat_id: int,
        update_id: int,
        original_request: str,
        topic: str,
        genre: str,
        language: str,
        tone: str | None = None,
        additional_instructions: str | None = None,
    ) -> tuple[StoryJob, bool]:
        job_id = uuid4()
        thread_id = f"story-{job_id}"
        async with self.sessions() as session, session.begin():
            conversation_id = await session.scalar(
                select(Conversation.id)
                .join(User, User.id == Conversation.user_id)
                .where(User.telegram_user_id == telegram_user_id, Conversation.is_active.is_(True))
                .limit(1)
            )
            created = await session.scalar(
                insert(StoryJob)
                .values(
                    id=job_id,
                    telegram_user_id=telegram_user_id,
                    chat_id=chat_id,
                    request_update_id=update_id,
                    conversation_id=conversation_id,
                    checkpoint_thread_id=thread_id,
                    original_request=original_request,
                    topic=topic,
                    genre=genre,
                    language=language,
                    tone=tone,
                    additional_instructions=additional_instructions,
                    status="queued",
                )
                .on_conflict_do_nothing(index_elements=[StoryJob.request_update_id])
                .returning(StoryJob.id)
            )
            job = await session.get(StoryJob, created or (await session.scalar(
                select(StoryJob.id).where(StoryJob.request_update_id == update_id)
            )))
            return job, created is not None

    async def latest_active_story_job(self, telegram_user_id: int) -> StoryJob | None:
        async with self.sessions() as session:
            return await session.scalar(
                select(StoryJob)
                .where(
                    StoryJob.telegram_user_id == telegram_user_id,
                    StoryJob.status.in_(("queued", "running")),
                )
                .order_by(StoryJob.created_at.desc(), StoryJob.id.desc())
                .limit(1)
            )

    async def latest_completed_story_job(self, telegram_user_id: int) -> StoryJob | None:
        async with self.sessions() as session:
            return await session.scalar(
                select(StoryJob)
                .where(StoryJob.telegram_user_id == telegram_user_id, StoryJob.status == "completed")
                .order_by(StoryJob.completed_at.desc(), StoryJob.id.desc())
                .limit(1)
            )

    async def get_story_job_for_user(self, job_id: UUID, telegram_user_id: int) -> StoryJob | None:
        async with self.sessions() as session:
            return await session.scalar(
                select(StoryJob).where(
                    StoryJob.id == job_id,
                    StoryJob.telegram_user_id == telegram_user_id,
                )
            )

    async def get_story_job_by_id(self, job_id: UUID) -> StoryJob | None:
        async with self.sessions() as session:
            return await session.get(StoryJob, job_id)

    async def claim_story_job(
        self, worker_id: str, lease_seconds: int, max_attempts: int
    ) -> StoryJob | None:
        async with self.sessions() as session, session.begin():
            now = text("now()")
            job = await session.scalar(
                select(StoryJob)
                .where(
                    StoryJob.cancel_requested.is_(False),
                    StoryJob.attempt_count < max_attempts,
                    or_(
                        and_(StoryJob.status == "queued", StoryJob.progress_message_id.is_not(None)),
                        and_(StoryJob.status == "running", StoryJob.lease_expires_at <= now),
                    ),
                )
                .order_by(StoryJob.created_at)
                .with_for_update(skip_locked=True)
                .limit(1)
            )
            if job is None:
                return None
            token = uuid4()
            job.status = "running"
            job.attempt_count += 1
            job.claimed_by = worker_id
            job.claim_token = token
            job.checkpoint_thread_id = f"story-{job.id}-{token}"
            job.lease_expires_at = text(f"now() + interval '{int(lease_seconds)} seconds'")
            job.updated_at = text("now()")
            return job

    async def fail_expired_story_jobs_at_attempt_limit(self, max_attempts: int) -> int:
        async with self.sessions() as session, session.begin():
            result = await session.execute(
                update(StoryJob)
                .where(
                    StoryJob.status == "running",
                    StoryJob.lease_expires_at <= text("now()"),
                    or_(StoryJob.cancel_requested.is_(True), StoryJob.attempt_count >= max_attempts),
                )
                .values(
                    status=case((StoryJob.cancel_requested.is_(True), "cancelled"), else_="failed"),
                    error_code=case(
                        (StoryJob.cancel_requested.is_(True), "cancelled_after_expired_lease"),
                        else_="worker_lease_expired_at_attempt_limit",
                    ),
                    claimed_by=None,
                    claim_token=None,
                    lease_expires_at=None,
                    completed_at=text("now()"),
                    updated_at=text("now()"),
                )
            )
            return result.rowcount

    async def heartbeat_story_job(
        self, job_id: UUID, worker_id: str, claim_token: UUID, lease_seconds: int
    ) -> bool:
        async with self.sessions() as session, session.begin():
            result = await session.execute(
                update(StoryJob)
                .where(
                    StoryJob.id == job_id,
                    StoryJob.status == "running",
                    StoryJob.claimed_by == worker_id,
                    StoryJob.claim_token == claim_token,
                    StoryJob.cancel_requested.is_(False),
                )
                .values(
                    lease_expires_at=text(f"now() + interval '{int(lease_seconds)} seconds'"),
                    updated_at=text("now()"),
                )
            )
            return result.rowcount == 1

    async def story_job_claim_state(self, job_id: UUID, claim_token: UUID) -> str:
        async with self.sessions() as session:
            row = await session.execute(
                select(StoryJob.cancel_requested, StoryJob.claim_token, StoryJob.status)
                .where(StoryJob.id == job_id)
            )
            value = row.one_or_none()
            if value is None:
                return "missing"
            if value.cancel_requested:
                return "cancelled"
            if value.claim_token != claim_token or value.status != "running":
                return "lost"
            return "active"

    async def save_story_progress_message(self, job_id: UUID, message_id: int) -> None:
        async with self.sessions() as session, session.begin():
            await session.execute(
                update(StoryJob)
                .where(StoryJob.id == job_id, StoryJob.delivery_status == "pending")
                .values(progress_message_id=message_id, updated_at=text("now()"))
            )

    async def complete_story_job(
        self,
        job_id: UUID,
        worker_id: str,
        claim_token: UUID,
        *,
        story: str,
        duration_seconds: int,
        emotion_analysis: dict | None,
    ) -> bool:
        async with self.sessions() as session, session.begin():
            result = await session.execute(
                update(StoryJob)
                .where(
                    StoryJob.id == job_id,
                    StoryJob.status == "running",
                    StoryJob.claimed_by == worker_id,
                    StoryJob.claim_token == claim_token,
                    StoryJob.cancel_requested.is_(False),
                )
                .values(
                    status="completed",
                    generated_story=story,
                    estimated_duration_seconds=duration_seconds,
                    emotion_analysis=emotion_analysis,
                    error_code=None,
                    claimed_by=None,
                    claim_token=None,
                    lease_expires_at=None,
                    completed_at=text("now()"),
                    updated_at=text("now()"),
                )
            )
            return result.rowcount == 1

    async def fail_or_retry_story_job(
        self,
        job_id: UUID,
        worker_id: str,
        claim_token: UUID,
        max_attempts: int,
        error_code: str,
    ) -> str | None:
        async with self.sessions() as session, session.begin():
            job = await session.scalar(
                select(StoryJob)
                .where(
                    StoryJob.id == job_id,
                    StoryJob.claimed_by == worker_id,
                    StoryJob.claim_token == claim_token,
                    StoryJob.status == "running",
                )
                .with_for_update()
            )
            if job is None:
                return None
            final = job.attempt_count >= max_attempts
            if job.cancel_requested:
                job.status = "cancelled"
                job.completed_at = text("now()")
            else:
                job.status = "failed" if final else "queued"
            job.error_code = error_code[:128]
            job.claimed_by = None
            job.claim_token = None
            job.lease_expires_at = None
            job.updated_at = text("now()")
            if final and not job.cancel_requested:
                job.completed_at = text("now()")
            return job.status

    async def defer_story_job_for_rate_limit(
        self, job_id: UUID, worker_id: str, claim_token: UUID, error_code: str
    ) -> bool:
        """Return a cooldown-blocked job to the durable queue without consuming a job attempt."""
        async with self.sessions() as session, session.begin():
            result = await session.execute(
                update(StoryJob)
                .where(
                    StoryJob.id == job_id,
                    StoryJob.claimed_by == worker_id,
                    StoryJob.claim_token == claim_token,
                    StoryJob.status == "running",
                )
                .values(
                    status="queued",
                    attempt_count=case(
                        (StoryJob.attempt_count > 0, StoryJob.attempt_count - 1),
                        else_=0,
                    ),
                    error_code=error_code[:128],
                    claimed_by=None,
                    claim_token=None,
                    lease_expires_at=None,
                    updated_at=text("now()"),
                )
            )
            return result.rowcount == 1

    async def request_story_cancellation(self, job_id: UUID, telegram_user_id: int) -> str | None:
        async with self.sessions() as session, session.begin():
            job = await session.scalar(
                select(StoryJob)
                .where(StoryJob.id == job_id, StoryJob.telegram_user_id == telegram_user_id)
                .with_for_update()
            )
            if job is None or job.status in {"completed", "failed", "cancelled"}:
                return None
            if job.status == "queued":
                job.status = "cancelled"
                job.completed_at = text("now()")
            else:
                job.cancel_requested = True
            job.updated_at = text("now()")
            return job.status

    async def mark_story_job_cancelled(self, job_id: UUID, worker_id: str, claim_token: UUID) -> bool:
        async with self.sessions() as session, session.begin():
            result = await session.execute(
                update(StoryJob)
                .where(
                    StoryJob.id == job_id,
                    StoryJob.claimed_by == worker_id,
                    StoryJob.claim_token == claim_token,
                    StoryJob.cancel_requested.is_(True),
                )
                .values(
                    status="cancelled",
                    claimed_by=None,
                    claim_token=None,
                    lease_expires_at=None,
                    completed_at=text("now()"),
                    updated_at=text("now()"),
                )
            )
            return result.rowcount == 1

    async def release_story_claims(self, worker_id: str, max_attempts: int) -> None:
        async with self.sessions() as session, session.begin():
            await session.execute(
                update(StoryJob)
                .where(StoryJob.claimed_by == worker_id, StoryJob.status == "running")
                .values(
                    status=case(
                        (StoryJob.cancel_requested.is_(True), "cancelled"),
                        (StoryJob.attempt_count >= max_attempts, "failed"),
                        else_="queued",
                    ),
                    error_code=case(
                        (StoryJob.cancel_requested.is_(True), "cancelled_during_shutdown"),
                        (StoryJob.attempt_count >= max_attempts, "worker_stopped_at_attempt_limit"),
                        else_=None,
                    ),
                    completed_at=case(
                        (StoryJob.cancel_requested.is_(True), text("now()")),
                        (StoryJob.attempt_count >= max_attempts, text("now()")),
                        else_=None,
                    ),
                    claimed_by=None,
                    claim_token=None,
                    lease_expires_at=None,
                    updated_at=text("now()"),
                )
            )

    async def claim_story_delivery(
        self, job_id: UUID, lease_seconds: int, chunk_count: int
    ) -> StoryJob | None:
        async with self.sessions() as session, session.begin():
            job = await session.scalar(
                select(StoryJob).where(StoryJob.id == job_id).with_for_update()
            )
            if job is None or job.status != "completed" or job.delivery_status != "pending":
                return None
            job.delivery_status = "sending"
            job.delivery_token = uuid4()
            job.delivery_chunk_count = chunk_count
            job.delivery_lease_expires_at = text(f"now() + interval '{int(lease_seconds)} seconds'")
            job.delivery_error_code = None
            job.updated_at = text("now()")
            return job

    async def claim_next_story_delivery(self, lease_seconds: int) -> StoryJob | None:
        async with self.sessions() as session, session.begin():
            job = await session.scalar(
                select(StoryJob)
                .where(StoryJob.status == "completed", StoryJob.delivery_status == "pending")
                .order_by(StoryJob.completed_at)
                .with_for_update(skip_locked=True)
                .limit(1)
            )
            if job is None:
                return None
            job.delivery_status = "sending"
            job.delivery_token = uuid4()
            job.delivery_lease_expires_at = text(f"now() + interval '{int(lease_seconds)} seconds'")
            job.updated_at = text("now()")
            return job

    async def set_story_delivery_chunk_count(self, job_id: UUID, delivery_token: UUID, count: int) -> bool:
        async with self.sessions() as session, session.begin():
            result = await session.execute(
                update(StoryJob)
                .where(
                    StoryJob.id == job_id,
                    StoryJob.delivery_status == "sending",
                    StoryJob.delivery_token == delivery_token,
                )
                .values(delivery_chunk_count=count, updated_at=text("now()"))
            )
            return result.rowcount == 1

    async def recover_stale_story_deliveries(self) -> int:
        """Apply at-most-once policy: mark uncertain sends failed; never replay chunks."""
        async with self.sessions() as session, session.begin():
            result = await session.execute(
                update(StoryJob)
                .where(
                    StoryJob.status == "completed",
                    StoryJob.delivery_status == "sending",
                    or_(
                        StoryJob.delivery_lease_expires_at <= text("now()"),
                        StoryJob.delivery_lease_expires_at.is_(None),
                    ),
                )
                .values(
                    delivery_status="failed",
                    delivery_token=None,
                    delivery_lease_expires_at=None,
                    delivery_error_code="delivery_interrupted_unknown_chunk_outcome",
                    updated_at=text("now()"),
                )
            )
            return result.rowcount

    async def heartbeat_story_delivery(self, job_id: UUID, delivery_token: UUID, lease_seconds: int) -> bool:
        async with self.sessions() as session, session.begin():
            result = await session.execute(
                update(StoryJob)
                .where(
                    StoryJob.id == job_id,
                    StoryJob.delivery_status == "sending",
                    StoryJob.delivery_token == delivery_token,
                )
                .values(
                    delivery_lease_expires_at=text(f"now() + interval '{int(lease_seconds)} seconds'"),
                    updated_at=text("now()"),
                )
            )
            return result.rowcount == 1

    async def record_story_delivery_chunk(
        self, job_id: UUID, delivery_token: UUID, chunk_number: int, lease_seconds: int
    ) -> bool:
        async with self.sessions() as session, session.begin():
            result = await session.execute(
                update(StoryJob)
                .where(
                    StoryJob.id == job_id,
                    StoryJob.delivery_status == "sending",
                    StoryJob.delivery_token == delivery_token,
                    StoryJob.delivered_chunk_count == chunk_number - 1,
                )
                .values(
                    delivered_chunk_count=chunk_number,
                    delivery_lease_expires_at=text(f"now() + interval '{int(lease_seconds)} seconds'"),
                    updated_at=text("now()"),
                )
            )
            return result.rowcount == 1

    async def finish_story_delivery(
        self, job_id: UUID, delivery_token: UUID, *, sent: bool,
        error_code: str | None = None, enqueue_audio: bool = False,
    ) -> bool:
        async with self.sessions() as session, session.begin():
            result = await session.execute(
                update(StoryJob)
                .where(
                    StoryJob.id == job_id,
                    StoryJob.delivery_status == "sending",
                    StoryJob.delivery_token == delivery_token,
                )
                .values(
                    delivery_status="sent" if sent else "failed",
                    delivered_at=text("now()") if sent else None,
                    delivery_token=None,
                    delivery_lease_expires_at=None,
                    delivery_error_code=None if sent else (error_code or "telegram_delivery_failed")[:128],
                    updated_at=text("now()"),
                )
            )
            if result.rowcount == 1 and sent and enqueue_audio:
                await session.execute(
                    insert(StoryAudioAsset)
                    .values(story_job_id=job_id)
                    .on_conflict_do_nothing(index_elements=[StoryAudioAsset.story_job_id])
                )
            return result.rowcount == 1

    async def claim_story_delivery_failure_notice(self) -> StoryJob | None:
        async with self.sessions() as session, session.begin():
            job = await session.scalar(
                select(StoryJob)
                .where(
                    StoryJob.delivery_status == "failed",
                    StoryJob.delivery_notice_claimed.is_(False),
                )
                .order_by(StoryJob.completed_at)
                .with_for_update(skip_locked=True)
                .limit(1)
            )
            if job is None:
                return None
            job.delivery_notice_claimed = True
            job.updated_at = text("now()")
            return job

    async def latest_failed_delivery_for_user(self, telegram_user_id: int) -> StoryJob | None:
        async with self.sessions() as session:
            return await session.scalar(
                select(StoryJob)
                .where(
                    StoryJob.telegram_user_id == telegram_user_id,
                    StoryJob.status == "completed",
                    StoryJob.delivery_status == "failed",
                )
                .order_by(StoryJob.completed_at.desc(), StoryJob.id.desc())
                .limit(1)
            )

    async def mark_story_delivery_notice_sent(self, job_id: UUID) -> None:
        async with self.sessions() as session, session.begin():
            await session.execute(
                update(StoryJob)
                .where(StoryJob.id == job_id, StoryJob.delivery_notice_claimed.is_(True))
                .values(delivery_notice_sent=True, updated_at=text("now()"))
            )

    async def claim_next_story_audio_generation(
        self, worker_id: str, lease_seconds: int, max_attempts: int
    ) -> StoryAudioWorkItem | None:
        async with self.sessions() as session, session.begin():
            await session.execute(
                update(StoryAudioAsset)
                .where(
                    StoryAudioAsset.generation_status == "generating",
                    StoryAudioAsset.generation_lease_expires_at <= text("now()"),
                    StoryAudioAsset.generation_attempt_count >= max_attempts,
                )
                .values(
                    generation_status="failed",
                    generation_claim_token=None,
                    generation_lease_expires_at=None,
                    generation_error_code="generation_interrupted_at_attempt_limit",
                    updated_at=text("now()"),
                )
            )
            row = await session.execute(
                select(StoryAudioAsset, StoryJob)
                .join(StoryJob, StoryJob.id == StoryAudioAsset.story_job_id)
                .where(
                    StoryJob.status == "completed",
                    StoryJob.delivery_status == "sent",
                    StoryAudioAsset.generation_attempt_count < max_attempts,
                    or_(
                        and_(
                            StoryAudioAsset.generation_status == "pending",
                            or_(StoryAudioAsset.next_generation_at.is_(None), StoryAudioAsset.next_generation_at <= text("now()")),
                        ),
                        and_(
                            StoryAudioAsset.generation_status == "generating",
                            StoryAudioAsset.generation_lease_expires_at <= text("now()"),
                        ),
                    ),
                )
                .order_by(StoryAudioAsset.created_at)
                .with_for_update(skip_locked=True, of=StoryAudioAsset)
                .limit(1)
            )
            pair = row.first()
            if pair is None:
                return None
            audio, story = pair
            token = uuid4()
            audio.generation_status = "generating"
            audio.generation_attempt_count += 1
            audio.generation_claim_token = token
            audio.generation_lease_expires_at = text(f"now() + interval '{int(lease_seconds)} seconds'")
            audio.next_generation_at = None
            audio.generation_error_code = None
            audio.updated_at = text("now()")
            return StoryAudioWorkItem(
                audio_id=audio.id, story_job_id=story.id, claim_token=token,
                telegram_user_id=story.telegram_user_id,
                chat_id=story.chat_id, story_text=story.generated_story or "",
                genre=story.genre, emotion_analysis=story.emotion_analysis,
                generation_attempt_count=audio.generation_attempt_count,
                delivery_attempt_count=audio.delivery_attempt_count,
                status_message_id=audio.status_message_id,
            )

    async def complete_story_audio_generation(
        self, audio_id: UUID, claim_token: UUID, *, path: str, duration_seconds: float,
        file_size_bytes: int, voice: str, model: str, style_metadata: dict, checksum: str,
        enqueue_video: bool = False, video_enqueue_after: datetime | None = None,
    ) -> bool:
        async with self.sessions() as session, session.begin():
            result = await session.execute(
                update(StoryAudioAsset)
                .where(
                    StoryAudioAsset.id == audio_id,
                    StoryAudioAsset.generation_status == "generating",
                    StoryAudioAsset.generation_claim_token == claim_token,
                )
                .values(
                    generation_status="completed", delivery_status="pending", audio_path=path,
                    audio_format="wav", mime_type="audio/wav", duration_seconds=duration_seconds,
                    file_size_bytes=file_size_bytes, voice=voice, model=model,
                    narration_style=style_metadata, checksum_sha256=checksum,
                    generation_claim_token=None, generation_lease_expires_at=None,
                    generation_error_code=None, updated_at=text("now()"),
                )
            )
            if result.rowcount != 1:
                return False
            if enqueue_video and video_enqueue_after is not None:
                audio = await session.get(StoryAudioAsset, audio_id)
                story = await session.get(StoryJob, audio.story_job_id)
                if (story is None or story.created_at < video_enqueue_after
                        or story.status != "completed" or story.delivery_status != "sent"):
                    return True
                try:
                    async with session.begin_nested():
                        await session.execute(
                            insert(StoryVideoJob).values(
                                id=uuid4(), story_job_id=story.id, audio_asset_id=audio.id,
                                conversation_id=story.conversation_id,
                                telegram_user_id=story.telegram_user_id, chat_id=story.chat_id,
                                genre=story.genre, language=story.language,
                                story_duration_seconds=story.estimated_duration_seconds,
                                audio_duration_seconds=duration_seconds,
                                audio_path=path, status="queued", delivery_status="pending",
                            ).on_conflict_do_nothing(index_elements=[StoryVideoJob.story_job_id])
                        )
                except Exception as exc:
                    diagnostic = safe_story_schema_diagnostic(exc)
                    safe_fields = diagnostic or safe_database_error_fields(exc)
                    safe_fields.setdefault("exception_class", type(exc).__name__)
                    logger.error(
                        "Story video enqueue failed; completed WAV remains committed",
                        extra=log_context(**safe_fields),
                    )
            return True

    async def claim_next_story_video(self, lease_seconds: int, max_attempts: int,
                                     *, created_after: datetime | None = None) -> StoryVideoWorkItem | None:
        if created_after is None:
            return None
        async with self.sessions() as session, session.begin():
            eligible_story_ids = select(StoryJob.id).where(StoryJob.created_at >= created_after)
            await session.execute(
                update(StoryVideoJob)
                .where(StoryVideoJob.status == "running", StoryVideoJob.lease_expires_at <= text("now()"),
                       StoryVideoJob.attempt_count >= max_attempts,
                       StoryVideoJob.story_job_id.in_(eligible_story_ids))
                .values(status="failed", claim_token=None, lease_expires_at=None,
                        error_code="render_interrupted_at_attempt_limit", updated_at=text("now()"))
            )
            row = await session.execute(
                select(StoryVideoJob, StoryJob, StoryAudioAsset)
                .join(StoryJob, StoryJob.id == StoryVideoJob.story_job_id)
                .outerjoin(StoryAudioAsset, StoryAudioAsset.id == StoryVideoJob.audio_asset_id)
                .where(
                    StoryJob.created_at >= created_after,
                    StoryJob.status == "completed", StoryJob.delivery_status == "sent",
                    StoryVideoJob.attempt_count < max_attempts,
                    or_(and_(StoryVideoJob.status == "queued", or_(StoryVideoJob.next_attempt_at.is_(None), StoryVideoJob.next_attempt_at <= text("now()"))),
                        and_(StoryVideoJob.status == "running", StoryVideoJob.lease_expires_at <= text("now()"))),
                ).order_by(StoryVideoJob.created_at)
                .with_for_update(skip_locked=True, of=StoryVideoJob).limit(20)
            )
            pair = None
            for candidate in row.all():
                video, story, audio = candidate
                mapping_error = story_video_association_error(video, story, audio)
                if mapping_error:
                    video.status = "failed"
                    video.claim_token = None
                    video.lease_expires_at = None
                    video.error_code = mapping_error
                    video.updated_at = text("now()")
                    logger.error("Story video render blocked by inconsistent association", extra=log_context(
                        correlation_id=str(video.id),
                        story_job_id=str(story.id), video_job_id=str(video.id),
                        audio_asset_id=str(video.audio_asset_id), mapping_error_code=mapping_error,
                    ))
                    continue
                pair = candidate
                break
            if pair is None:
                return None
            video, story, audio = pair
            token = uuid4()
            video.status = "running"
            video.attempt_count += 1
            video.claim_token = token
            video.lease_expires_at = text(f"now() + interval '{int(lease_seconds)} seconds'")
            video.next_attempt_at = None
            video.error_code = None
            video.updated_at = text("now()")
            return StoryVideoWorkItem(
                video_id=video.id, story_job_id=story.id, audio_asset_id=video.audio_asset_id,
                claim_token=token, telegram_user_id=story.telegram_user_id, chat_id=story.chat_id,
                conversation_id=video.conversation_id, story_text=story.generated_story or "",
                genre=story.genre, language=story.language, emotion_analysis=story.emotion_analysis,
                audio_path=video.audio_path, story_duration_seconds=story.estimated_duration_seconds,
                attempt_count=video.attempt_count, delivery_attempt_count=video.delivery_attempt_count,
                status_message_id=audio.status_message_id,
            )

    async def claim_failed_story_video_for_recovery(
        self, video_id: UUID, *, expected_story_job_id: UUID, expected_audio_asset_id: UUID,
        expected_error_code: str, lease_seconds: int, max_attempts: int,
        created_after: datetime | None,
    ) -> StoryVideoWorkItem | None:
        """Claim one explicitly scoped, exhausted render for a single safe recovery attempt.

        This never requeues a job or resets its attempt history. The attempt counter advances
        once beyond its normal limit; failures remain terminal and successful delivery remains
        pending for the ordinary delivery worker.
        """
        recoverable_errors = {"rendered_video_validation_failed", "media_command_failed"}
        if created_after is None or expected_error_code not in recoverable_errors:
            return None
        async with self.sessions() as session, session.begin():
            pair = (await session.execute(
                select(StoryVideoJob, StoryJob, StoryAudioAsset)
                .join(StoryJob, StoryJob.id == StoryVideoJob.story_job_id)
                .outerjoin(StoryAudioAsset, StoryAudioAsset.id == StoryVideoJob.audio_asset_id)
                .where(
                    StoryVideoJob.id == video_id,
                    StoryVideoJob.story_job_id == expected_story_job_id,
                    StoryVideoJob.audio_asset_id == expected_audio_asset_id,
                    StoryVideoJob.status == "failed",
                    StoryVideoJob.attempt_count == max_attempts,
                    StoryVideoJob.error_code == expected_error_code,
                    StoryVideoJob.output_path.is_(None),
                    StoryVideoJob.delivery_status == "pending",
                    StoryVideoJob.delivery_attempt_count == 0,
                    StoryVideoJob.telegram_file_id.is_(None),
                    StoryJob.created_at >= created_after,
                    StoryJob.status == "completed",
                    StoryJob.delivery_status == "sent",
                    StoryAudioAsset.generation_status == "completed",
                    StoryAudioAsset.delivery_status == "sent",
                    StoryAudioAsset.audio_path.is_not(None),
                )
                .with_for_update(skip_locked=True, of=StoryVideoJob)
            )).first()
            if pair is None:
                return None
            video, story, audio = pair
            mapping_error = story_video_association_error(video, story, audio)
            if mapping_error:
                logger.error("Story video recovery blocked by inconsistent association", extra=log_context(
                    story_job_id=str(story.id), video_job_id=str(video.id),
                    audio_asset_id=str(audio.id), mapping_error_code=mapping_error,
                ))
                return None
            claim_token = uuid4()
            video.status = "running"
            video.attempt_count += 1
            video.claim_token = claim_token
            video.lease_expires_at = text(f"now() + interval '{int(lease_seconds)} seconds'")
            video.next_attempt_at = None
            video.updated_at = text("now()")
            logger.warning("Claimed explicitly scoped Story video recovery attempt", extra=log_context(
                story_job_id=str(story.id), video_job_id=str(video.id), audio_asset_id=str(audio.id),
                processing_stage="recovery_claim", attempt_number=video.attempt_count,
                error_code=expected_error_code,
            ))
            return StoryVideoWorkItem(
                video_id=video.id, story_job_id=story.id, audio_asset_id=video.audio_asset_id,
                claim_token=claim_token, telegram_user_id=story.telegram_user_id, chat_id=story.chat_id,
                conversation_id=video.conversation_id, story_text=story.generated_story or "",
                genre=story.genre, language=story.language, emotion_analysis=story.emotion_analysis,
                audio_path=video.audio_path, story_duration_seconds=story.estimated_duration_seconds,
                attempt_count=video.attempt_count, delivery_attempt_count=video.delivery_attempt_count,
                status_message_id=audio.status_message_id,
            )

    async def reconcile_missing_story_video_jobs(self, *, created_after: datetime | None = None,
                                                limit: int = 20) -> int:
        """Repair missed video enqueue writes from completed audio/story rows after restart."""
        if created_after is None:
            return 0
        async with self.sessions() as session, session.begin():
            rows = (await session.execute(
                select(StoryAudioAsset, StoryJob)
                .join(StoryJob, StoryJob.id == StoryAudioAsset.story_job_id)
                .where(
                    StoryAudioAsset.generation_status == "completed",
                    StoryAudioAsset.audio_path.is_not(None),
                    StoryAudioAsset.created_at >= created_after,
                    StoryJob.created_at >= created_after,
                    StoryJob.status == "completed", StoryJob.delivery_status == "sent",
                    ~select(StoryVideoJob.id).where(StoryVideoJob.story_job_id == StoryJob.id).exists(),
                )
                .order_by(StoryAudioAsset.created_at)
                .with_for_update(skip_locked=True, of=StoryAudioAsset).limit(max(1, int(limit)))
            )).all()
            inserted = 0
            for audio, story in rows:
                result = await session.execute(
                    insert(StoryVideoJob).values(
                        id=uuid4(), story_job_id=story.id, audio_asset_id=audio.id,
                        conversation_id=story.conversation_id, telegram_user_id=story.telegram_user_id,
                        chat_id=story.chat_id, genre=story.genre, language=story.language,
                        story_duration_seconds=story.estimated_duration_seconds,
                        audio_duration_seconds=audio.duration_seconds, audio_path=audio.audio_path,
                        status="queued", delivery_status="pending",
                    ).on_conflict_do_nothing(index_elements=[StoryVideoJob.story_job_id])
                    .returning(StoryVideoJob.id)
                )
                inserted += len(result.scalars().all())
            return inserted

    async def complete_story_video_generation(self, video_id: UUID, claim_token: UUID, *, output_path: str,
                                              scene_plan: dict, subtitle_mode: str) -> bool:
        async with self.sessions() as session, session.begin():
            result = await session.execute(
                update(StoryVideoJob).where(StoryVideoJob.id == video_id, StoryVideoJob.status == "running",
                                             StoryVideoJob.claim_token == claim_token)
                .values(status="completed", delivery_status="pending", output_path=output_path,
                        scene_plan=scene_plan, subtitle_mode=subtitle_mode, claim_token=None,
                        lease_expires_at=None, error_code=None, completed_at=text("now()"), updated_at=text("now()"))
            )
            return result.rowcount == 1

    async def renew_story_video_generation_lease(self, video_id: UUID, claim_token: UUID, lease_seconds: int) -> bool:
        async with self.sessions() as session, session.begin():
            result = await session.execute(update(StoryVideoJob).where(
                StoryVideoJob.id == video_id, StoryVideoJob.status == "running",
                StoryVideoJob.claim_token == claim_token).values(
                    lease_expires_at=text(f"now() + interval '{int(lease_seconds)} seconds'"), updated_at=text("now()")))
            return result.rowcount == 1

    async def fail_story_video_generation(self, video_id: UUID, claim_token: UUID, *, max_attempts: int,
                                          retry_delay_seconds: int, error_code: str) -> str | None:
        async with self.sessions() as session, session.begin():
            job = await session.scalar(select(StoryVideoJob).where(
                StoryVideoJob.id == video_id, StoryVideoJob.status == "running",
                StoryVideoJob.claim_token == claim_token).with_for_update())
            if job is None:
                return None
            final = job.attempt_count >= max_attempts
            job.status = "failed" if final else "queued"
            job.error_code = error_code[:128]
            job.claim_token = None
            job.lease_expires_at = None
            job.next_attempt_at = None if final else text(f"now() + interval '{max(1, int(retry_delay_seconds))} seconds'")
            job.updated_at = text("now()")
            return job.status

    async def claim_next_story_video_delivery(self, lease_seconds: int, max_attempts: int,
                                              *, created_after: datetime | None = None) -> StoryVideoWorkItem | None:
        if created_after is None:
            return None
        async with self.sessions() as session, session.begin():
            eligible_story_ids = select(StoryJob.id).where(StoryJob.created_at >= created_after)
            await session.execute(update(StoryVideoJob).where(
                StoryVideoJob.delivery_status == "sending", StoryVideoJob.delivery_lease_expires_at <= text("now()"),
                StoryVideoJob.delivery_attempt_count >= max_attempts,
                StoryVideoJob.story_job_id.in_(eligible_story_ids)).values(
                    delivery_status="failed", delivery_claim_token=None, delivery_lease_expires_at=None,
                    error_code="delivery_interrupted_at_attempt_limit", updated_at=text("now()")))
            result = await session.execute(select(StoryVideoJob, StoryJob, StoryAudioAsset).join(
                StoryJob, StoryJob.id == StoryVideoJob.story_job_id).outerjoin(
                StoryAudioAsset, StoryAudioAsset.id == StoryVideoJob.audio_asset_id).where(
                    StoryVideoJob.status == "completed", StoryVideoJob.delivery_attempt_count < max_attempts,
                    StoryJob.created_at >= created_after,
                    StoryJob.status == "completed", StoryJob.delivery_status == "sent",
                    or_(and_(StoryVideoJob.delivery_status == "pending", or_(StoryVideoJob.next_delivery_at.is_(None), StoryVideoJob.next_delivery_at <= text("now()"))),
                        and_(StoryVideoJob.delivery_status == "sending", StoryVideoJob.delivery_lease_expires_at <= text("now()"))))
                .order_by(StoryVideoJob.created_at).with_for_update(skip_locked=True, of=StoryVideoJob).limit(20))
            pair = None
            for candidate in result.all():
                video, story, audio = candidate
                mapping_error = story_video_association_error(video, story, audio)
                if mapping_error:
                    video.delivery_status = "failed"
                    video.delivery_claim_token = None
                    video.delivery_lease_expires_at = None
                    video.error_code = mapping_error
                    video.updated_at = text("now()")
                    logger.error("Story video delivery blocked by inconsistent association", extra=log_context(
                        correlation_id=str(video.id),
                        story_job_id=str(story.id), video_job_id=str(video.id),
                        audio_asset_id=str(video.audio_asset_id), mapping_error_code=mapping_error,
                    ))
                    continue
                if audio.delivery_status != "sent":
                    # WAV delivery is an expected ordering gate, not a permanent association error.
                    # Keep the MP4 pending until the audio worker confirms Telegram delivery.
                    logger.info("Story video delivery waiting for associated WAV delivery", extra=log_context(
                        story_job_id=str(story.id), video_job_id=str(video.id),
                        audio_asset_id=str(audio.id), processing_stage="delivery_waiting_for_audio",
                    ))
                    continue
                pair = candidate
                break
            if pair is None:
                return None
            video, story, audio = pair
            token = uuid4()
            video.delivery_status = "sending"
            video.delivery_attempt_count += 1
            video.delivery_claim_token = token
            video.delivery_lease_expires_at = text(f"now() + interval '{int(lease_seconds)} seconds'")
            video.updated_at = text("now()")
            return StoryVideoWorkItem(video_id=video.id, story_job_id=story.id,
                audio_asset_id=video.audio_asset_id, claim_token=token, telegram_user_id=story.telegram_user_id,
                chat_id=story.chat_id, conversation_id=video.conversation_id, story_text=story.generated_story or "",
                genre=story.genre, language=story.language, emotion_analysis=story.emotion_analysis,
                audio_path=audio.audio_path, story_duration_seconds=story.estimated_duration_seconds,
                attempt_count=video.attempt_count, delivery_attempt_count=video.delivery_attempt_count,
                output_path=video.output_path, telegram_file_id=video.telegram_file_id,
                status_message_id=audio.status_message_id)

    async def complete_story_video_delivery(self, video_id: UUID, claim_token: UUID, *, telegram_file_id: str | None,
                                            youtube_enqueue_after: datetime | None = None) -> bool:
        async with self.sessions() as session, session.begin():
            result = await session.execute(update(StoryVideoJob).where(
                StoryVideoJob.id == video_id, StoryVideoJob.delivery_status == "sending",
                StoryVideoJob.delivery_claim_token == claim_token).values(
                    delivery_status="sent", telegram_file_id=telegram_file_id, delivery_claim_token=None,
                    delivery_lease_expires_at=None, next_delivery_at=None, delivered_at=text("now()"), updated_at=text("now()")))
            if result.rowcount != 1:
                return False
            if youtube_enqueue_after is not None:
                video = await session.get(StoryVideoJob, video_id)
                delivered_at = await session.scalar(select(StoryVideoJob.delivered_at).where(StoryVideoJob.id == video_id))
                if (video.created_at is not None and video.created_at >= youtube_enqueue_after
                        and delivered_at is not None and delivered_at >= youtube_enqueue_after):
                    if not video.output_path:
                        logger.error("YouTube approval skipped: delivered video has no saved MP4 path",
                                     extra=log_context(video_job_id=str(video_id)))
                    else:
                        try:
                            async with session.begin_nested():
                                await session.execute(insert(StoryVideoYouTubeApproval).values(
                                    id=uuid4(), video_job_id=video.id, telegram_user_id=video.telegram_user_id,
                                    chat_id=video.chat_id, mp4_path=video.output_path, status="awaiting_consent",
                                ).on_conflict_do_nothing(index_elements=[StoryVideoYouTubeApproval.video_job_id]))
                        except Exception as exc:
                            logger.error("YouTube approval enqueue failed after Telegram delivery; MP4 remains delivered",
                                         extra=log_context(video_job_id=str(video_id),
                                                           **safe_database_error_fields(exc)))
            return True

    async def reconcile_missing_youtube_approvals(self, *, created_after: datetime | None = None,
                                                  limit: int = 20) -> int:
        """Recover the post-delivery approval event without backfilling historical videos."""
        if created_after is None:
            return 0
        async with self.sessions() as session, session.begin():
            videos = (await session.execute(select(StoryVideoJob).where(
                StoryVideoJob.status == "completed", StoryVideoJob.delivery_status == "sent",
                StoryVideoJob.created_at >= created_after,
                StoryVideoJob.delivered_at >= created_after, StoryVideoJob.output_path.is_not(None),
                ~select(StoryVideoYouTubeApproval.id).where(
                    StoryVideoYouTubeApproval.video_job_id == StoryVideoJob.id).exists(),
            ).order_by(StoryVideoJob.delivered_at).with_for_update(skip_locked=True, of=StoryVideoJob)
                .limit(max(1, int(limit))))).scalars().all()
            inserted = 0
            for video in videos:
                result = await session.execute(insert(StoryVideoYouTubeApproval).values(
                    id=uuid4(), video_job_id=video.id, telegram_user_id=video.telegram_user_id,
                    chat_id=video.chat_id, mp4_path=video.output_path, status="awaiting_consent",
                ).on_conflict_do_nothing(index_elements=[StoryVideoYouTubeApproval.video_job_id]))
                inserted += max(0, result.rowcount or 0)
            return inserted

    async def recover_exact_youtube_approval(self, video_job_id: UUID | str) -> str:
        """Idempotently enroll only explicitly authorized, delivered video IDs.

        This is deliberately not parameterized: historical recovery must not become a
        general backfill path that can enroll unrelated videos.
        """
        try:
            recovery_video_id = UUID(str(video_job_id))
        except (TypeError, ValueError) as exc:
            raise ValueError("youtube_recovery_video_not_authorized") from exc
        if recovery_video_id not in YOUTUBE_RECOVERY_VIDEO_IDS:
            raise ValueError("youtube_recovery_video_not_authorized")
        async with self.sessions() as session, session.begin():
            pair = (await session.execute(select(
                StoryVideoJob, StoryJob, StoryAudioAsset,
            ).join(StoryJob, StoryJob.id == StoryVideoJob.story_job_id)
                .join(StoryAudioAsset, StoryAudioAsset.id == StoryVideoJob.audio_asset_id)
                .where(StoryVideoJob.id == recovery_video_id)
                .with_for_update(of=StoryVideoJob))).first()
            if pair is None:
                raise ValueError("exact_recovery_video_not_found")
            video, story, audio = pair
            if (video.status != "completed" or video.delivery_status != "sent" or not video.delivered_at
                    or story.status != "completed" or story.delivery_status != "sent"
                    or audio.generation_status != "completed" or audio.delivery_status != "sent"):
                raise ValueError("exact_recovery_delivery_not_confirmed")
            association_error = story_video_association_error(video, story, audio)
            if association_error:
                raise ValueError(f"exact_recovery_association_invalid:{association_error}")
            if not video.output_path:
                raise ValueError("exact_recovery_mp4_path_missing")
            from pathlib import Path
            mp4_path = Path(video.output_path)
            if not mp4_path.is_file() or mp4_path.stat().st_size <= 0:
                raise ValueError("exact_recovery_mp4_unavailable")

            existing = await session.scalar(select(StoryVideoYouTubeApproval).where(
                StoryVideoYouTubeApproval.video_job_id == recovery_video_id).with_for_update())
            if existing is not None:
                if (existing.telegram_user_id != story.telegram_user_id or existing.chat_id != story.chat_id
                        or existing.mp4_path != video.output_path):
                    raise ValueError("exact_recovery_existing_approval_mismatch")
                return "already_exists"
            result = await session.execute(insert(StoryVideoYouTubeApproval).values(
                id=uuid4(), video_job_id=recovery_video_id, telegram_user_id=story.telegram_user_id,
                chat_id=story.chat_id, mp4_path=video.output_path, status="awaiting_consent",
            ).on_conflict_do_nothing(index_elements=[StoryVideoYouTubeApproval.video_job_id]))
            if result.rowcount == 1:
                return "created"
            existing = await session.scalar(select(StoryVideoYouTubeApproval).where(
                StoryVideoYouTubeApproval.video_job_id == recovery_video_id))
            if (existing is None or existing.telegram_user_id != story.telegram_user_id
                    or existing.chat_id != story.chat_id or existing.mp4_path != video.output_path):
                raise ValueError("exact_recovery_concurrent_approval_mismatch")
            return "already_exists"

    async def rearm_exact_youtube_consent_prompt(self, video_job_id: UUID | str) -> str:
        """Requeue one ambiguous prompt only after an operator confirms it was not received."""
        try:
            recovery_video_id = UUID(str(video_job_id))
        except (TypeError, ValueError) as exc:
            raise ValueError("youtube_recovery_video_not_authorized") from exc
        if recovery_video_id not in YOUTUBE_RECOVERY_VIDEO_IDS:
            raise ValueError("youtube_recovery_video_not_authorized")
        async with self.sessions() as session, session.begin():
            pair = (await session.execute(select(
                StoryVideoJob, StoryJob, StoryAudioAsset,
            ).join(StoryJob, StoryJob.id == StoryVideoJob.story_job_id)
                .join(StoryAudioAsset, StoryAudioAsset.id == StoryVideoJob.audio_asset_id)
                .where(StoryVideoJob.id == recovery_video_id)
                .with_for_update(of=StoryVideoJob))).first()
            if pair is None:
                raise ValueError("youtube_recovery_video_not_found")
            video, story, audio = pair
            if (video.status != "completed" or video.delivery_status != "sent" or not video.delivered_at
                    or story.status != "completed" or story.delivery_status != "sent"
                    or audio.generation_status != "completed" or audio.delivery_status != "sent"):
                raise ValueError("youtube_recovery_delivery_not_confirmed")
            association_error = story_video_association_error(video, story, audio)
            if association_error:
                raise ValueError(f"youtube_recovery_association_invalid:{association_error}")
            if not video.output_path:
                raise ValueError("youtube_recovery_mp4_path_missing")
            from pathlib import Path
            mp4_path = Path(video.output_path)
            if not mp4_path.is_file() or mp4_path.stat().st_size <= 0:
                raise ValueError("youtube_recovery_mp4_unavailable")
            approval = await session.scalar(select(StoryVideoYouTubeApproval).where(
                StoryVideoYouTubeApproval.video_job_id == recovery_video_id).with_for_update())
            if approval is None:
                raise ValueError("youtube_recovery_approval_missing")
            if (approval.telegram_user_id != story.telegram_user_id or approval.chat_id != story.chat_id
                    or approval.mp4_path != video.output_path):
                raise ValueError("youtube_recovery_approval_association_mismatch")
            if (approval.status != "unavailable" or approval.prompt_message_id is not None
                    or approval.error_code not in {
                        "youtube_consent_prompt_failed",
                        "youtube_consent_prompt_interrupted_at_attempt_limit",
                    }):
                raise ValueError("youtube_recovery_prompt_not_rearmable")
            approval.status = "awaiting_consent"
            approval.prompt_attempt_count = 0
            approval.prompt_claim_token = None
            approval.prompt_lease_expires_at = None
            approval.next_prompt_at = None
            approval.error_code = None
            approval.updated_at = text("now()")
            return "rearmed"

    async def claim_next_youtube_consent(self, lease_seconds: int, max_attempts: int) -> YouTubeConsentWorkItem | None:
        async with self.sessions() as session, session.begin():
            await session.execute(update(StoryVideoYouTubeApproval).where(
                StoryVideoYouTubeApproval.status == "awaiting_consent",
                StoryVideoYouTubeApproval.prompt_message_id.is_(None),
                StoryVideoYouTubeApproval.prompt_claim_token.is_not(None),
                StoryVideoYouTubeApproval.prompt_lease_expires_at <= text("now()"),
                StoryVideoYouTubeApproval.prompt_attempt_count >= max_attempts,
            ).values(status="unavailable", prompt_claim_token=None, prompt_lease_expires_at=None,
                     error_code="youtube_consent_prompt_interrupted_at_attempt_limit", updated_at=text("now()")))
            row = await session.execute(select(StoryVideoYouTubeApproval).where(
                StoryVideoYouTubeApproval.status == "awaiting_consent",
                StoryVideoYouTubeApproval.prompt_message_id.is_(None),
                StoryVideoYouTubeApproval.prompt_attempt_count < max_attempts,
                or_(StoryVideoYouTubeApproval.next_prompt_at.is_(None), StoryVideoYouTubeApproval.next_prompt_at <= text("now()")),
                or_(StoryVideoYouTubeApproval.prompt_claim_token.is_(None),
                    StoryVideoYouTubeApproval.prompt_lease_expires_at <= text("now()")),
            ).order_by(StoryVideoYouTubeApproval.created_at)
                .with_for_update(skip_locked=True).limit(1))
            approval = row.scalar_one_or_none()
            if approval is None:
                return None
            token = uuid4()
            approval.prompt_claim_token = token
            approval.prompt_lease_expires_at = text(f"now() + interval '{int(lease_seconds)} seconds'")
            approval.prompt_attempt_count += 1
            approval.updated_at = text("now()")
            return YouTubeConsentWorkItem(
                approval_id=approval.id, video_job_id=approval.video_job_id,
                telegram_user_id=approval.telegram_user_id, chat_id=approval.chat_id,
                prompt_claim_token=token, prompt_attempt_count=approval.prompt_attempt_count,
            )

    async def complete_youtube_consent_prompt(self, approval_id: UUID, claim_token: UUID,
                                               message_id: int) -> bool:
        async with self.sessions() as session, session.begin():
            result = await session.execute(update(StoryVideoYouTubeApproval).where(
                StoryVideoYouTubeApproval.id == approval_id,
                StoryVideoYouTubeApproval.status == "awaiting_consent",
                StoryVideoYouTubeApproval.prompt_claim_token == claim_token,
                StoryVideoYouTubeApproval.prompt_message_id.is_(None),
            ).values(prompt_message_id=message_id, prompt_claim_token=None,
                     prompt_lease_expires_at=None, next_prompt_at=None, updated_at=text("now()")))
            return result.rowcount == 1

    async def fail_youtube_consent_prompt(self, approval_id: UUID, claim_token: UUID, *,
                                          max_attempts: int, retry_delay_seconds: int) -> str | None:
        async with self.sessions() as session, session.begin():
            approval = await session.scalar(select(StoryVideoYouTubeApproval).where(
                StoryVideoYouTubeApproval.id == approval_id,
                StoryVideoYouTubeApproval.status == "awaiting_consent",
                StoryVideoYouTubeApproval.prompt_claim_token == claim_token,
            ).with_for_update())
            if approval is None:
                return None
            exhausted = approval.prompt_attempt_count >= max_attempts
            if exhausted:
                approval.status = "unavailable"
                approval.error_code = "youtube_consent_prompt_failed"
            approval.prompt_claim_token = None
            approval.prompt_lease_expires_at = None
            approval.next_prompt_at = None if exhausted else text(
                f"now() + interval '{max(1, int(retry_delay_seconds))} seconds'"
            )
            approval.updated_at = text("now()")
            return approval.status

    async def get_youtube_account(self, telegram_user_id: int) -> YouTubeAccount | None:
        async with self.sessions() as session:
            return await session.get(YouTubeAccount, telegram_user_id)

    async def resolve_youtube_consent(self, video_job_id: UUID, telegram_user_id: int,
                                      *, yes: bool) -> str | None:
        async with self.sessions() as session, session.begin():
            approval = await session.scalar(select(StoryVideoYouTubeApproval).where(
                StoryVideoYouTubeApproval.video_job_id == video_job_id).with_for_update())
            if approval is None or approval.telegram_user_id != telegram_user_id:
                return None
            if approval.status != "awaiting_consent" or approval.prompt_message_id is None:
                return approval.status
            if yes:
                existing = await session.scalar(select(StoryVideoYouTubePublication).where(
                    StoryVideoYouTubePublication.video_job_id == video_job_id))
                if existing is None:
                    session.add(StoryVideoYouTubePublication(
                        approval_id=approval.id, video_job_id=video_job_id,
                        telegram_user_id=telegram_user_id, chat_id=approval.chat_id,
                    ))
                    return "format_pending"
                return existing.state
            else:
                approval.status = "denied"
            approval.updated_at = text("now()")
            return approval.status

    async def select_youtube_publication_format(self, video_job_id: UUID, telegram_user_id: int,
                                               publishing_format: str) -> str | None:
        if publishing_format not in {"shorts", "long"}:
            return None
        async with self.sessions() as session, session.begin():
            row = await session.scalar(select(StoryVideoYouTubePublication).where(
                StoryVideoYouTubePublication.video_job_id == video_job_id).with_for_update())
            if row is None or row.telegram_user_id != telegram_user_id:
                return None
            approval = await session.get(StoryVideoYouTubeApproval, row.approval_id, with_for_update=True)
            if approval is None or approval.status != "awaiting_consent":
                return "denied"
            if row.state == "format_pending":
                row.format = publishing_format
                row.state = "queued"
                row.updated_at = text("now()")
                return "queued"
            return row.state

    async def claim_next_youtube_publication(self, lease_seconds: int, *,
                                             video_job_id: UUID | None = None) -> YouTubePublicationWorkItem | None:
        async with self.sessions() as session, session.begin():
            result = await session.execute(select(
                StoryVideoYouTubePublication, StoryVideoYouTubeApproval, StoryVideoJob, StoryJob, StoryAudioAsset,
            ).join(StoryVideoYouTubeApproval, StoryVideoYouTubeApproval.id == StoryVideoYouTubePublication.approval_id)
             .join(StoryVideoJob, StoryVideoJob.id == StoryVideoYouTubePublication.video_job_id)
             .join(StoryJob, StoryJob.id == StoryVideoJob.story_job_id)
             .join(StoryAudioAsset, StoryAudioAsset.id == StoryVideoJob.audio_asset_id)
             .where(StoryVideoYouTubePublication.state.in_(["queued", "rendering"]),
                    StoryVideoYouTubePublication.format.in_(["shorts", "long"]),
                    or_(
                        and_(StoryVideoYouTubePublication.state == "queued",
                             StoryVideoYouTubePublication.attempt_count < 3),
                        and_(StoryVideoYouTubePublication.state == "rendering",
                             StoryVideoYouTubePublication.recovery_attempt_count < YOUTUBE_PUBLICATION_MAX_RECOVERY_ATTEMPTS),
                    ),
                    or_(StoryVideoYouTubePublication.lease_token.is_(None),
                        StoryVideoYouTubePublication.lease_expires_at <= text("now()")),
                    StoryVideoYouTubeApproval.status == "awaiting_consent",
                    StoryVideoYouTubeApproval.prompt_message_id.is_not(None),
                    StoryVideoJob.status == "completed", StoryVideoJob.delivery_status == "sent",
                    StoryJob.status == "completed", StoryJob.delivery_status == "sent",
                    StoryVideoJob.telegram_user_id == StoryVideoYouTubePublication.telegram_user_id,
                    StoryVideoJob.chat_id == StoryVideoYouTubePublication.chat_id,
                    StoryVideoJob.telegram_user_id == StoryJob.telegram_user_id,
                    StoryVideoJob.chat_id == StoryJob.chat_id,
                    StoryVideoJob.conversation_id.is_not_distinct_from(StoryJob.conversation_id),
                    StoryVideoJob.genre == StoryJob.genre, StoryVideoJob.language == StoryJob.language,
                    StoryJob.generated_story.is_not(None), StoryAudioAsset.story_job_id == StoryJob.id,
                    StoryAudioAsset.generation_status == "completed", StoryAudioAsset.delivery_status == "sent",
                    StoryAudioAsset.audio_path.is_not(None), StoryAudioAsset.duration_seconds.is_not(None),
                    StoryVideoJob.audio_path == StoryAudioAsset.audio_path,
                    *([StoryVideoYouTubePublication.video_job_id == video_job_id]
                      if video_job_id is not None else []),
                    StoryVideoJob.scene_plan.is_not(None))
             .order_by(StoryVideoYouTubePublication.created_at)
             .with_for_update(skip_locked=True, of=StoryVideoYouTubePublication).limit(1))
            pair = result.first()
            if pair is None:
                return None
            publication, approval, video, story, audio = pair
            token = uuid4()
            recovering = publication.state == "rendering"
            publication.state = "rendering"
            publication.lease_token = token
            publication.lease_expires_at = text(f"now() + interval '{int(lease_seconds)} seconds'")
            if recovering:
                publication.recovery_attempt_count += 1
            else:
                publication.attempt_count += 1
            return YouTubePublicationWorkItem(
                publication.id, approval.id, video.id, publication.telegram_user_id,
                publication.chat_id, token, publication.format, story.generated_story,
                story.topic, story.genre, story.language, audio.audio_path,
                audio.duration_seconds, video.scene_plan, "", publication.output_path,
                publication.metadata_json,
            )

    async def persist_rendered_youtube_publication(self, publication_id: UUID, claim_token: UUID,
                                                   *, output_path: str) -> bool:
        """Checkpoint the exact derived asset before metadata work can fail or be interrupted."""
        async with self.sessions() as session, session.begin():
            result = await session.execute(update(StoryVideoYouTubePublication).where(
                StoryVideoYouTubePublication.id == publication_id,
                StoryVideoYouTubePublication.state == "rendering",
                StoryVideoYouTubePublication.lease_token == claim_token,
            ).values(output_path=output_path, failure_stage="metadata", error_code=None,
                     updated_at=text("now()")))
            return result.rowcount == 1

    async def complete_youtube_publication(self, publication_id: UUID, claim_token: UUID, *,
                                           output_path: str, metadata_json: dict,
                                           audience_required: bool | None = None) -> bool:
        required_metadata = {"title", "description", "hashtags", "tags", "category_id",
                             "language", "thumbnail_text", "audience_classification"}
        if (not output_path or not isinstance(metadata_json, dict)
                or not required_metadata.issubset(metadata_json)
                or metadata_json.get("audience_classification") not in {"general", "child_directed", "uncertain"}):
            return False
        classified_requires_declaration = metadata_json["audience_classification"] != "general"
        if audience_required is not None and audience_required != classified_requires_declaration:
            return False
        audience_required = classified_requires_declaration
        async with self.sessions() as session, session.begin():
            row = await session.scalar(select(StoryVideoYouTubePublication).where(
                StoryVideoYouTubePublication.id == publication_id,
                StoryVideoYouTubePublication.state == "rendering",
                StoryVideoYouTubePublication.lease_token == claim_token,
            ).with_for_update())
            if row is None:
                return False
            approval = await session.get(StoryVideoYouTubeApproval, row.approval_id, with_for_update=True)
            if approval is None or approval.status != "awaiting_consent":
                return False
            row.output_path = output_path
            row.metadata_json = metadata_json
            row.failure_stage = None
            row.error_code = None
            row.made_for_kids = None if audience_required else False
            row.state = "audience_pending" if audience_required else "ready"
            row.lease_token = None
            row.lease_expires_at = None
            row.updated_at = text("now()")
            if not audience_required:
                account = await session.get(YouTubeAccount, row.telegram_user_id)
                approval.status = "queued" if account else "oauth_pending"
                approval.updated_at = text("now()")
            return True

    async def fail_youtube_publication(self, publication_id: UUID, claim_token: UUID, *,
                                       error_code: str, max_attempts: int = 3,
                                       failure_stage: str = "prepare") -> str | None:
        async with self.sessions() as session, session.begin():
            row = await session.scalar(select(StoryVideoYouTubePublication).where(
                StoryVideoYouTubePublication.id == publication_id,
                StoryVideoYouTubePublication.state == "rendering",
                StoryVideoYouTubePublication.lease_token == claim_token,
            ).with_for_update())
            if row is None:
                return None
            if row.attempt_count < 3:
                row.state = "queued"
            elif row.recovery_attempt_count < max_attempts:
                row.state = "rendering"
            else:
                row.state = "failed"
            row.error_code = error_code[:128]
            row.failure_stage = failure_stage[:32]
            row.lease_token = None
            row.lease_expires_at = None
            row.updated_at = text("now()")
            return row.state

    async def defer_youtube_publication_for_cooldown(
        self, publication_id: UUID, claim_token: UUID, *, retry_after_seconds: int,
        max_attempts: int = YOUTUBE_PUBLICATION_MAX_RECOVERY_ATTEMPTS,
    ) -> str | None:
        """Hold the existing durable claim until the shared Groq cooldown expires."""
        delay = max(1, int(retry_after_seconds))
        async with self.sessions() as session, session.begin():
            row = await session.scalar(select(StoryVideoYouTubePublication).where(
                StoryVideoYouTubePublication.id == publication_id,
                StoryVideoYouTubePublication.state == "rendering",
                StoryVideoYouTubePublication.lease_token == claim_token,
            ).with_for_update())
            if row is None:
                return None
            if row.attempt_count < 3:
                row.state = "queued"
            elif row.recovery_attempt_count < max_attempts:
                row.state = "rendering"
            else:
                row.state = "failed"
                row.lease_token = None
                row.lease_expires_at = None
            row.error_code = "groq_rate_limited"
            row.failure_stage = "metadata"
            if row.state != "failed":
                # Keep the current token as a lease guard. Claim queries can reclaim it
                # only after this deadline, avoiding a fast loop through the shared cooldown.
                row.lease_expires_at = text("now() + (:cooldown_seconds * interval '1 second')").bindparams(
                    cooldown_seconds=delay,
                )
            row.updated_at = text("now()")
            return row.state

    async def renew_youtube_publication_lease(self, publication_id: UUID, claim_token: UUID,
                                              lease_seconds: int) -> bool:
        async with self.sessions() as session, session.begin():
            result = await session.execute(update(StoryVideoYouTubePublication).where(
                StoryVideoYouTubePublication.id == publication_id,
                StoryVideoYouTubePublication.state == "rendering",
                StoryVideoYouTubePublication.lease_token == claim_token,
            ).values(lease_expires_at=text(f"now() + interval '{int(lease_seconds)} seconds'"),
                     updated_at=text("now()")))
            return result.rowcount == 1

    async def set_youtube_publication_audience(self, video_job_id: UUID, telegram_user_id: int,
                                              *, made_for_kids: bool) -> str | None:
        async with self.sessions() as session, session.begin():
            row = await session.scalar(select(StoryVideoYouTubePublication).where(
                StoryVideoYouTubePublication.video_job_id == video_job_id).with_for_update())
            if row is None or row.telegram_user_id != telegram_user_id:
                return None
            approval = await session.get(StoryVideoYouTubeApproval, row.approval_id, with_for_update=True)
            if approval is None or approval.status != "awaiting_consent":
                return "denied"
            if row.state == "audience_pending":
                row.made_for_kids = made_for_kids
                row.state = "ready"
                account = await session.get(YouTubeAccount, telegram_user_id)
                approval.status = "queued" if account else "oauth_pending"
                approval.updated_at = text("now()")
                row.updated_at = text("now()")
                return approval.status
            return approval.status

    async def claim_next_youtube_audience_prompt(self) -> tuple[UUID, int, int, UUID] | None:
        """Claim one audience question; persisted claim makes concurrent pollers single-owner."""
        async with self.sessions() as session, session.begin():
            row = await session.scalar(select(StoryVideoYouTubePublication).join(
                StoryVideoYouTubeApproval,
                StoryVideoYouTubeApproval.id == StoryVideoYouTubePublication.approval_id,
            ).where(
                StoryVideoYouTubePublication.state == "audience_pending",
                StoryVideoYouTubeApproval.status == "awaiting_consent",
                StoryVideoYouTubePublication.lease_token.is_(None),
            ).order_by(StoryVideoYouTubePublication.created_at)
             .with_for_update(skip_locked=True).limit(1))
            if row is None:
                return None
            token = uuid4()
            row.lease_token = token
            row.lease_expires_at = text("now() + interval '10 minutes'")
            return row.video_job_id, row.telegram_user_id, row.chat_id, token

    async def finish_youtube_audience_prompt(self, video_job_id: UUID, token: UUID, *, sent: bool) -> bool:
        async with self.sessions() as session, session.begin():
            result = await session.execute(update(StoryVideoYouTubePublication).where(
                StoryVideoYouTubePublication.video_job_id == video_job_id,
                StoryVideoYouTubePublication.state == "audience_pending",
                StoryVideoYouTubePublication.lease_token == token,
            ).values(lease_token=None if not sent else token,
                     lease_expires_at=None if not sent else text("now() + interval '10 years'"),
                     updated_at=text("now()")))
            return result.rowcount == 1

    async def set_youtube_oauth_state(self, video_job_id: UUID, telegram_user_id: int,
                                     *, state_hash: str, expires_at: datetime) -> bool:
        async with self.sessions() as session, session.begin():
            result = await session.execute(update(StoryVideoYouTubeApproval).where(
                StoryVideoYouTubeApproval.video_job_id == video_job_id,
                StoryVideoYouTubeApproval.telegram_user_id == telegram_user_id,
                StoryVideoYouTubeApproval.status == "oauth_pending",
                StoryVideoYouTubeApproval.prompt_message_id.is_not(None),
                or_(StoryVideoYouTubeApproval.oauth_state_hash.is_(None),
                    StoryVideoYouTubeApproval.oauth_state_expires_at <= text("now()")),
            ).values(oauth_state_hash=state_hash, oauth_state_expires_at=expires_at,
                     updated_at=text("now()")))
            return result.rowcount == 1

    async def set_youtube_reconnect_state(self, video_job_id: UUID, telegram_user_id: int,
                                          *, state_hash: str, expires_at: datetime) -> bool:
        async with self.sessions() as session, session.begin():
            result = await session.execute(update(StoryVideoYouTubeApproval).where(
                StoryVideoYouTubeApproval.video_job_id == video_job_id,
                StoryVideoYouTubeApproval.telegram_user_id == telegram_user_id,
                StoryVideoYouTubeApproval.status == "failed",
                StoryVideoYouTubeApproval.error_code == "youtube_authorization_invalid",
            ).values(status="oauth_pending", oauth_state_hash=state_hash,
                     oauth_state_expires_at=expires_at, error_code=None,
                     updated_at=text("now()")))
            return result.rowcount == 1

    async def mark_youtube_unavailable(self, video_job_id: UUID, telegram_user_id: int) -> bool:
        async with self.sessions() as session, session.begin():
            result = await session.execute(update(StoryVideoYouTubeApproval).where(
                StoryVideoYouTubeApproval.video_job_id == video_job_id,
                StoryVideoYouTubeApproval.telegram_user_id == telegram_user_id,
                StoryVideoYouTubeApproval.status == "awaiting_consent",
            ).values(status="unavailable", error_code="youtube_configuration_unavailable",
                     updated_at=text("now()")))
            return result.rowcount == 1

    async def get_youtube_oauth_context(self, state_hash: str) -> YouTubeOAuthContext | None:
        async with self.sessions() as session:
            row = (await session.execute(select(StoryVideoYouTubeApproval).where(
                StoryVideoYouTubeApproval.oauth_state_hash == state_hash,
                StoryVideoYouTubeApproval.oauth_state_expires_at > text("now()"),
                StoryVideoYouTubeApproval.status == "oauth_pending",
            ))).scalar_one_or_none()
            if row is None:
                return None
            return YouTubeOAuthContext(row.id, row.video_job_id, row.telegram_user_id,
                                       row.chat_id, row.mp4_path)

    async def reset_youtube_oauth_state(self, state_hash: str) -> bool:
        """Release a cancelled/failed OAuth attempt so its owner can retry."""
        async with self.sessions() as session, session.begin():
            result = await session.execute(update(StoryVideoYouTubeApproval).where(
                StoryVideoYouTubeApproval.oauth_state_hash == state_hash,
                StoryVideoYouTubeApproval.status == "oauth_pending",
            ).values(oauth_state_hash=None, oauth_state_expires_at=None,
                     updated_at=text("now()")))
            return result.rowcount == 1

    async def complete_youtube_oauth(self, state_hash: str, *, channel_id: str, channel_title: str,
                                     encrypted_refresh_token: str, scopes: str | None) -> bool:
        async with self.sessions() as session, session.begin():
            approval = await session.scalar(select(StoryVideoYouTubeApproval).where(
                StoryVideoYouTubeApproval.oauth_state_hash == state_hash,
                StoryVideoYouTubeApproval.oauth_state_expires_at > text("now()"),
                StoryVideoYouTubeApproval.status == "oauth_pending",
            ).with_for_update())
            if approval is None:
                return False
            await session.execute(insert(YouTubeAccount).values(
                telegram_user_id=approval.telegram_user_id, channel_id=channel_id,
                channel_title=channel_title[:255], encrypted_refresh_token=encrypted_refresh_token,
                scopes=scopes,
            ).on_conflict_do_update(index_elements=[YouTubeAccount.telegram_user_id], set_={
                "channel_id": channel_id, "channel_title": channel_title[:255],
                "encrypted_refresh_token": encrypted_refresh_token, "scopes": scopes,
                "updated_at": text("now()"),
            }))
            approval.status = "queued"
            approval.oauth_state_hash = None
            approval.oauth_state_expires_at = None
            approval.updated_at = text("now()")
            return True

    async def claim_next_youtube_upload(self, lease_seconds: int, max_attempts: int, *,
                                        video_job_id: UUID | None = None) -> YouTubeUploadWorkItem | None:
        async with self.sessions() as session, session.begin():
            exhausted_uploads = select(StoryVideoYouTubeApproval.id).where(
                StoryVideoYouTubeApproval.status == "uploading",
                StoryVideoYouTubeApproval.upload_lease_expires_at <= text("now()"),
                StoryVideoYouTubeApproval.upload_attempt_count >= max_attempts,
            )
            await session.execute(update(StoryVideoYouTubePublication).where(
                StoryVideoYouTubePublication.approval_id.in_(exhausted_uploads),
                StoryVideoYouTubePublication.state == "uploading",
            ).values(state="failed", error_code="youtube_upload_interrupted_at_attempt_limit",
                     updated_at=text("now()")))
            await session.execute(update(StoryVideoYouTubeApproval).where(
                StoryVideoYouTubeApproval.status == "uploading",
                StoryVideoYouTubeApproval.upload_lease_expires_at <= text("now()"),
                StoryVideoYouTubeApproval.upload_attempt_count >= max_attempts,
            ).values(status="failed", upload_claim_token=None, upload_lease_expires_at=None,
                     error_code="youtube_upload_interrupted_at_attempt_limit", updated_at=text("now()")))
            result = await session.execute(select(
                StoryVideoYouTubeApproval, YouTubeAccount, StoryVideoJob, StoryJob, StoryAudioAsset,
                StoryVideoYouTubePublication,
            ).join(YouTubeAccount, YouTubeAccount.telegram_user_id == StoryVideoYouTubeApproval.telegram_user_id)
                .join(StoryVideoJob, StoryVideoJob.id == StoryVideoYouTubeApproval.video_job_id)
                .join(StoryJob, StoryJob.id == StoryVideoJob.story_job_id)
                .join(StoryAudioAsset, StoryAudioAsset.id == StoryVideoJob.audio_asset_id)
                .outerjoin(StoryVideoYouTubePublication, StoryVideoYouTubePublication.approval_id == StoryVideoYouTubeApproval.id)
                .where(StoryVideoYouTubeApproval.status.in_(["queued", "uploading"]),
                       StoryVideoYouTubeApproval.upload_attempt_count < max_attempts,
                       StoryVideoYouTubeApproval.mp4_path == StoryVideoJob.output_path,
                       or_(StoryVideoYouTubePublication.id.is_(None), and_(
                           StoryVideoYouTubePublication.state.in_(["ready", "uploading"]),
                           StoryVideoYouTubePublication.output_path.is_not(None),
                           StoryVideoYouTubePublication.metadata_json.is_not(None),
                           StoryVideoYouTubePublication.made_for_kids.is_not(None),
                       )),
                       StoryVideoYouTubeApproval.telegram_user_id == StoryJob.telegram_user_id,
                       StoryVideoYouTubeApproval.chat_id == StoryJob.chat_id,
                       StoryVideoJob.status == "completed", StoryVideoJob.delivery_status == "sent",
                       StoryVideoJob.telegram_user_id == StoryJob.telegram_user_id,
                       StoryVideoJob.chat_id == StoryJob.chat_id,
                       StoryVideoJob.conversation_id.is_not_distinct_from(StoryJob.conversation_id),
                       StoryVideoJob.genre == StoryJob.genre, StoryVideoJob.language == StoryJob.language,
                       StoryJob.status == "completed", StoryJob.delivery_status == "sent",
                       StoryVideoJob.story_job_id == StoryAudioAsset.story_job_id,
                       StoryAudioAsset.generation_status == "completed",
                       StoryAudioAsset.delivery_status == "sent",
                       StoryVideoJob.audio_path == StoryAudioAsset.audio_path,
                       *([StoryVideoYouTubeApproval.video_job_id == video_job_id]
                         if video_job_id is not None else []),
                       or_(StoryVideoYouTubeApproval.next_upload_at.is_(None),
                           StoryVideoYouTubeApproval.next_upload_at <= text("now()")),
                       or_(StoryVideoYouTubeApproval.upload_claim_token.is_(None),
                           StoryVideoYouTubeApproval.upload_lease_expires_at <= text("now()")))
                .order_by(StoryVideoYouTubeApproval.created_at)
                .with_for_update(skip_locked=True, of=StoryVideoYouTubeApproval).limit(1))
            pair = result.first()
            if pair is None:
                return None
            approval, account, video, story, audio, publication = pair
            token = uuid4()
            approval.status = "uploading"
            approval.upload_attempt_count += 1
            approval.upload_claim_token = token
            approval.upload_lease_expires_at = text(f"now() + interval '{int(lease_seconds)} seconds'")
            approval.next_upload_at = None
            approval.updated_at = text("now()")
            if publication is not None:
                publication.state = "uploading"
                publication.updated_at = text("now()")
            return YouTubeUploadWorkItem(
                approval_id=approval.id, video_job_id=video.id,
                telegram_user_id=story.telegram_user_id, chat_id=story.chat_id,
                mp4_path=(publication.output_path if publication is not None else video.output_path),
                upload_claim_token=token,
                upload_attempt_count=approval.upload_attempt_count,
                encrypted_refresh_token=account.encrypted_refresh_token, channel_id=account.channel_id,
                resumable_session_encrypted=approval.resumable_session_encrypted,
                story_topic=story.topic, genre=story.genre, language=story.language,
                metadata_json=publication.metadata_json if publication is not None else None,
                made_for_kids=publication.made_for_kids if publication is not None else False,
                privacy_status="public" if publication is not None else None,
            )

    async def set_youtube_resumable_session(self, approval_id: UUID, claim_token: UUID,
                                            encrypted_session: str) -> bool:
        async with self.sessions() as session, session.begin():
            result = await session.execute(update(StoryVideoYouTubeApproval).where(
                StoryVideoYouTubeApproval.id == approval_id,
                StoryVideoYouTubeApproval.status == "uploading",
                StoryVideoYouTubeApproval.upload_claim_token == claim_token,
            ).values(resumable_session_encrypted=encrypted_session, updated_at=text("now()")))
            return result.rowcount == 1

    async def complete_youtube_upload(self, approval_id: UUID, claim_token: UUID, *, youtube_video_id: str) -> bool:
        async with self.sessions() as session, session.begin():
            publication = await session.scalar(select(StoryVideoYouTubePublication).where(
                StoryVideoYouTubePublication.approval_id == approval_id,
                StoryVideoYouTubePublication.state == "uploading",
            ).with_for_update())
            if publication is not None:
                publication.state = "published"
                publication.updated_at = text("now()")
            result = await session.execute(update(StoryVideoYouTubeApproval).where(
                StoryVideoYouTubeApproval.id == approval_id,
                StoryVideoYouTubeApproval.status == "uploading",
                StoryVideoYouTubeApproval.upload_claim_token == claim_token,
            ).values(status="uploaded", youtube_video_id=youtube_video_id[:128],
                     upload_claim_token=None, upload_lease_expires_at=None,
                     next_upload_at=None, resumable_session_encrypted=None,
                     error_code=None, updated_at=text("now()")))
            if result.rowcount != 1:
                raise RuntimeError("youtube_upload_completion_claim_lost")
            return True

    async def fail_youtube_upload(self, approval_id: UUID, claim_token: UUID, *, max_attempts: int,
                                  retry_delay_seconds: int, error_code: str, retryable: bool) -> str | None:
        async with self.sessions() as session, session.begin():
            approval = await session.scalar(select(StoryVideoYouTubeApproval).where(
                StoryVideoYouTubeApproval.id == approval_id,
                StoryVideoYouTubeApproval.status == "uploading",
                StoryVideoYouTubeApproval.upload_claim_token == claim_token,
            ).with_for_update())
            if approval is None:
                return None
            retry = retryable and approval.upload_attempt_count < max_attempts
            approval.status = "queued" if retry else "failed"
            approval.error_code = error_code[:128]
            approval.upload_claim_token = None
            approval.upload_lease_expires_at = None
            approval.next_upload_at = text(f"now() + interval '{max(1, int(retry_delay_seconds))} seconds'") if retry else None
            approval.updated_at = text("now()")
            publication = await session.scalar(select(StoryVideoYouTubePublication).where(
                StoryVideoYouTubePublication.approval_id == approval_id).with_for_update())
            if publication is not None and publication.state == "uploading":
                publication.state = "ready" if retry else "failed"
                publication.updated_at = text("now()")
            return approval.status

    async def retry_failed_youtube_upload(self, video_job_id: UUID, telegram_user_id: int) -> bool:
        """Let the original approver start one new bounded retry cycle for retryable failures."""
        async with self.sessions() as session, session.begin():
            approval = await session.scalar(select(StoryVideoYouTubeApproval).where(
                StoryVideoYouTubeApproval.video_job_id == video_job_id,
                StoryVideoYouTubeApproval.telegram_user_id == telegram_user_id,
            ).with_for_update())
            if (approval is None or approval.status != "failed"
                    or approval.error_code not in YOUTUBE_MANUAL_RETRY_ERROR_CODES
                    or approval.prompt_message_id is None):
                return False
            if await session.get(YouTubeAccount, telegram_user_id) is None:
                return False
            publication = None
            approval_id = getattr(approval, "id", None)
            if approval_id is not None:
                publication = await session.scalar(select(StoryVideoYouTubePublication).where(
                    StoryVideoYouTubePublication.approval_id == approval_id).with_for_update())
            if publication is not None and publication.state != "failed":
                return False
            approval.status = "queued"
            approval.upload_attempt_count = 0
            approval.upload_claim_token = None
            approval.upload_lease_expires_at = None
            approval.next_upload_at = None
            approval.updated_at = text("now()")
            if publication is not None:
                publication.state = "ready"
                publication.updated_at = text("now()")
            return True

    async def renew_youtube_upload_lease(self, approval_id: UUID, claim_token: UUID,
                                         lease_seconds: int) -> bool:
        async with self.sessions() as session, session.begin():
            result = await session.execute(update(StoryVideoYouTubeApproval).where(
                StoryVideoYouTubeApproval.id == approval_id,
                StoryVideoYouTubeApproval.status == "uploading",
                StoryVideoYouTubeApproval.upload_claim_token == claim_token,
            ).values(upload_lease_expires_at=text(f"now() + interval '{int(lease_seconds)} seconds'"),
                     updated_at=text("now()")))
            return result.rowcount == 1

    async def renew_story_video_delivery_lease(self, video_id: UUID, claim_token: UUID, lease_seconds: int) -> bool:
        async with self.sessions() as session, session.begin():
            result = await session.execute(update(StoryVideoJob).where(
                StoryVideoJob.id == video_id, StoryVideoJob.delivery_status == "sending",
                StoryVideoJob.delivery_claim_token == claim_token).values(
                    delivery_lease_expires_at=text(f"now() + interval '{int(lease_seconds)} seconds'"), updated_at=text("now()")))
            return result.rowcount == 1

    async def fail_story_video_delivery(self, video_id: UUID, claim_token: UUID, *, max_attempts: int,
                                        retry_delay_seconds: int, error_code: str) -> str | None:
        async with self.sessions() as session, session.begin():
            job = await session.scalar(select(StoryVideoJob).where(
                StoryVideoJob.id == video_id, StoryVideoJob.delivery_status == "sending",
                StoryVideoJob.delivery_claim_token == claim_token).with_for_update())
            if job is None:
                return None
            final = job.delivery_attempt_count >= max_attempts
            job.delivery_status = "failed" if final else "pending"
            job.error_code = error_code[:128]
            job.delivery_claim_token = None
            job.delivery_lease_expires_at = None
            job.next_delivery_at = None if final else text(f"now() + interval '{max(1, int(retry_delay_seconds))} seconds'")
            job.updated_at = text("now()")
            return job.delivery_status

    async def fail_story_audio_generation(
        self, audio_id: UUID, claim_token: UUID, *, max_attempts: int,
        retry_delay_seconds: int, error_code: str,
    ) -> str | None:
        async with self.sessions() as session, session.begin():
            audio = await session.scalar(
                select(StoryAudioAsset)
                .where(
                    StoryAudioAsset.id == audio_id,
                    StoryAudioAsset.generation_status == "generating",
                    StoryAudioAsset.generation_claim_token == claim_token,
                )
                .with_for_update()
            )
            if audio is None:
                return None
            final = audio.generation_attempt_count >= max_attempts
            audio.generation_status = "failed" if final else "pending"
            audio.generation_error_code = error_code[:128]
            audio.generation_claim_token = None
            audio.generation_lease_expires_at = None
            audio.next_generation_at = None if final else text(
                f"now() + interval '{max(1, int(retry_delay_seconds))} seconds'"
            )
            audio.updated_at = text("now()")
            return audio.generation_status

    async def set_story_audio_status_message(self, audio_id: UUID, message_id: int) -> bool:
        async with self.sessions() as session, session.begin():
            result = await session.execute(
                update(StoryAudioAsset)
                .where(StoryAudioAsset.id == audio_id)
                .values(status_message_id=message_id, updated_at=text("now()"))
            )
            return result.rowcount == 1

    async def claim_next_story_audio_delivery(
        self, worker_id: str, lease_seconds: int, max_attempts: int
    ) -> StoryAudioWorkItem | None:
        async with self.sessions() as session, session.begin():
            await session.execute(
                update(StoryAudioAsset)
                .where(
                    StoryAudioAsset.generation_status == "completed",
                    StoryAudioAsset.delivery_status == "sending",
                    StoryAudioAsset.delivery_lease_expires_at <= text("now()"),
                    StoryAudioAsset.delivery_attempt_count >= max_attempts,
                )
                .values(
                    delivery_status="failed", delivery_claim_token=None,
                    delivery_lease_expires_at=None,
                    delivery_error_code="delivery_interrupted_at_attempt_limit",
                    updated_at=text("now()"),
                )
            )
            row = await session.execute(
                select(StoryAudioAsset, StoryJob)
                .join(StoryJob, StoryJob.id == StoryAudioAsset.story_job_id)
                .where(
                    StoryJob.status == "completed",
                    StoryJob.delivery_status == "sent",
                    StoryAudioAsset.generation_status == "completed",
                    StoryAudioAsset.delivery_attempt_count < max_attempts,
                    or_(
                        and_(
                            StoryAudioAsset.delivery_status == "pending",
                            or_(StoryAudioAsset.next_delivery_at.is_(None), StoryAudioAsset.next_delivery_at <= text("now()")),
                        ),
                        and_(
                            StoryAudioAsset.delivery_status == "sending",
                            StoryAudioAsset.delivery_lease_expires_at <= text("now()"),
                        ),
                    ),
                )
                .order_by(StoryAudioAsset.created_at)
                .with_for_update(skip_locked=True, of=StoryAudioAsset)
                .limit(1)
            )
            pair = row.first()
            if pair is None:
                return None
            audio, story = pair
            token = uuid4()
            audio.delivery_status = "sending"
            audio.delivery_attempt_count += 1
            audio.delivery_claim_token = token
            audio.delivery_lease_expires_at = text(f"now() + interval '{int(lease_seconds)} seconds'")
            audio.next_delivery_at = None
            audio.delivery_error_code = None
            audio.updated_at = text("now()")
            return StoryAudioWorkItem(
                audio_id=audio.id, story_job_id=story.id, claim_token=token,
                telegram_user_id=story.telegram_user_id,
                chat_id=story.chat_id, story_text="", genre=story.genre,
                emotion_analysis=story.emotion_analysis,
                generation_attempt_count=audio.generation_attempt_count,
                delivery_attempt_count=audio.delivery_attempt_count,
                audio_path=audio.audio_path,
                telegram_file_id=audio.telegram_file_id,
                status_message_id=audio.status_message_id,
            )

    async def complete_story_audio_delivery(
        self, audio_id: UUID, claim_token: UUID, *, telegram_file_id: str | None
    ) -> bool:
        async with self.sessions() as session, session.begin():
            result = await session.execute(
                update(StoryAudioAsset)
                .where(
                    StoryAudioAsset.id == audio_id,
                    StoryAudioAsset.delivery_status == "sending",
                    StoryAudioAsset.delivery_claim_token == claim_token,
                )
                .values(
                    delivery_status="sent", telegram_file_id=telegram_file_id,
                    delivery_claim_token=None, delivery_lease_expires_at=None,
                    delivery_error_code=None, updated_at=text("now()"),
                )
            )
            return result.rowcount == 1

    async def fail_story_audio_delivery(
        self, audio_id: UUID, claim_token: UUID, *, max_attempts: int,
        retry_delay_seconds: int, error_code: str,
    ) -> str | None:
        async with self.sessions() as session, session.begin():
            audio = await session.scalar(
                select(StoryAudioAsset)
                .where(
                    StoryAudioAsset.id == audio_id,
                    StoryAudioAsset.delivery_status == "sending",
                    StoryAudioAsset.delivery_claim_token == claim_token,
                )
                .with_for_update()
            )
            if audio is None:
                return None
            final = audio.delivery_attempt_count >= max_attempts
            audio.delivery_status = "failed" if final else "pending"
            audio.delivery_error_code = error_code[:128]
            audio.delivery_claim_token = None
            audio.delivery_lease_expires_at = None
            audio.next_delivery_at = None if final else text(
                f"now() + interval '{max(1, int(retry_delay_seconds))} seconds'"
            )
            audio.updated_at = text("now()")
            return audio.delivery_status

    async def claim_story_audio_completion_notice(self) -> StoryAudioNotice | None:
        async with self.sessions() as session, session.begin():
            row = await session.execute(
                select(StoryAudioAsset, StoryJob)
                .join(StoryJob, StoryJob.id == StoryAudioAsset.story_job_id)
                .where(
                    StoryAudioAsset.delivery_status == "sent",
                    StoryAudioAsset.completion_notice_claimed.is_(False),
                )
                .order_by(StoryAudioAsset.updated_at)
                .with_for_update(skip_locked=True, of=StoryAudioAsset)
                .limit(1)
            )
            pair = row.first()
            if pair is None:
                return None
            audio, story = pair
            audio.completion_notice_claimed = True
            audio.updated_at = text("now()")
            return StoryAudioNotice(audio.id, story.chat_id, audio.generation_status, audio.delivery_status)

    async def mark_story_audio_completion_notice_sent(self, audio_id: UUID) -> None:
        async with self.sessions() as session, session.begin():
            await session.execute(
                update(StoryAudioAsset)
                .where(StoryAudioAsset.id == audio_id, StoryAudioAsset.completion_notice_claimed.is_(True))
                .values(completion_notice_sent=True, updated_at=text("now()"))
            )

    async def claim_story_audio_failure_notice(self) -> StoryAudioNotice | None:
        async with self.sessions() as session, session.begin():
            row = await session.execute(
                select(StoryAudioAsset, StoryJob)
                .join(StoryJob, StoryJob.id == StoryAudioAsset.story_job_id)
                .where(
                    or_(StoryAudioAsset.generation_status == "failed", StoryAudioAsset.delivery_status == "failed"),
                    StoryAudioAsset.failure_notice_claimed.is_(False),
                )
                .order_by(StoryAudioAsset.updated_at)
                .with_for_update(skip_locked=True, of=StoryAudioAsset)
                .limit(1)
            )
            pair = row.first()
            if pair is None:
                return None
            audio, story = pair
            audio.failure_notice_claimed = True
            audio.updated_at = text("now()")
            return StoryAudioNotice(audio.id, story.chat_id, audio.generation_status, audio.delivery_status)
