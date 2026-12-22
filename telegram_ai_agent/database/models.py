from datetime import datetime
from uuid import UUID, uuid4

from sqlalchemy import BigInteger, Boolean, CheckConstraint, DateTime, Float, ForeignKey, Index, Integer, String, Text, UniqueConstraint, func, text
from sqlalchemy.dialects.postgresql import JSONB, UUID as PG_UUID
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


class Base(DeclarativeBase):
    pass


class User(Base):
    __tablename__ = "users"
    __table_args__ = (UniqueConstraint("telegram_user_id", name="uq_users_telegram_user_id"),)

    id: Mapped[UUID] = mapped_column(PG_UUID(as_uuid=True), primary_key=True, default=uuid4)
    telegram_user_id: Mapped[int] = mapped_column(BigInteger, nullable=False)
    username: Mapped[str | None] = mapped_column(String(255))
    first_name: Mapped[str | None] = mapped_column(String(255))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now(), nullable=False)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now(), onupdate=func.now(), nullable=False)
    conversations: Mapped[list["Conversation"]] = relationship(back_populates="user", cascade="all, delete-orphan")


class Conversation(Base):
    __tablename__ = "conversations"
    __table_args__ = (
        Index("uq_conversations_one_active_per_user", "user_id", unique=True, postgresql_where=text("is_active")),
        Index("ix_conversations_user_updated", "user_id", "updated_at"),
        UniqueConstraint("thread_id", name="uq_conversations_thread_id"),
    )

    id: Mapped[UUID] = mapped_column(PG_UUID(as_uuid=True), primary_key=True, default=uuid4)
    user_id: Mapped[UUID] = mapped_column(PG_UUID(as_uuid=True), ForeignKey("users.id", ondelete="CASCADE"), nullable=False)
    thread_id: Mapped[str] = mapped_column(String(36), nullable=False, default=lambda: str(uuid4()))
    title: Mapped[str | None] = mapped_column(String(255))
    is_active: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True, server_default=text("true"))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now(), nullable=False)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now(), onupdate=func.now(), nullable=False)
    user: Mapped[User] = relationship(back_populates="conversations")
    messages: Mapped[list["Message"]] = relationship(back_populates="conversation", cascade="all, delete-orphan")


class Message(Base):
    __tablename__ = "messages"
    __table_args__ = (
        CheckConstraint("role IN ('user', 'assistant')", name="ck_messages_role"),
        UniqueConstraint("telegram_update_id", name="uq_messages_telegram_update_id"),
        UniqueConstraint("in_reply_to_update_id", name="uq_messages_in_reply_to_update_id"),
        Index("ix_messages_conversation_created", "conversation_id", "created_at"),
    )

    id: Mapped[UUID] = mapped_column(PG_UUID(as_uuid=True), primary_key=True, default=uuid4)
    conversation_id: Mapped[UUID] = mapped_column(PG_UUID(as_uuid=True), ForeignKey("conversations.id", ondelete="CASCADE"), nullable=False)
    role: Mapped[str] = mapped_column(String(20), nullable=False)
    content: Mapped[str] = mapped_column(Text, nullable=False)
    telegram_update_id: Mapped[int | None] = mapped_column(BigInteger)
    in_reply_to_update_id: Mapped[int | None] = mapped_column(BigInteger)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now(), nullable=False)
    conversation: Mapped[Conversation] = relationship(back_populates="messages")


class TelegramUpdateProcessing(Base):
    """Durable idempotency and recovery state for each Telegram message update."""

    __tablename__ = "telegram_update_processing"
    __table_args__ = (
        CheckConstraint("status IN ('processing', 'failed', 'completed')", name="ck_telegram_update_status"),
    )

    telegram_update_id: Mapped[int] = mapped_column(BigInteger, primary_key=True)
    conversation_id: Mapped[UUID] = mapped_column(
        PG_UUID(as_uuid=True), ForeignKey("conversations.id", ondelete="CASCADE"), nullable=False
    )
    status: Mapped[str] = mapped_column(String(20), nullable=False)
    attempt_count: Mapped[int] = mapped_column(Integer, nullable=False, server_default=text("1"))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now(), nullable=False)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now(), nullable=False)


class TelegramWebhookReceipt(Base):
    """Durable idempotency receipt for every Telegram webhook update type."""

    __tablename__ = "telegram_webhook_receipts"
    __table_args__ = (
        CheckConstraint("status IN ('processing', 'failed', 'completed')", name="ck_telegram_webhook_receipt_status"),
    )

    telegram_update_id: Mapped[int] = mapped_column(BigInteger, primary_key=True)
    status: Mapped[str] = mapped_column(String(20), nullable=False)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now(), nullable=False)


class StoryStudioSession(Base):
    """One interactive Story Studio draft per Telegram user."""

    __tablename__ = "story_studio_sessions"

    telegram_user_id: Mapped[int] = mapped_column(BigInteger, primary_key=True)
    chat_id: Mapped[int] = mapped_column(BigInteger, nullable=False)
    stage: Mapped[str] = mapped_column(String(32), nullable=False)
    genre: Mapped[str | None] = mapped_column(String(64))
    idea: Mapped[str | None] = mapped_column(Text)
    last_update_id: Mapped[int | None] = mapped_column(BigInteger)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now(), onupdate=func.now(), nullable=False)


class StoryJob(Base):
    """Durable, independently checkpointed Story Agent job and delivery state."""

    __tablename__ = "story_jobs"
    __table_args__ = (
        CheckConstraint(
            "status IN ('queued', 'running', 'completed', 'failed', 'cancelled')",
            name="ck_story_jobs_status",
        ),
        CheckConstraint(
            "delivery_status IN ('pending', 'sending', 'sent', 'failed')",
            name="ck_story_jobs_delivery_status",
        ),
        Index("ix_story_jobs_claim", "status", "lease_expires_at", "created_at"),
        Index("ix_story_jobs_delivery_recovery", "delivery_status", "delivery_lease_expires_at", "completed_at"),
    )

    id: Mapped[UUID] = mapped_column(PG_UUID(as_uuid=True), primary_key=True, default=uuid4)
    telegram_user_id: Mapped[int] = mapped_column(BigInteger, nullable=False)
    chat_id: Mapped[int] = mapped_column(BigInteger, nullable=False)
    request_update_id: Mapped[int] = mapped_column(BigInteger, nullable=False, unique=True)
    conversation_id: Mapped[UUID | None] = mapped_column(
        PG_UUID(as_uuid=True), ForeignKey("conversations.id", ondelete="SET NULL")
    )
    checkpoint_thread_id: Mapped[str] = mapped_column(String(80), nullable=False, unique=True)
    original_request: Mapped[str] = mapped_column(Text, nullable=False)
    topic: Mapped[str] = mapped_column(Text, nullable=False)
    genre: Mapped[str] = mapped_column(String(64), nullable=False)
    language: Mapped[str] = mapped_column(String(16), nullable=False)
    tone: Mapped[str | None] = mapped_column(String(128))
    additional_instructions: Mapped[str | None] = mapped_column(Text)
    status: Mapped[str] = mapped_column(String(20), nullable=False, server_default="queued")
    generated_story: Mapped[str | None] = mapped_column(Text)
    estimated_duration_seconds: Mapped[int | None] = mapped_column(Integer)
    emotion_analysis: Mapped[dict | None] = mapped_column(JSONB)
    error_code: Mapped[str | None] = mapped_column(String(128))
    attempt_count: Mapped[int] = mapped_column(Integer, nullable=False, server_default="0")
    cancel_requested: Mapped[bool] = mapped_column(Boolean, nullable=False, server_default=text("false"))
    claimed_by: Mapped[str | None] = mapped_column(String(80))
    claim_token: Mapped[UUID | None] = mapped_column(PG_UUID(as_uuid=True), unique=True)
    lease_expires_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    delivery_status: Mapped[str] = mapped_column(String(20), nullable=False, server_default="pending")
    delivered_chunk_count: Mapped[int] = mapped_column(Integer, nullable=False, server_default="0")
    delivery_chunk_count: Mapped[int | None] = mapped_column(Integer)
    delivery_lease_expires_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    delivery_token: Mapped[UUID | None] = mapped_column(PG_UUID(as_uuid=True), unique=True)
    delivery_error_code: Mapped[str | None] = mapped_column(String(128))
    delivery_notice_sent: Mapped[bool] = mapped_column(Boolean, nullable=False, server_default=text("false"))
    delivery_notice_claimed: Mapped[bool] = mapped_column(Boolean, nullable=False, server_default=text("false"))
    progress_message_id: Mapped[int | None] = mapped_column(BigInteger)
    completed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    delivered_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now(), nullable=False)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now(), onupdate=func.now(), nullable=False)
    audio_asset: Mapped["StoryAudioAsset | None"] = relationship(back_populates="story_job", uselist=False)


class StoryAudioAsset(Base):
    """Durable TTS generation, artifact, and Telegram delivery state for one story."""

    __tablename__ = "story_audio_assets"
    __table_args__ = (
        CheckConstraint(
            "generation_status IN ('pending', 'generating', 'completed', 'failed')",
            name="ck_story_audio_generation_status",
        ),
        CheckConstraint(
            "delivery_status IN ('pending', 'sending', 'sent', 'failed')",
            name="ck_story_audio_delivery_status",
        ),
        CheckConstraint("generation_attempt_count >= 0", name="ck_story_audio_generation_attempts"),
        CheckConstraint("delivery_attempt_count >= 0", name="ck_story_audio_delivery_attempts"),
        CheckConstraint("file_size_bytes IS NULL OR file_size_bytes >= 0", name="ck_story_audio_file_size"),
        CheckConstraint("duration_seconds IS NULL OR duration_seconds >= 0", name="ck_story_audio_duration"),
        Index("ix_story_audio_generation_claim", "generation_status", "next_generation_at", "generation_lease_expires_at"),
        Index("ix_story_audio_delivery_claim", "generation_status", "delivery_status", "next_delivery_at", "delivery_lease_expires_at"),
    )

    id: Mapped[UUID] = mapped_column(PG_UUID(as_uuid=True), primary_key=True, default=uuid4)
    story_job_id: Mapped[UUID] = mapped_column(
        PG_UUID(as_uuid=True), ForeignKey("story_jobs.id", ondelete="RESTRICT"), nullable=False, unique=True
    )
    generation_status: Mapped[str] = mapped_column(String(20), nullable=False, server_default="pending")
    delivery_status: Mapped[str] = mapped_column(String(20), nullable=False, server_default="pending")
    audio_path: Mapped[str | None] = mapped_column(Text)
    audio_format: Mapped[str | None] = mapped_column(String(16))
    mime_type: Mapped[str | None] = mapped_column(String(64))
    duration_seconds: Mapped[float | None] = mapped_column(Float)
    file_size_bytes: Mapped[int | None] = mapped_column(BigInteger)
    voice: Mapped[str] = mapped_column(String(32), nullable=False, server_default="Kore")
    model: Mapped[str] = mapped_column(String(128), nullable=False, server_default="gemini-3.8-flash-tts")
    narration_style: Mapped[dict | None] = mapped_column(JSONB)
    checksum_sha256: Mapped[str | None] = mapped_column(String(64))
    telegram_file_id: Mapped[str | None] = mapped_column(Text)
    status_message_id: Mapped[int | None] = mapped_column(BigInteger)
    generation_attempt_count: Mapped[int] = mapped_column(Integer, nullable=False, server_default="0")
    delivery_attempt_count: Mapped[int] = mapped_column(Integer, nullable=False, server_default="0")
    generation_error_code: Mapped[str | None] = mapped_column(String(128))
    delivery_error_code: Mapped[str | None] = mapped_column(String(128))
    generation_claim_token: Mapped[UUID | None] = mapped_column(PG_UUID(as_uuid=True), unique=True)
    generation_lease_expires_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    delivery_claim_token: Mapped[UUID | None] = mapped_column(PG_UUID(as_uuid=True), unique=True)
    delivery_lease_expires_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    next_generation_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    next_delivery_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    completion_notice_claimed: Mapped[bool] = mapped_column(Boolean, nullable=False, server_default=text("false"))
    completion_notice_sent: Mapped[bool] = mapped_column(Boolean, nullable=False, server_default=text("false"))
    failure_notice_claimed: Mapped[bool] = mapped_column(Boolean, nullable=False, server_default=text("false"))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now(), nullable=False)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now(), onupdate=func.now(), nullable=False)
    story_job: Mapped[StoryJob] = relationship(back_populates="audio_asset")


class StoryVideoJob(Base):
    """Durable, idempotent video render and Telegram delivery state for a story/WAV pair."""

    __tablename__ = "story_video_jobs"
    __table_args__ = (
        CheckConstraint("status IN ('queued', 'running', 'completed', 'failed')", name="ck_story_video_status"),
        CheckConstraint("delivery_status IN ('pending', 'sending', 'sent', 'failed')", name="ck_story_video_delivery_status"),
        CheckConstraint("attempt_count >= 0 AND delivery_attempt_count >= 0", name="ck_story_video_attempts"),
        UniqueConstraint("story_job_id", name="uq_story_video_story"),
        UniqueConstraint("audio_asset_id", name="uq_story_video_audio"),
        Index("ix_story_video_claim", "status", "next_attempt_at", "lease_expires_at", "created_at"),
        Index("ix_story_video_delivery_claim", "status", "delivery_status", "next_delivery_at", "delivery_lease_expires_at"),
    )

    id: Mapped[UUID] = mapped_column(PG_UUID(as_uuid=True), primary_key=True, default=uuid4)
    story_job_id: Mapped[UUID] = mapped_column(PG_UUID(as_uuid=True), ForeignKey("story_jobs.id", ondelete="RESTRICT"), nullable=False)
    audio_asset_id: Mapped[UUID] = mapped_column(PG_UUID(as_uuid=True), ForeignKey("story_audio_assets.id", ondelete="RESTRICT"), nullable=False)
    conversation_id: Mapped[UUID | None] = mapped_column(PG_UUID(as_uuid=True), ForeignKey("conversations.id", ondelete="SET NULL"))
    telegram_user_id: Mapped[int] = mapped_column(BigInteger, nullable=False)
    chat_id: Mapped[int] = mapped_column(BigInteger, nullable=False)
    genre: Mapped[str] = mapped_column(String(64), nullable=False)
    language: Mapped[str] = mapped_column(String(16), nullable=False)
    story_duration_seconds: Mapped[int | None] = mapped_column(Integer)
    audio_duration_seconds: Mapped[float | None] = mapped_column(Float)
    audio_path: Mapped[str] = mapped_column(Text, nullable=False)
    output_path: Mapped[str | None] = mapped_column(Text)
    scene_plan: Mapped[dict | None] = mapped_column(JSONB)
    subtitle_mode: Mapped[str | None] = mapped_column(String(32))
    status: Mapped[str] = mapped_column(String(20), nullable=False, server_default="queued")
    delivery_status: Mapped[str] = mapped_column(String(20), nullable=False, server_default="pending")
    attempt_count: Mapped[int] = mapped_column(Integer, nullable=False, server_default="0")
    delivery_attempt_count: Mapped[int] = mapped_column(Integer, nullable=False, server_default="0")
    error_code: Mapped[str | None] = mapped_column(String(128))
    claim_token: Mapped[UUID | None] = mapped_column(PG_UUID(as_uuid=True), unique=True)
    lease_expires_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    next_attempt_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    delivery_claim_token: Mapped[UUID | None] = mapped_column(PG_UUID(as_uuid=True), unique=True)
    delivery_lease_expires_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    next_delivery_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    telegram_file_id: Mapped[str | None] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now(), nullable=False)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now(), onupdate=func.now(), nullable=False)
    completed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    delivered_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


class YouTubeAccount(Base):
    """Telegram user's verified YouTube channel and encrypted OAuth refresh token."""

    __tablename__ = "youtube_accounts"

    telegram_user_id: Mapped[int] = mapped_column(BigInteger, primary_key=True)
    channel_id: Mapped[str] = mapped_column(String(128), nullable=False)
    channel_title: Mapped[str] = mapped_column(String(255), nullable=False)
    encrypted_refresh_token: Mapped[str] = mapped_column(Text, nullable=False)
    scopes: Mapped[str | None] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now(), nullable=False)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now(), onupdate=func.now(), nullable=False)


class StoryVideoYouTubeApproval(Base):
    """One idempotent YouTube decision/upload state for an already-delivered MP4."""

    __tablename__ = "story_video_youtube_approvals"
    __table_args__ = (
        CheckConstraint(
            "status IN ('awaiting_consent', 'denied', 'oauth_pending', 'queued', 'uploading', 'uploaded', 'failed', 'unavailable')",
            name="ck_story_video_youtube_status",
        ),
        CheckConstraint("prompt_attempt_count >= 0 AND upload_attempt_count >= 0", name="ck_youtube_attempts"),
        UniqueConstraint("video_job_id", name="uq_story_video_youtube_video"),
        Index("ix_youtube_prompt_claim", "status", "next_prompt_at", "prompt_lease_expires_at"),
        Index("ix_youtube_upload_claim", "status", "next_upload_at", "upload_lease_expires_at"),
    )

    id: Mapped[UUID] = mapped_column(PG_UUID(as_uuid=True), primary_key=True, default=uuid4)
    video_job_id: Mapped[UUID] = mapped_column(
        PG_UUID(as_uuid=True), ForeignKey("story_video_jobs.id", ondelete="RESTRICT"), nullable=False
    )
    telegram_user_id: Mapped[int] = mapped_column(BigInteger, nullable=False)
    chat_id: Mapped[int] = mapped_column(BigInteger, nullable=False)
    mp4_path: Mapped[str] = mapped_column(Text, nullable=False)
    status: Mapped[str] = mapped_column(String(24), nullable=False, server_default="awaiting_consent")
    prompt_message_id: Mapped[int | None] = mapped_column(BigInteger)
    prompt_attempt_count: Mapped[int] = mapped_column(Integer, nullable=False, server_default="0")
    prompt_claim_token: Mapped[UUID | None] = mapped_column(PG_UUID(as_uuid=True), unique=True)
    prompt_lease_expires_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    next_prompt_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    oauth_state_hash: Mapped[str | None] = mapped_column(String(64), unique=True)
    oauth_state_expires_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    resumable_session_encrypted: Mapped[str | None] = mapped_column(Text)
    upload_attempt_count: Mapped[int] = mapped_column(Integer, nullable=False, server_default="0")
    upload_claim_token: Mapped[UUID | None] = mapped_column(PG_UUID(as_uuid=True), unique=True)
    upload_lease_expires_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    next_upload_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    youtube_video_id: Mapped[str | None] = mapped_column(String(128))
    error_code: Mapped[str | None] = mapped_column(String(128))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now(), nullable=False)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now(), onupdate=func.now(), nullable=False)


class StoryVideoYouTubePublication(Base):
    """Durable, per-video format selection and derived YouTube asset state."""

    __tablename__ = "story_video_youtube_publications"
    __table_args__ = (
        CheckConstraint("format IS NULL OR format IN ('shorts', 'long')", name="ck_youtube_publication_format"),
        CheckConstraint("state IN ('format_pending', 'queued', 'rendering', 'audience_pending', 'ready', 'uploading', 'published', 'failed')",
                        name="ck_youtube_publication_state"),
        UniqueConstraint("video_job_id", name="uq_youtube_publication_video"),
        UniqueConstraint("approval_id", name="uq_youtube_publication_approval"),
        Index("ix_youtube_publication_claim", "state", "lease_expires_at", "created_at"),
    )
    id: Mapped[UUID] = mapped_column(PG_UUID(as_uuid=True), primary_key=True, default=uuid4)
    approval_id: Mapped[UUID] = mapped_column(PG_UUID(as_uuid=True), ForeignKey("story_video_youtube_approvals.id", ondelete="RESTRICT"), nullable=False)
    video_job_id: Mapped[UUID] = mapped_column(PG_UUID(as_uuid=True), ForeignKey("story_video_jobs.id", ondelete="RESTRICT"), nullable=False)
    telegram_user_id: Mapped[int] = mapped_column(BigInteger, nullable=False)
    chat_id: Mapped[int] = mapped_column(BigInteger, nullable=False)
    format: Mapped[str | None] = mapped_column(String(12))
    state: Mapped[str] = mapped_column(String(24), nullable=False, server_default="format_pending")
    output_path: Mapped[str | None] = mapped_column(Text)
    metadata_json: Mapped[dict | None] = mapped_column(JSONB)
    made_for_kids: Mapped[bool | None] = mapped_column(Boolean)
    attempt_count: Mapped[int] = mapped_column(Integer, nullable=False, server_default="0")
    recovery_attempt_count: Mapped[int] = mapped_column(Integer, nullable=False, server_default="0")
    failure_stage: Mapped[str | None] = mapped_column(String(32))
    lease_token: Mapped[UUID | None] = mapped_column(PG_UUID(as_uuid=True), unique=True)
    lease_expires_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    error_code: Mapped[str | None] = mapped_column(String(128))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now(), nullable=False)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now(), onupdate=func.now(), nullable=False)


class StoryMediaObject(Base):
    """Durable R2 object metadata for canonical WAV and final MP4 assets only."""

    __tablename__ = "story_media_objects"
    __table_args__ = (
        CheckConstraint("media_kind IN ('narration_wav', 'final_video_mp4')", name="ck_story_media_kind"),
        CheckConstraint("status IN ('pending', 'available')", name="ck_story_media_status"),
        CheckConstraint("file_size_bytes >= 0 AND duration_seconds >= 0", name="ck_story_media_dimensions"),
        UniqueConstraint("story_job_id", "media_kind", name="uq_story_media_story_kind"),
        UniqueConstraint("object_key", name="uq_story_media_object_key"),
        Index("ix_story_media_expiry", "status", "expires_at"),
    )

    id: Mapped[UUID] = mapped_column(PG_UUID(as_uuid=True), primary_key=True, default=uuid4)
    story_job_id: Mapped[UUID] = mapped_column(
        PG_UUID(as_uuid=True), ForeignKey("story_jobs.id", ondelete="RESTRICT"), nullable=False
    )
    telegram_user_id: Mapped[int] = mapped_column(BigInteger, nullable=False)
    media_kind: Mapped[str] = mapped_column(String(24), nullable=False)
    object_key: Mapped[str] = mapped_column(Text, nullable=False)
    checksum_sha256: Mapped[str] = mapped_column(String(64), nullable=False)
    file_size_bytes: Mapped[int] = mapped_column(BigInteger, nullable=False)
    duration_seconds: Mapped[float] = mapped_column(Float, nullable=False)
    metadata_json: Mapped[dict | None] = mapped_column(JSONB)
    status: Mapped[str] = mapped_column(String(16), nullable=False, server_default="pending")
    expires_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now(), nullable=False)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now(), onupdate=func.now(), nullable=False)
