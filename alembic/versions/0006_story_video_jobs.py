"""Add durable story-to-video queue and story conversation reference."""

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql


revision = "0006_story_video_jobs"
down_revision = "0005_story_audio_assets"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("story_jobs", sa.Column(
        "conversation_id", postgresql.UUID(as_uuid=True),
        sa.ForeignKey("conversations.id", ondelete="SET NULL"), nullable=True,
    ))
    op.create_table(
        "story_video_jobs",
        sa.Column("id", postgresql.UUID(as_uuid=True), primary_key=True),
        sa.Column("story_job_id", postgresql.UUID(as_uuid=True), sa.ForeignKey("story_jobs.id", ondelete="RESTRICT"), nullable=False),
        sa.Column("audio_asset_id", postgresql.UUID(as_uuid=True), sa.ForeignKey("story_audio_assets.id", ondelete="RESTRICT"), nullable=False),
        sa.Column("conversation_id", postgresql.UUID(as_uuid=True), sa.ForeignKey("conversations.id", ondelete="SET NULL")),
        sa.Column("telegram_user_id", sa.BigInteger(), nullable=False),
        sa.Column("chat_id", sa.BigInteger(), nullable=False),
        sa.Column("genre", sa.String(64), nullable=False),
        sa.Column("language", sa.String(16), nullable=False),
        sa.Column("story_duration_seconds", sa.Integer()),
        sa.Column("audio_duration_seconds", sa.Float()),
        sa.Column("audio_path", sa.Text(), nullable=False),
        sa.Column("output_path", sa.Text()),
        sa.Column("scene_plan", postgresql.JSONB()),
        sa.Column("subtitle_mode", sa.String(32)),
        sa.Column("status", sa.String(20), nullable=False, server_default="queued"),
        sa.Column("delivery_status", sa.String(20), nullable=False, server_default="pending"),
        sa.Column("attempt_count", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("delivery_attempt_count", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("error_code", sa.String(128)),
        sa.Column("claim_token", postgresql.UUID(as_uuid=True), unique=True),
        sa.Column("lease_expires_at", sa.DateTime(timezone=True)),
        sa.Column("next_attempt_at", sa.DateTime(timezone=True)),
        sa.Column("delivery_claim_token", postgresql.UUID(as_uuid=True), unique=True),
        sa.Column("delivery_lease_expires_at", sa.DateTime(timezone=True)),
        sa.Column("next_delivery_at", sa.DateTime(timezone=True)),
        sa.Column("telegram_file_id", sa.Text()),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.Column("completed_at", sa.DateTime(timezone=True)),
        sa.Column("delivered_at", sa.DateTime(timezone=True)),
        sa.CheckConstraint("status IN ('queued', 'running', 'completed', 'failed')", name="ck_story_video_status"),
        sa.CheckConstraint("delivery_status IN ('pending', 'sending', 'sent', 'failed')", name="ck_story_video_delivery_status"),
        sa.CheckConstraint("attempt_count >= 0 AND delivery_attempt_count >= 0", name="ck_story_video_attempts"),
        sa.UniqueConstraint("story_job_id", name="uq_story_video_story"),
        sa.UniqueConstraint("audio_asset_id", name="uq_story_video_audio"),
    )
    op.create_index("ix_story_video_claim", "story_video_jobs", ["status", "next_attempt_at", "lease_expires_at", "created_at"])
    op.create_index("ix_story_video_delivery_claim", "story_video_jobs", ["status", "delivery_status", "next_delivery_at", "delivery_lease_expires_at"])


def downgrade() -> None:
    op.drop_index("ix_story_video_delivery_claim", table_name="story_video_jobs")
    op.drop_index("ix_story_video_claim", table_name="story_video_jobs")
    op.drop_table("story_video_jobs")
    op.drop_column("story_jobs", "conversation_id")
