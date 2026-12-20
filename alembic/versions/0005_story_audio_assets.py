"""Add durable Story Agent audio artifacts and TTS queue state."""

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql


revision = "0005_story_audio_assets"
down_revision = "0004_story_delivery_leases"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "story_audio_assets",
        sa.Column("id", postgresql.UUID(as_uuid=True), primary_key=True),
        sa.Column(
            "story_job_id",
            postgresql.UUID(as_uuid=True),
            sa.ForeignKey("story_jobs.id", ondelete="RESTRICT"),
            nullable=False,
            unique=True,
        ),
        sa.Column("generation_status", sa.String(20), nullable=False, server_default="pending"),
        sa.Column("delivery_status", sa.String(20), nullable=False, server_default="pending"),
        sa.Column("audio_path", sa.Text()),
        sa.Column("audio_format", sa.String(16)),
        sa.Column("mime_type", sa.String(64)),
        sa.Column("duration_seconds", sa.Float()),
        sa.Column("file_size_bytes", sa.BigInteger()),
        sa.Column("voice", sa.String(32), nullable=False, server_default="Kore"),
        sa.Column("model", sa.String(128), nullable=False, server_default="gemini-3.8-flash-tts"),
        sa.Column("narration_style", postgresql.JSONB()),
        sa.Column("checksum_sha256", sa.String(64)),
        sa.Column("telegram_file_id", sa.Text()),
        sa.Column("status_message_id", sa.BigInteger()),
        sa.Column("generation_attempt_count", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("delivery_attempt_count", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("generation_error_code", sa.String(128)),
        sa.Column("delivery_error_code", sa.String(128)),
        sa.Column("generation_claim_token", postgresql.UUID(as_uuid=True), unique=True),
        sa.Column("generation_lease_expires_at", sa.DateTime(timezone=True)),
        sa.Column("delivery_claim_token", postgresql.UUID(as_uuid=True), unique=True),
        sa.Column("delivery_lease_expires_at", sa.DateTime(timezone=True)),
        sa.Column("next_generation_at", sa.DateTime(timezone=True)),
        sa.Column("next_delivery_at", sa.DateTime(timezone=True)),
        sa.Column("completion_notice_claimed", sa.Boolean(), nullable=False, server_default=sa.text("false")),
        sa.Column("completion_notice_sent", sa.Boolean(), nullable=False, server_default=sa.text("false")),
        sa.Column("failure_notice_claimed", sa.Boolean(), nullable=False, server_default=sa.text("false")),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.CheckConstraint(
            "generation_status IN ('pending', 'generating', 'completed', 'failed')",
            name="ck_story_audio_generation_status",
        ),
        sa.CheckConstraint(
            "delivery_status IN ('pending', 'sending', 'sent', 'failed')",
            name="ck_story_audio_delivery_status",
        ),
        sa.CheckConstraint("generation_attempt_count >= 0", name="ck_story_audio_generation_attempts"),
        sa.CheckConstraint("delivery_attempt_count >= 0", name="ck_story_audio_delivery_attempts"),
        sa.CheckConstraint("file_size_bytes IS NULL OR file_size_bytes >= 0", name="ck_story_audio_file_size"),
        sa.CheckConstraint("duration_seconds IS NULL OR duration_seconds >= 0", name="ck_story_audio_duration"),
    )
    op.create_index(
        "ix_story_audio_generation_claim",
        "story_audio_assets",
        ["generation_status", "next_generation_at", "generation_lease_expires_at"],
    )
    op.create_index(
        "ix_story_audio_delivery_claim",
        "story_audio_assets",
        ["generation_status", "delivery_status", "next_delivery_at", "delivery_lease_expires_at"],
    )


def downgrade() -> None:
    op.drop_index("ix_story_audio_delivery_claim", table_name="story_audio_assets")
    op.drop_index("ix_story_audio_generation_claim", table_name="story_audio_assets")
    op.drop_table("story_audio_assets")
