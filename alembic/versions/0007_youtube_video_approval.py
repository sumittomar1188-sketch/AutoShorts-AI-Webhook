"""Add per-video YouTube consent, upload state, and encrypted channel credentials."""

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql


revision = "0007_youtube_video_approval"
down_revision = "0006_story_video_jobs"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "youtube_accounts",
        sa.Column("telegram_user_id", sa.BigInteger(), primary_key=True),
        sa.Column("channel_id", sa.String(128), nullable=False),
        sa.Column("channel_title", sa.String(255), nullable=False),
        sa.Column("encrypted_refresh_token", sa.Text(), nullable=False),
        sa.Column("scopes", sa.Text()),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
    )
    op.create_table(
        "story_video_youtube_approvals",
        sa.Column("id", postgresql.UUID(as_uuid=True), primary_key=True),
        sa.Column("video_job_id", postgresql.UUID(as_uuid=True),
                  sa.ForeignKey("story_video_jobs.id", ondelete="RESTRICT"), nullable=False),
        sa.Column("telegram_user_id", sa.BigInteger(), nullable=False),
        sa.Column("chat_id", sa.BigInteger(), nullable=False),
        sa.Column("mp4_path", sa.Text(), nullable=False),
        sa.Column("status", sa.String(24), server_default="awaiting_consent", nullable=False),
        sa.Column("prompt_message_id", sa.BigInteger()),
        sa.Column("prompt_attempt_count", sa.Integer(), server_default="0", nullable=False),
        sa.Column("prompt_claim_token", postgresql.UUID(as_uuid=True), unique=True),
        sa.Column("prompt_lease_expires_at", sa.DateTime(timezone=True)),
        sa.Column("next_prompt_at", sa.DateTime(timezone=True)),
        sa.Column("oauth_state_hash", sa.String(64), unique=True),
        sa.Column("oauth_state_expires_at", sa.DateTime(timezone=True)),
        sa.Column("resumable_session_encrypted", sa.Text()),
        sa.Column("upload_attempt_count", sa.Integer(), server_default="0", nullable=False),
        sa.Column("upload_claim_token", postgresql.UUID(as_uuid=True), unique=True),
        sa.Column("upload_lease_expires_at", sa.DateTime(timezone=True)),
        sa.Column("next_upload_at", sa.DateTime(timezone=True)),
        sa.Column("youtube_video_id", sa.String(128)),
        sa.Column("error_code", sa.String(128)),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.CheckConstraint(
            "status IN ('awaiting_consent', 'denied', 'oauth_pending', 'queued', 'uploading', 'uploaded', 'failed', 'unavailable')",
            name="ck_story_video_youtube_status",
        ),
        sa.CheckConstraint("prompt_attempt_count >= 0 AND upload_attempt_count >= 0", name="ck_youtube_attempts"),
        sa.UniqueConstraint("video_job_id", name="uq_story_video_youtube_video"),
    )
    op.create_index("ix_youtube_prompt_claim", "story_video_youtube_approvals",
                    ["status", "next_prompt_at", "prompt_lease_expires_at"])
    op.create_index("ix_youtube_upload_claim", "story_video_youtube_approvals",
                    ["status", "next_upload_at", "upload_lease_expires_at"])


def downgrade() -> None:
    op.drop_index("ix_youtube_upload_claim", table_name="story_video_youtube_approvals")
    op.drop_index("ix_youtube_prompt_claim", table_name="story_video_youtube_approvals")
    op.drop_table("story_video_youtube_approvals")
    op.drop_table("youtube_accounts")
