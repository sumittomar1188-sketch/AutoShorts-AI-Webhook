"""Add durable Story Studio sessions and jobs."""

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

revision = "0003_story_jobs"
down_revision = "0002_update_processing"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "story_studio_sessions",
        sa.Column("telegram_user_id", sa.BigInteger(), primary_key=True),
        sa.Column("chat_id", sa.BigInteger(), nullable=False),
        sa.Column("stage", sa.String(32), nullable=False),
        sa.Column("genre", sa.String(64)),
        sa.Column("idea", sa.Text()),
        sa.Column("updated_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
    )
    op.create_table(
        "story_jobs",
        sa.Column("id", postgresql.UUID(as_uuid=True), primary_key=True),
        sa.Column("telegram_user_id", sa.BigInteger(), nullable=False),
        sa.Column("chat_id", sa.BigInteger(), nullable=False),
        sa.Column("request_update_id", sa.BigInteger(), nullable=False, unique=True),
        sa.Column("checkpoint_thread_id", sa.String(80), nullable=False, unique=True),
        sa.Column("original_request", sa.Text(), nullable=False),
        sa.Column("topic", sa.Text(), nullable=False),
        sa.Column("genre", sa.String(64), nullable=False),
        sa.Column("language", sa.String(16), nullable=False),
        sa.Column("tone", sa.String(128)),
        sa.Column("additional_instructions", sa.Text()),
        sa.Column("status", sa.String(20), server_default="queued", nullable=False),
        sa.Column("generated_story", sa.Text()),
        sa.Column("estimated_duration_seconds", sa.Integer()),
        sa.Column("emotion_analysis", postgresql.JSONB()),
        sa.Column("error_code", sa.String(128)),
        sa.Column("attempt_count", sa.Integer(), server_default="0", nullable=False),
        sa.Column("cancel_requested", sa.Boolean(), server_default=sa.text("false"), nullable=False),
        sa.Column("claimed_by", sa.String(80)),
        sa.Column("lease_expires_at", sa.DateTime(timezone=True)),
        sa.Column("delivery_status", sa.String(20), server_default="pending", nullable=False),
        sa.Column("progress_message_id", sa.BigInteger()),
        sa.Column("completed_at", sa.DateTime(timezone=True)),
        sa.Column("delivered_at", sa.DateTime(timezone=True)),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.CheckConstraint(
            "status IN ('queued', 'running', 'completed', 'failed', 'cancelled')",
            name="ck_story_jobs_status",
        ),
        sa.CheckConstraint(
            "delivery_status IN ('pending', 'sending', 'sent', 'failed')",
            name="ck_story_jobs_delivery_status",
        ),
    )
    op.create_index("ix_story_jobs_claim", "story_jobs", ["status", "lease_expires_at", "created_at"])


def downgrade() -> None:
    op.drop_index("ix_story_jobs_claim", table_name="story_jobs")
    op.drop_table("story_jobs")
    op.drop_table("story_studio_sessions")
