"""Add durable YouTube format-specific publication state."""
from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

revision = "0008_youtube_publication_formats"
down_revision = "0007_youtube_video_approval"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "story_video_youtube_publications",
        sa.Column("id", postgresql.UUID(as_uuid=True), primary_key=True),
        sa.Column("approval_id", postgresql.UUID(as_uuid=True), sa.ForeignKey("story_video_youtube_approvals.id", ondelete="RESTRICT"), nullable=False),
        sa.Column("video_job_id", postgresql.UUID(as_uuid=True), sa.ForeignKey("story_video_jobs.id", ondelete="RESTRICT"), nullable=False),
        sa.Column("telegram_user_id", sa.BigInteger(), nullable=False),
        sa.Column("chat_id", sa.BigInteger(), nullable=False),
        sa.Column("format", sa.String(12)),
        sa.Column("state", sa.String(24), server_default="format_pending", nullable=False),
        sa.Column("output_path", sa.Text()),
        sa.Column("metadata_json", postgresql.JSONB()),
        sa.Column("made_for_kids", sa.Boolean()),
        sa.Column("attempt_count", sa.Integer(), server_default="0", nullable=False),
        sa.Column("lease_token", postgresql.UUID(as_uuid=True), unique=True),
        sa.Column("lease_expires_at", sa.DateTime(timezone=True)),
        sa.Column("error_code", sa.String(128)),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.CheckConstraint("format IS NULL OR format IN ('shorts', 'long')", name="ck_youtube_publication_format"),
        sa.CheckConstraint("state IN ('format_pending', 'queued', 'rendering', 'audience_pending', 'ready', 'failed')", name="ck_youtube_publication_state"),
        sa.UniqueConstraint("video_job_id", name="uq_youtube_publication_video"),
        sa.UniqueConstraint("approval_id", name="uq_youtube_publication_approval"),
    )
    op.create_index("ix_youtube_publication_claim", "story_video_youtube_publications", ["state", "lease_expires_at", "created_at"])


def downgrade() -> None:
    op.drop_index("ix_youtube_publication_claim", table_name="story_video_youtube_publications")
    op.drop_table("story_video_youtube_publications")
