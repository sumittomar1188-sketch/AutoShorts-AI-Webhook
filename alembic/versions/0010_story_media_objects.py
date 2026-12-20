"""Store durable R2 metadata for canonical story media.

Revision ID: 0010_story_media_objects
Revises: 0009_yt_pub_recovery

This is additive. Existing local paths and all story/audio/video records remain
untouched; the table records object keys and checksums, never file contents.
"""
from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

revision = "0010_story_media_objects"
down_revision = "0009_yt_pub_recovery"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "story_media_objects",
        sa.Column("id", postgresql.UUID(as_uuid=True), primary_key=True, nullable=False),
        sa.Column("story_job_id", postgresql.UUID(as_uuid=True),
                  sa.ForeignKey("story_jobs.id", ondelete="RESTRICT"), nullable=False),
        sa.Column("telegram_user_id", sa.BigInteger(), nullable=False),
        sa.Column("media_kind", sa.String(24), nullable=False),
        sa.Column("object_key", sa.Text(), nullable=False),
        sa.Column("checksum_sha256", sa.String(64), nullable=False),
        sa.Column("file_size_bytes", sa.BigInteger(), nullable=False),
        sa.Column("duration_seconds", sa.Float(), nullable=False),
        sa.Column("metadata_json", postgresql.JSONB(), nullable=True),
        sa.Column("status", sa.String(16), server_default="pending", nullable=False),
        sa.Column("expires_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.CheckConstraint("media_kind IN ('narration_wav', 'final_video_mp4')", name="ck_story_media_kind"),
        sa.CheckConstraint("status IN ('pending', 'available')", name="ck_story_media_status"),
        sa.CheckConstraint("file_size_bytes >= 0 AND duration_seconds >= 0", name="ck_story_media_dimensions"),
        sa.UniqueConstraint("story_job_id", "media_kind", name="uq_story_media_story_kind"),
        sa.UniqueConstraint("object_key", name="uq_story_media_object_key"),
    )
    op.create_index("ix_story_media_expiry", "story_media_objects", ["status", "expires_at"])


def downgrade() -> None:
    op.drop_index("ix_story_media_expiry", table_name="story_media_objects")
    op.drop_table("story_media_objects")
