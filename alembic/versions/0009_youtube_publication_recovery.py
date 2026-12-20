"""Add bounded recovery and failure-stage diagnostics for YouTube publications.

Revision ID: 0009_youtube_publication_recovery
Revises: 0008_youtube_publication_formats
"""
from alembic import op
import sqlalchemy as sa

revision = "0009_yt_pub_recovery"
down_revision = "0008_youtube_publication_formats"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.drop_constraint("ck_youtube_publication_state", "story_video_youtube_publications", type_="check")
    op.create_check_constraint(
        "ck_youtube_publication_state",
        "story_video_youtube_publications",
        "state IN ('format_pending', 'queued', 'rendering', 'audience_pending', 'ready', 'uploading', 'published', 'failed')",
    )
    op.add_column(
        "story_video_youtube_publications",
        sa.Column("recovery_attempt_count", sa.Integer(), server_default="0", nullable=False),
    )
    op.add_column(
        "story_video_youtube_publications",
        sa.Column("failure_stage", sa.String(length=32), nullable=True),
    )


def downgrade() -> None:
    op.execute(
        "DO $$ BEGIN IF EXISTS (SELECT 1 FROM story_video_youtube_publications "
        "WHERE state IN ('uploading', 'published')) THEN "
        "RAISE EXCEPTION 'cannot downgrade while publications are uploading or published'; END IF; END $$"
    )
    op.drop_column("story_video_youtube_publications", "failure_stage")
    op.drop_column("story_video_youtube_publications", "recovery_attempt_count")
    op.drop_constraint("ck_youtube_publication_state", "story_video_youtube_publications", type_="check")
    op.create_check_constraint(
        "ck_youtube_publication_state",
        "story_video_youtube_publications",
        "state IN ('format_pending', 'queued', 'rendering', 'audience_pending', 'ready', 'failed')",
    )
