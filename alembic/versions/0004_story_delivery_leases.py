"""Add Story attempt fencing and delivery recovery metadata."""

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

revision = "0004_story_delivery_leases"
down_revision = "0003_story_jobs"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("story_studio_sessions", sa.Column("last_update_id", sa.BigInteger()))
    op.add_column("story_jobs", sa.Column("claim_token", postgresql.UUID(as_uuid=True), nullable=True))
    op.create_unique_constraint("uq_story_jobs_claim_token", "story_jobs", ["claim_token"])
    op.add_column(
        "story_jobs",
        sa.Column("delivered_chunk_count", sa.Integer(), server_default="0", nullable=False),
    )
    op.add_column("story_jobs", sa.Column("delivery_chunk_count", sa.Integer()))
    op.add_column("story_jobs", sa.Column("delivery_lease_expires_at", sa.DateTime(timezone=True)))
    op.add_column("story_jobs", sa.Column("delivery_token", postgresql.UUID(as_uuid=True), nullable=True))
    op.create_unique_constraint("uq_story_jobs_delivery_token", "story_jobs", ["delivery_token"])
    op.add_column("story_jobs", sa.Column("delivery_error_code", sa.String(128)))
    op.add_column(
        "story_jobs",
        sa.Column("delivery_notice_sent", sa.Boolean(), server_default=sa.text("false"), nullable=False),
    )
    op.add_column(
        "story_jobs",
        sa.Column("delivery_notice_claimed", sa.Boolean(), server_default=sa.text("false"), nullable=False),
    )
    op.create_index(
        "ix_story_jobs_delivery_recovery",
        "story_jobs",
        ["delivery_status", "delivery_lease_expires_at", "completed_at"],
    )


def downgrade() -> None:
    op.drop_index("ix_story_jobs_delivery_recovery", table_name="story_jobs")
    op.drop_column("story_jobs", "delivery_notice_claimed")
    op.drop_column("story_jobs", "delivery_notice_sent")
    op.drop_column("story_jobs", "delivery_error_code")
    op.drop_constraint("uq_story_jobs_delivery_token", "story_jobs", type_="unique")
    op.drop_column("story_jobs", "delivery_token")
    op.drop_column("story_jobs", "delivery_lease_expires_at")
    op.drop_column("story_jobs", "delivery_chunk_count")
    op.drop_column("story_jobs", "delivered_chunk_count")
    op.drop_constraint("uq_story_jobs_claim_token", "story_jobs", type_="unique")
    op.drop_column("story_jobs", "claim_token")
    op.drop_column("story_studio_sessions", "last_update_id")
