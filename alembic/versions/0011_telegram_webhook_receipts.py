"""Add durable receipts for all Telegram webhook update types."""

from alembic import op
import sqlalchemy as sa

revision = "0011_telegram_webhook_receipts"
down_revision = "0010_story_media_objects"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "telegram_webhook_receipts",
        sa.Column("telegram_update_id", sa.BigInteger(), primary_key=True),
        sa.Column("status", sa.String(length=20), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.CheckConstraint(
            "status IN ('processing', 'failed', 'completed')",
            name="ck_telegram_webhook_receipt_status",
        ),
    )


def downgrade() -> None:
    op.drop_table("telegram_webhook_receipts")
