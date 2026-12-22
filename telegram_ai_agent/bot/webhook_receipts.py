"""PostgreSQL-backed idempotency for Telegram webhook deliveries."""

from datetime import timedelta

from sqlalchemy import func, select, text, update
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.ext.asyncio import async_sessionmaker

from telegram_ai_agent.database.models import TelegramWebhookReceipt

RECEIPT_STALE_AFTER = timedelta(minutes=10)


class UpdateAlreadyProcessing(RuntimeError):
    """A concurrent delivery owns this update and may still complete it."""


class WebhookReceipts:
    def __init__(self, sessions: async_sessionmaker):
        self.sessions = sessions

    async def claim(self, update_id: int) -> str:
        async with self.sessions() as session, session.begin():
            # Serialize same-ID deliveries across processes before inspecting status.
            await session.execute(
                text("SELECT pg_advisory_xact_lock(:lock_key)"), {"lock_key": update_id}
            )
            inserted = await session.execute(
                insert(TelegramWebhookReceipt)
                .values(telegram_update_id=update_id, status="processing")
                .on_conflict_do_nothing(index_elements=[TelegramWebhookReceipt.telegram_update_id])
                .returning(TelegramWebhookReceipt.telegram_update_id)
            )
            if inserted.scalar_one_or_none() is not None:
                return "claimed"
            receipt = await session.scalar(
                select(TelegramWebhookReceipt)
                .where(TelegramWebhookReceipt.telegram_update_id == update_id)
                .with_for_update()
            )
            if receipt.status == "completed":
                return "completed"
            if receipt.status == "processing":
                stale_before = func.now() - RECEIPT_STALE_AFTER
                if receipt.updated_at is not None and receipt.updated_at > await session.scalar(select(stale_before)):
                    raise UpdateAlreadyProcessing
            receipt.status = "processing"
            receipt.updated_at = await session.scalar(select(func.now()))
            return "claimed"

    async def finish(self, update_id: int, status: str) -> None:
        async with self.sessions() as session, session.begin():
            await session.execute(
                update(TelegramWebhookReceipt)
                .where(TelegramWebhookReceipt.telegram_update_id == update_id)
                .values(status=status, updated_at=func.now())
            )
