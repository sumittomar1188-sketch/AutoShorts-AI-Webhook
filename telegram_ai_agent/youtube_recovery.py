"""Explicit, one-video recovery for the already-delivered YouTube consent prompt.

This command can create an approval row for a fixed allowlist, or re-arm a prompt
after an operator verifies it was not delivered. It never sends Telegram messages
or uploads to YouTube; the normal worker sends the prompt after activation.
"""

from __future__ import annotations

import argparse
import asyncio
import logging

from sqlalchemy import text
from sqlalchemy.engine import make_url

from telegram_ai_agent.config import get_settings
from telegram_ai_agent.database.connection import create_database_engine, create_session_factory
from telegram_ai_agent.database.repository import Repository, YOUTUBE_RECOVERY_VIDEO_IDS

RECOVERY_VIDEO_IDS = tuple(sorted(str(video_id) for video_id in YOUTUBE_RECOVERY_VIDEO_IDS))
APPLICATION_DATABASE = "telegram_ai_db"
REQUIRED_REVISION = "0007_youtube_video_approval"


def validate_recovery_target(video_job_id: str, database_url: str) -> None:
    if video_job_id not in RECOVERY_VIDEO_IDS:
        raise ValueError("recovery command is restricted to explicitly authorized video jobs")
    database = make_url(database_url).database
    if database != APPLICATION_DATABASE:
        raise ValueError("recovery command is restricted to the application database")


async def _recover(video_job_id: str, *, rearm_prompt: bool = False) -> str:
    settings = get_settings()
    database_url = settings.sqlalchemy_database_url
    validate_recovery_target(video_job_id, database_url)
    engine = create_database_engine(database_url)
    try:
        async with engine.connect() as connection:
            revision = await connection.scalar(text("SELECT version_num FROM alembic_version"))
        if revision != REQUIRED_REVISION:
            raise ValueError("database must be at migration 0007 before exact recovery")
        repository = Repository(create_session_factory(engine))
        if rearm_prompt:
            return await repository.rearm_exact_youtube_consent_prompt(video_job_id)
        return await repository.recover_exact_youtube_approval(video_job_id)
    finally:
        await engine.dispose()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video-job-id", required=True, choices=RECOVERY_VIDEO_IDS)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--apply-exact-recovery", action="store_true")
    action.add_argument("--rearm-consent-prompt", action="store_true")
    parser.add_argument(
        "--confirmed-prompt-not-delivered", action="store_true",
        help="Required with --rearm-consent-prompt after manually checking the original Telegram chat.",
    )
    arguments = parser.parse_args()
    if arguments.rearm_consent_prompt and not arguments.confirmed_prompt_not_delivered:
        parser.error("--rearm-consent-prompt requires --confirmed-prompt-not-delivered")
    if arguments.apply_exact_recovery and arguments.confirmed_prompt_not_delivered:
        parser.error("--confirmed-prompt-not-delivered is only valid when rearming a prompt")
    try:
        result = asyncio.run(_recover(arguments.video_job_id, rearm_prompt=arguments.rearm_consent_prompt))
    except Exception as exc:
        logging.getLogger(__name__).error(
            "Exact YouTube video recovery was not completed",
            extra={"exception_class": type(exc).__name__},
        )
        raise SystemExit("Recovery stopped safely; review sanitized application logs and prerequisites.") from None
    print(f"Exact YouTube approval recovery: {result}")


if __name__ == "__main__":
    main()
