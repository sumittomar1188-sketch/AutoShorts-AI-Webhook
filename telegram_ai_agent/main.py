"""Local FastAPI webhook entry point."""

import asyncio
import logging
import sys

if sys.platform == "win32":
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())

from sqlalchemy.exc import SQLAlchemyError
import uvicorn

from telegram_ai_agent.config import get_settings
from telegram_ai_agent.observability import SafeStructuredFormatter, log_context, safe_database_error_fields
from telegram_ai_agent.stories.audio import release_closed_genai_client_refs_after_loop
from telegram_ai_agent.webhook import create_app


def psycopg_loop_factory(use_subprocess: bool = False) -> asyncio.AbstractEventLoop:
    """Give Uvicorn a Windows-compatible loop for psycopg's async saver."""
    del use_subprocess  # Uvicorn supplies this argument to every custom loop factory.
    return asyncio.SelectorEventLoop()


def main() -> None:
    settings = get_settings()
    logging.basicConfig(level=settings.log_level.upper())
    logging.getLogger().handlers[0].setFormatter(SafeStructuredFormatter(secrets=(
        settings.telegram_bot_token.get_secret_value(),
        settings.groq_api_key.get_secret_value(),
        settings.tavily_api_key.get_secret_value(),
        settings.database_url.get_secret_value(),
        *([settings.telegram_webhook_secret.get_secret_value()]
          if settings.telegram_webhook_secret is not None else []),
        *([settings.gemini_api_key.get_secret_value()]
          if settings.gemini_api_key is not None else []),
        *([settings.cloudflare_api_token.get_secret_value()]
          if settings.cloudflare_api_token is not None else []),
        *([settings.r2_access_key_id.get_secret_value(), settings.r2_secret_access_key.get_secret_value()]
          if settings.r2_enabled else []),
    )))
    # Telegram Bot API URLs contain the bot token.
    logging.getLogger("httpx").setLevel(logging.WARNING)
    try:
        uvicorn.run(
            create_app(settings),
            host=settings.webhook_host,
            port=settings.webhook_port,
            loop="telegram_ai_agent.main:psycopg_loop_factory",
            access_log=False,
            log_config=None,
        )
    except Exception as exc:
        fields = (safe_database_error_fields(exc) if isinstance(exc, SQLAlchemyError)
                  else {"exception_class": type(exc).__name__})
        logging.getLogger(__name__).critical(
            "Webhook application stopped after an unhandled runtime failure",
            extra=log_context(**fields),
        )
        raise SystemExit(f"Application stopped ({type(exc).__name__}); see sanitized logs.") from None
    finally:
        release_closed_genai_client_refs_after_loop()


if __name__ == "__main__":
    main()
