import asyncio
import sys

if sys.platform == "win32":
    asyncio.set_event_loop_policy(
        asyncio.WindowsSelectorEventLoopPolicy()
    )


import logging
from sqlalchemy.exc import SQLAlchemyError

from telegram_ai_agent.bot.polling_owner import PollingAlreadyRunning, acquire_polling_owner
from telegram_ai_agent.config import get_settings
from telegram_ai_agent.health_server import HealthServer
from telegram_ai_agent.observability import SafeStructuredFormatter, log_context, safe_database_error_fields
from telegram_ai_agent.stories.audio import release_closed_genai_client_refs_after_loop


def main() -> None:
    settings = get_settings()
    logging.basicConfig(
        level=settings.log_level.upper(),
    )
    logging.getLogger().handlers[0].setFormatter(
        SafeStructuredFormatter(
            secrets=(
                settings.telegram_bot_token.get_secret_value(),
                settings.groq_api_key.get_secret_value(),
                settings.tavily_api_key.get_secret_value(),
                settings.database_url.get_secret_value(),
                *(
                    [settings.cloudflare_api_token.get_secret_value()]
                    if getattr(settings, "cloudflare_api_token", None) is not None else []
                ),
                *(
                    [settings.r2_access_key_id.get_secret_value(), settings.r2_secret_access_key.get_secret_value()]
                    if getattr(settings, "r2_enabled", False) else []
                ),
                    *(
                        [settings.gemini_api_key.get_secret_value()]
                        if getattr(settings, "gemini_api_key", None) is not None else []
                    ),
            )
        )
    )
    # HTTPX logs full request URLs at INFO; Telegram Bot API URLs contain the bot token.
    logging.getLogger("httpx").setLevel(logging.WARNING)
    try:
        polling_owner = acquire_polling_owner(settings.telegram_bot_token.get_secret_value())
    except PollingAlreadyRunning:
        logging.getLogger(__name__).error(
            "Telegram polling owner already active on this host; refusing duplicate polling"
        )
        raise SystemExit("Telegram polling is already active on this host.") from None
    health_server = None
    try:
        health_server = HealthServer(
            HealthServer.configured_port(),
            oauth_callback_port=settings.youtube_oauth_bind_port,
        )
        health_server.start()
        # Keep the AppSail listen-port startup path small enough for its
        # documented ten-second listener deadline; import the heavy bot graph
        # only after the HTTP listener is active.
        from telegram_ai_agent.bot.telegram_app import create_telegram_application

        application = create_telegram_application(settings)
        application.run_polling(allowed_updates=["message", "callback_query"], drop_pending_updates=False)
    except Exception as exc:
        fields = (safe_database_error_fields(exc) if isinstance(exc, SQLAlchemyError)
                  else {"exception_class": type(exc).__name__})
        logging.getLogger(__name__).critical(
            "Application stopped after an unhandled runtime failure",
            extra=log_context(**fields),
        )
        # Avoid Python's default traceback, which can include driver connection
        # keyword dictionaries containing the database password.
        raise SystemExit(f"Application stopped ({type(exc).__name__}); see sanitized logs.") from None
    finally:
        try:
            if health_server is not None:
                health_server.close()
        finally:
            try:
                polling_owner.release()
            finally:
                release_closed_genai_client_refs_after_loop()


if __name__ == "__main__":
    main()
