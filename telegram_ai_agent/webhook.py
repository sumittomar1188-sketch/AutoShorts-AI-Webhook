"""FastAPI Telegram webhook application and explicit PTB lifecycle."""

import hmac
import json
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request, Response
import httpx
from telegram import Update

from telegram_ai_agent.bot.telegram_app import create_telegram_application
from telegram_ai_agent.bot.webhook_receipts import UpdateAlreadyProcessing, WebhookReceipts
from telegram_ai_agent.config import Settings, get_settings
from telegram_ai_agent.health_server import is_ready, mark_ready

logger = logging.getLogger(__name__)
MAX_WEBHOOK_BODY_BYTES = 1_048_576


async def _proxy_youtube_oauth_callback(port: int, path: str, query: str) -> httpx.Response:
    target = f"http://127.0.0.1:{port}{path}"
    if query:
        target += "?" + query
    async with httpx.AsyncClient(timeout=8.0, follow_redirects=False) as client:
        return await client.get(target)


def _build_telegram_webhook_url(settings: Settings) -> str:
    base_url = getattr(settings, "telegram_webhook_url", None)
    if not base_url:
        raise ValueError("TELEGRAM_WEBHOOK_URL must be configured before starting the webhook")
    path = settings.telegram_webhook_path
    return f"{base_url.rstrip('/')}/{path.lstrip('/')}"


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or get_settings()
    webhook_url = _build_telegram_webhook_url(settings)
    secret = settings.telegram_webhook_secret
    if secret is None:
        raise ValueError("TELEGRAM_WEBHOOK_SECRET must be configured before starting the webhook")
    secret_value = secret.get_secret_value()
    if not 1 <= len(secret_value) <= 256 or any(
        not (char.isascii() and (char.isalnum() or char in "_-")) for char in secret_value
    ):
        raise ValueError("TELEGRAM_WEBHOOK_SECRET must use 1-256 letters, digits, underscores or hyphens")

    application = create_telegram_application(settings)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        mark_ready(False)
        initialize_attempted = False
        initialized = False
        started = False
        try:
            initialize_attempted = True
            await application.initialize()
            initialized = True
            # PTB does not invoke these callbacks from manual lifecycle methods.
            await application.post_init(application)
            await application.start()
            started = True
            try:
                registered = await application.bot.set_webhook(
                    url=webhook_url,
                    secret_token=secret_value,
                    drop_pending_updates=False,
                    allowed_updates=Update.ALL_TYPES,
                )
                if not registered:
                    raise RuntimeError("Telegram rejected webhook registration")
                webhook_info = await application.bot.get_webhook_info()
                if webhook_info.url != webhook_url:
                    raise RuntimeError("Telegram webhook verification failed")
            except Exception as exc:
                logger.error(
                    "Telegram webhook registration or verification failed",
                    extra={
                        "operation": "telegram_webhook_registration",
                        "exception_class": type(exc).__name__,
                    },
                )
                raise RuntimeError("Telegram webhook registration or verification failed") from None
            logger.info(
                "Telegram webhook registration verified",
                extra={
                    "operation": "telegram_webhook_registration",
                    "allowed_update_type_count": len(Update.ALL_TYPES),
                    "pending_updates_preserved": True,
                },
            )
            mark_ready(True)
            yield
        finally:
            mark_ready(False)
            try:
                if started:
                    await application.stop()
            finally:
                if initialize_attempted and (initialized or not application.running):
                    await application.shutdown()

    app = FastAPI(title="AutoShorts AI Telegram Webhook", lifespan=lifespan)
    app.state.telegram_application = application
    app.state.settings = settings

    @app.get("/health/live")
    async def health_live():
        return {"status": "live"}

    @app.get("/health/ready")
    async def health_ready():
        if not is_ready():
            raise HTTPException(status_code=503, detail="not ready")
        return {"status": "ready"}

    @app.get("/youtube/oauth/callback")
    async def youtube_oauth_callback(request: Request):
        # Keep the legacy public callback path while the OAuth handler remains
        # bound to its configured loopback listener.
        try:
            upstream = await _proxy_youtube_oauth_callback(
                settings.youtube_oauth_bind_port, request.url.path, request.url.query
            )
        except httpx.HTTPError as exc:
            logger.warning("OAuth callback proxy could not reach local handler",
                           extra={"exception_class": type(exc).__name__})
            raise HTTPException(status_code=503, detail="OAuth callback is temporarily unavailable") from exc
        return Response(content=upstream.content[:65536], status_code=upstream.status_code,
                        media_type=upstream.headers.get("content-type", "text/plain; charset=utf-8"))

    @app.post(settings.telegram_webhook_path)
    async def telegram_webhook(request: Request):
        if not is_ready():
            raise HTTPException(status_code=503, detail="not ready")
        supplied_secret = request.headers.get("X-Telegram-Bot-Api-Secret-Token", "")
        if not hmac.compare_digest(supplied_secret, secret_value):
            raise HTTPException(status_code=403, detail="forbidden")

        chunks = []
        body_size = 0
        async for chunk in request.stream():
            body_size += len(chunk)
            if body_size > MAX_WEBHOOK_BODY_BYTES:
                raise HTTPException(status_code=400, detail="invalid update payload")
            chunks.append(chunk)
        if not body_size:
            raise HTTPException(status_code=400, detail="invalid update payload")
        try:
            payload = json.loads(b"".join(chunks))
            if not isinstance(payload, dict) or isinstance(payload.get("update_id"), bool):
                raise ValueError("invalid update object")
            update_id = payload.get("update_id")
            if not isinstance(update_id, int) or update_id < 0:
                raise ValueError("invalid update ID")
            update = Update.de_json(payload, application.bot)
        except (ValueError, TypeError, KeyError, json.JSONDecodeError) as exc:
            raise HTTPException(status_code=400, detail="invalid update payload") from exc

        try:
            receipts = WebhookReceipts(application.bot_data["session_factory"])
            claim = await receipts.claim(update_id)
        except UpdateAlreadyProcessing as exc:
            raise HTTPException(status_code=503, detail="update is being processed") from exc
        except Exception as exc:
            logger.error("Telegram webhook receipt claim failed", extra={"exception_class": type(exc).__name__})
            raise HTTPException(status_code=503, detail="temporarily unavailable") from exc
        if claim == "completed":
            return Response(status_code=200)

        try:
            failed_ids = application.bot_data.setdefault("failed_webhook_update_ids", set())
            failed_ids.discard(update_id)
            await application.process_update(update)
            if update_id in failed_ids:
                failed_ids.discard(update_id)
                raise RuntimeError("Telegram update handler failed")
        except Exception as exc:
            try:
                await receipts.finish(update_id, "failed")
            except Exception as receipt_exc:
                logger.error("Telegram webhook failure state could not be saved",
                             extra={"exception_class": type(receipt_exc).__name__})
            logger.error("Telegram update handler failed", extra={
                "exception_class": type(exc).__name__, "telegram_update_id": update_id,
            })
            raise HTTPException(status_code=500, detail="update processing failed") from exc
        try:
            await receipts.finish(update_id, "completed")
        except Exception as exc:
            logger.error("Telegram webhook completion state could not be saved",
                         extra={"exception_class": type(exc).__name__})
            raise HTTPException(status_code=503, detail="temporarily unavailable") from exc
        return Response(status_code=200)

    return app
