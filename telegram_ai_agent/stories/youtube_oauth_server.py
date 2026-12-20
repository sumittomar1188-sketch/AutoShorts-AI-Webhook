"""Minimal local HTTP callback endpoint for the Google OAuth web flow."""

import asyncio
import logging

from aiohttp import web

from telegram_ai_agent.stories.youtube import YouTubeFlowError, YouTubeService

logger = logging.getLogger(__name__)
SUCCESS_PAGE = "<!doctype html><html><body><h2>YouTube connected</h2><p>You may return to Telegram. Your approved video will upload shortly.</p></body></html>"
FAILURE_PAGE = "<!doctype html><html><body><h2>YouTube connection incomplete</h2><p>Return to Telegram and try the connection again.</p></body></html>"


class YouTubeOAuthCallbackServer:
    def __init__(self, service: YouTubeService, bot=None):
        self.service = service
        self.bot = bot
        self.runner: web.AppRunner | None = None
        self.site: web.TCPSite | None = None
        self._lifecycle_lock = asyncio.Lock()

    async def start(self, host: str, port: int) -> None:
        async with self._lifecycle_lock:
            if self.runner is not None and self.site is not None:
                return
            app = web.Application(client_max_size=4096)
            app.router.add_get("/youtube/oauth/callback", self.callback)
            runner = web.AppRunner(app, access_log=None)
            site = None
            try:
                await runner.setup()
                site = web.TCPSite(runner, host=host, port=port)
                await site.start()
            except Exception as exc:
                if runner is not None:
                    try:
                        await runner.cleanup()
                    except Exception as cleanup_exc:
                        logger.error("YouTube OAuth callback startup cleanup failed", extra={
                            "exception_class": type(cleanup_exc).__name__,
                        })
                fields = {"exception_class": type(exc).__name__}
                errno = getattr(exc, "errno", None)
                winerror = getattr(exc, "winerror", None)
                if isinstance(errno, int):
                    fields["socket_errno"] = errno
                if isinstance(winerror, int):
                    fields["socket_winerror"] = winerror
                logger.error("YouTube OAuth callback server start failed", extra=fields)
                raise
            self.runner = runner
            self.site = site
            logger.info("YouTube OAuth callback server started", extra={
                "callback_bind_host": host,
                "callback_bind_port": port,
                "callback_route": "/youtube/oauth/callback",
            })

    async def close(self) -> None:
        async with self._lifecycle_lock:
            if self.runner is not None:
                await self.runner.cleanup()
                self.runner = None
                self.site = None

    async def _release_retry_state(self, state: str) -> None:
        try:
            await self.service.release_oauth_attempt(state)
        except Exception as exc:
            logger.warning("YouTube OAuth retry state could not be reset", extra={
                "exception_class": type(exc).__name__,
            })

    async def callback(self, request: web.Request) -> web.Response:
        state = request.query.get("state", "")
        code = request.query.get("code", "")
        provider_error = request.query.get("error")
        if provider_error:
            await self._release_retry_state(state)
            logger.warning("YouTube OAuth provider returned a callback error", extra={
                "oauth_error_code": "access_denied" if provider_error == "access_denied" else "provider_error",
            })
            return web.Response(text=FAILURE_PAGE, content_type="text/html", status=400)
        try:
            context = await self.service.finish_oauth(state=state, code=code)
        except YouTubeFlowError as exc:
            await self._release_retry_state(state)
            logger.warning("YouTube OAuth callback failed", extra={
                "exception_class": type(exc).__name__, "oauth_error_code": exc.code,
            })
            return web.Response(text=FAILURE_PAGE, content_type="text/html", status=400)
        except Exception as exc:
            await self._release_retry_state(state)
            logger.error("YouTube OAuth callback failed safely", extra={
                "exception_class": type(exc).__name__,
            })
            return web.Response(text=FAILURE_PAGE, content_type="text/html", status=500)
        if self.bot is not None:
            try:
                await self.bot.send_message(
                    chat_id=context.chat_id,
                    text="YouTube channel connected successfully. Your approved video is queued for upload.",
                )
            except Exception as exc:
                logger.warning("YouTube connection confirmation could not be delivered", extra={
                    "exception_class": type(exc).__name__,
                })
        return web.Response(text=SUCCESS_PAGE, content_type="text/html")
