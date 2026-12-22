import asyncio
from types import SimpleNamespace

import httpx
import pytest
from pydantic import SecretStr

from telegram_ai_agent import webhook


class FakeBot:
    def __init__(self, application):
        self.application = application
        self.calls = []
        self.webhook_url = ""
        self.info_url_override = None
        self.set_error = None
        self.set_result = True
        self.delete_calls = 0

    async def set_webhook(self, **kwargs):
        self.application.lifecycle.append("set_webhook")
        self.calls.append(kwargs)
        if self.set_error is not None:
            raise self.set_error
        if self.set_result:
            self.webhook_url = kwargs["url"]
        return self.set_result

    async def get_webhook_info(self):
        self.application.lifecycle.append("get_webhook_info")
        return SimpleNamespace(url=self.info_url_override or self.webhook_url)


class FakeApplication:
    def __init__(self):
        self.bot = FakeBot(self)
        self.bot_data = {"session_factory": object()}
        self.handler = None
        self.lifecycle = []

    async def initialize(self): self.lifecycle.append("initialize")
    async def post_init(self, _app): self.lifecycle.append("post_init")
    async def start(self): self.lifecycle.append("start")
    async def stop(self): self.lifecycle.append("stop")
    async def shutdown(self): self.lifecycle.append("shutdown")

    async def process_update(self, update):
        if self.handler:
            await self.handler(update)


class FakeReceipts:
    records = {}
    lock = asyncio.Lock()

    def __init__(self, _sessions):
        self.records = type(self).records

    async def claim(self, update_id):
        async with type(self).lock:
            status = self.records.get(update_id)
            if status == "completed":
                return "completed"
            if status == "processing":
                raise webhook.UpdateAlreadyProcessing
            self.records[update_id] = "processing"
            return "claimed"

    async def finish(self, update_id, status):
        self.records[update_id] = status


@pytest.fixture
def setup_webhook(monkeypatch):
    application = FakeApplication()
    FakeReceipts.records = {}
    FakeReceipts.lock = asyncio.Lock()
    monkeypatch.setattr(webhook, "create_telegram_application", lambda _settings: application)
    monkeypatch.setattr(webhook, "WebhookReceipts", FakeReceipts)
    monkeypatch.setattr(webhook, "is_ready", lambda: True)
    settings = SimpleNamespace(
        telegram_webhook_secret=SecretStr("local_test_secret-123"),
        telegram_webhook_url="https://public.example/",
        telegram_webhook_path="/telegram/webhook", youtube_oauth_bind_port=8765,
    )
    return webhook.create_app(settings), application


def test_webhook_startup_requires_public_https_base_url():
    settings = SimpleNamespace(
        telegram_webhook_secret=SecretStr("local_test_secret-123"),
        telegram_webhook_url=None,
        telegram_webhook_path="/telegram/webhook",
    )

    with pytest.raises(ValueError, match="TELEGRAM_WEBHOOK_URL"):
        webhook.create_app(settings)


@pytest.mark.asyncio
async def test_lifespan_registers_and_verifies_webhook_before_readiness(setup_webhook, monkeypatch):
    app, application = setup_webhook
    readiness = []

    def set_readiness(value):
        readiness.append(value)

    monkeypatch.setattr(webhook, "mark_ready", set_readiness)
    monkeypatch.setattr(webhook, "is_ready", lambda: bool(readiness and readiness[-1]))
    from telegram import Update

    async with app.router.lifespan_context(app):
        assert readiness == [False, True]
        assert application.lifecycle == [
            "initialize", "post_init", "start", "set_webhook", "get_webhook_info",
        ]
        assert application.bot.calls == [{
            "url": "https://public.example/telegram/webhook",
            "secret_token": "local_test_secret-123",
            "drop_pending_updates": False,
            "allowed_updates": Update.ALL_TYPES,
        }]

    assert readiness[-1] is False
    assert application.bot.webhook_url == "https://public.example/telegram/webhook"
    assert application.bot.delete_calls == 0
    assert application.lifecycle[-2:] == ["stop", "shutdown"]


@pytest.mark.asyncio
async def test_webhook_registration_failure_fails_startup_and_cleans_up(setup_webhook, monkeypatch):
    app, application = setup_webhook
    readiness = []
    application.bot.set_error = RuntimeError("synthetic registration error")
    monkeypatch.setattr(webhook, "mark_ready", readiness.append)

    with pytest.raises(RuntimeError, match="registration or verification failed"):
        async with app.router.lifespan_context(app):
            pass

    assert readiness == [False, False]
    assert application.lifecycle == [
        "initialize", "post_init", "start", "set_webhook", "stop", "shutdown",
    ]
    assert application.bot.delete_calls == 0


@pytest.mark.asyncio
async def test_webhook_verification_mismatch_fails_startup(setup_webhook, monkeypatch):
    app, application = setup_webhook
    readiness = []
    application.bot.info_url_override = "https://different.example/telegram/webhook"
    monkeypatch.setattr(webhook, "mark_ready", readiness.append)

    with pytest.raises(RuntimeError, match="registration or verification failed"):
        async with app.router.lifespan_context(app):
            pass

    assert readiness == [False, False]
    assert application.lifecycle[-3:] == ["get_webhook_info", "stop", "shutdown"]
    assert application.bot.delete_calls == 0


@pytest.mark.asyncio
async def test_webhook_auth_rejects_missing_and_wrong_secret(setup_webhook):
    app, _ = setup_webhook
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            for headers in ({}, {"X-Telegram-Bot-Api-Secret-Token": "wrong"}):
                response = await client.post("/telegram/webhook", json={"update_id": 1}, headers=headers)
                assert response.status_code == 403


@pytest.mark.asyncio
async def test_webhook_rejects_malformed_payload_and_unknown_path(setup_webhook):
    app, _ = setup_webhook
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            headers = {"X-Telegram-Bot-Api-Secret-Token": "local_test_secret-123"}
            for payload in (b"", b"not-json", b"[]", b'{"update_id":true}', b'{"update_id":-1}'):
                response = await client.post("/telegram/webhook", content=payload, headers=headers)
                assert response.status_code == 400
            assert (await client.get("/missing")).status_code == 404


@pytest.mark.asyncio
async def test_webhook_rejects_oversized_body_before_update_dispatch(setup_webhook):
    app, application = setup_webhook
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            headers = {"X-Telegram-Bot-Api-Secret-Token": "local_test_secret-123"}
            response = await client.post(
                "/telegram/webhook",
                content=b" " * (webhook.MAX_WEBHOOK_BODY_BYTES + 1),
                headers=headers,
            )
            assert response.status_code == 400
            assert application.handler is None


@pytest.mark.asyncio
async def test_webhook_duplicate_delivery_is_acknowledged_once(setup_webhook):
    app, application = setup_webhook
    handled = []

    async def handle(update): handled.append(update.update_id)

    application.handler = handle
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            headers = {"X-Telegram-Bot-Api-Secret-Token": "local_test_secret-123"}
            for _ in range(2):
                response = await client.post("/telegram/webhook", json={"update_id": 3}, headers=headers)
                assert response.status_code == 200
            assert handled == [3]


@pytest.mark.asyncio
async def test_concurrent_duplicate_delivery_gets_retryable_response(setup_webhook):
    app, application = setup_webhook
    started, release = asyncio.Event(), asyncio.Event()

    async def handle(_update):
        started.set()
        await release.wait()

    application.handler = handle
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            headers = {"X-Telegram-Bot-Api-Secret-Token": "local_test_secret-123"}
            first = asyncio.create_task(client.post("/telegram/webhook", json={"update_id": 4}, headers=headers))
            await started.wait()
            duplicate = await client.post("/telegram/webhook", json={"update_id": 4}, headers=headers)
            release.set()
            assert (await first).status_code == 200
            assert duplicate.status_code == 503


@pytest.mark.asyncio
async def test_handler_failure_is_retryable_and_lifecycle_is_explicit(setup_webhook):
    app, application = setup_webhook
    calls = 0

    async def handle(_update):
        nonlocal calls
        calls += 1
        if calls == 1:
            raise RuntimeError("private handler detail")

    application.handler = handle
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            headers = {"X-Telegram-Bot-Api-Secret-Token": "local_test_secret-123"}
            first = await client.post("/telegram/webhook", json={"update_id": 5}, headers=headers)
            second = await client.post("/telegram/webhook", json={"update_id": 5}, headers=headers)
            assert first.status_code == 500
            assert "private handler detail" not in first.text
            assert second.status_code == 200
    assert application.lifecycle == [
        "initialize", "post_init", "start", "set_webhook", "get_webhook_info", "stop", "shutdown",
    ]


@pytest.mark.asyncio
async def test_post_init_failure_still_runs_application_shutdown(setup_webhook):
    app, application = setup_webhook

    async def fail_post_init(_app):
        application.lifecycle.append("post_init")
        raise RuntimeError("synthetic startup failure")

    application.post_init = fail_post_init
    with pytest.raises(RuntimeError, match="synthetic startup failure"):
        async with app.router.lifespan_context(app):
            pass
    assert application.lifecycle == ["initialize", "post_init", "shutdown"]


@pytest.mark.asyncio
async def test_health_and_youtube_oauth_routes_remain_available(setup_webhook, monkeypatch):
    app, _ = setup_webhook
    monkeypatch.setattr(webhook, "is_ready", lambda: False)

    async def proxy(_port, path, query):
        assert path == "/youtube/oauth/callback"
        assert query == "code=synthetic&state=opaque"
        return SimpleNamespace(content=b"callback handled", status_code=200,
                               headers={"content-type": "text/plain"})

    monkeypatch.setattr(webhook, "_proxy_youtube_oauth_callback", proxy)
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            assert (await client.get("/health/live")).status_code == 200
            assert (await client.get("/health/ready")).status_code == 503
            response = await client.get("/youtube/oauth/callback?code=synthetic&state=opaque")
            assert response.status_code == 200
            assert response.text == "callback handled"
