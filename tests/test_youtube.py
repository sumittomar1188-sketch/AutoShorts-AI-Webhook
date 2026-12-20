from __future__ import annotations

import asyncio
import math
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import parse_qs, urlparse
from uuid import uuid4
from datetime import datetime, timezone
from unittest.mock import AsyncMock

import httpx
import pytest
from cryptography.fernet import Fernet

from telegram_ai_agent.database.repository import YouTubeConsentWorkItem, YouTubeUploadWorkItem, StoryVideoWorkItem
from telegram_ai_agent.database.repository import Repository
from telegram_ai_agent.stories.youtube import YouTubeFlowError, YouTubeService
from telegram_ai_agent.stories.youtube_worker import YOUTUBE_PROMPT, YouTubeUploadWorker
from telegram_ai_agent.stories.video_worker import StoryVideoWorker


def settings(tmp_path: Path, privacy_status="private"):
    from pydantic import SecretStr

    return SimpleNamespace(
        youtube_oauth_client_id="client.apps.googleusercontent.com",
        youtube_oauth_client_secret=SecretStr("oauth-secret"),
        youtube_oauth_redirect_uri="https://example.test/youtube/oauth/callback",
        youtube_token_encryption_key=SecretStr(Fernet.generate_key().decode("ascii")),
        youtube_http_timeout_seconds=3,
        youtube_default_privacy_status=privacy_status,
        story_video_storage_dir=tmp_path,
    )


class OAuthRepository:
    def __init__(self):
        self.state_hash = None
        self.context = SimpleNamespace(telegram_user_id=7)
        self.saved = None
        self.used = False

    async def set_youtube_oauth_state(self, video_id, user_id, *, state_hash, expires_at):
        self.state_hash = state_hash
        self.context = SimpleNamespace(telegram_user_id=user_id)
        return True

    async def get_youtube_oauth_context(self, state_hash):
        return self.context if state_hash == self.state_hash and not self.used else None

    async def get_youtube_account(self, user_id):
        return None

    async def complete_youtube_oauth(self, state_hash, **values):
        self.saved = values
        if state_hash != self.state_hash or self.used:
            return False
        self.used = True
        return True


@pytest.mark.asyncio
@pytest.mark.parametrize("user_id", [7, 8])
async def test_oauth_state_is_random_scoped_and_refresh_token_is_encrypted(tmp_path, user_id):
    repository = OAuthRepository()
    service = YouTubeService(settings(tmp_path), repository)
    video_id = uuid4()
    try:
        url = await service.begin_oauth(video_id, user_id)
        query = parse_qs(urlparse(url).query)
        assert query["access_type"] == ["offline"]
        assert query["prompt"] == ["consent"]
        assert "youtube.upload" in query["scope"][0]
        assert query["redirect_uri"] == ["https://example.test/youtube/oauth/callback"]
        state = query["state"][0]

        requests = []

        async def google(request: httpx.Request):
            requests.append(request)
            if request.url.host == "oauth2.googleapis.com":
                return httpx.Response(200, json={
                    "access_token": "access-token", "refresh_token": "refresh-token",
                    "scope": "youtube.upload youtube.readonly",
                })
            return httpx.Response(200, json={"items": [{"id": "channel-id", "snippet": {"title": "My channel"}}]})

        await service.client.aclose()
        service.client = httpx.AsyncClient(transport=httpx.MockTransport(google))
        assert (await service.finish_oauth(state=state, code="auth-code")).telegram_user_id == user_id
        assert [request.url.host for request in requests] == ["oauth2.googleapis.com", "youtube.googleapis.com"]
        encrypted = repository.saved["encrypted_refresh_token"]
        assert "refresh-token" not in encrypted
        assert service.decrypt_refresh_token(encrypted) == "refresh-token"
        assert repository.saved["channel_id"] == "channel-id"
        request_count = len(requests)
        with pytest.raises(YouTubeFlowError, match="state_expired_or_invalid"):
            await service.finish_oauth(state=state, code="auth-code")
        assert len(requests) == request_count
    finally:
        await service.close()


def test_resumable_upload_url_host_validation_rejects_suffix_spoofing():
    YouTubeService._validate_resumable_url("https://upload.googleapis.com/session")
    with pytest.raises(YouTubeFlowError, match="youtube_resumable_url_invalid"):
        YouTubeService._validate_resumable_url("https://evilgoogleapis.com/session")
    with pytest.raises(YouTubeFlowError, match="youtube_resumable_url_invalid"):
        YouTubeService._validate_resumable_url("http://upload.googleapis.com/session")


@pytest.mark.asyncio
@pytest.mark.parametrize("privacy_status", ["private", "unlisted", "public"])
async def test_upload_uses_configured_privacy_and_exact_approved_mp4(tmp_path, privacy_status):
    path = tmp_path / "approved.mp4"
    expected_bytes = b"the exact Telegram-delivered MP4"
    path.write_bytes(expected_bytes)
    config = settings(tmp_path, privacy_status)
    repository = OAuthRepository()
    service = YouTubeService(config, repository)
    requests = []
    persisted = []

    async def google(request: httpx.Request):
        body = await request.aread()
        requests.append((request, body))
        if request.url.host == "oauth2.googleapis.com":
            return httpx.Response(200, json={"access_token": "short-lived-access"})
        if request.method == "POST":
            import json
            metadata = json.loads(body)
            assert metadata["status"]["privacyStatus"] == privacy_status
            assert metadata["snippet"]["tags"] == ["AutoShorts AI", "AI story", "story", "English"]
            return httpx.Response(200, headers={"Location": "https://upload.googleapis.com/session/opaque"})
        assert body == expected_bytes
        return httpx.Response(201, json={"id": "youtube-video-id"})

    await service.client.aclose()
    service.client = httpx.AsyncClient(transport=httpx.MockTransport(google))
    work = YouTubeUploadWorkItem(
        approval_id=uuid4(), video_job_id=uuid4(), telegram_user_id=7, chat_id=70,
        mp4_path=str(path), upload_claim_token=uuid4(), upload_attempt_count=1,
        encrypted_refresh_token=service.encrypt_refresh_token("durable-refresh-token"), channel_id="channel-id",
    )

    async def persist(value):
        persisted.append(value)
        return True

    try:
        assert await service.upload(work, persist) == "youtube-video-id"
        assert len(persisted) == 1
        assert service.decrypt_refresh_token(persisted[0]) == "https://upload.googleapis.com/session/opaque"
        assert requests[-1][1] == expected_bytes
    finally:
        await service.close()


@pytest.mark.asyncio
@pytest.mark.parametrize(("language", "language_code"), [("English", "en"), ("Hindi", "hi")])
async def test_format_publication_upload_uses_validated_metadata_and_public_privacy(tmp_path, language, language_code):
    from telegram_ai_agent.stories.youtube_metadata import YouTubeMetadata

    path = tmp_path / "selected-format.mp4"
    path.write_bytes(b"the selected format only")
    service = YouTubeService(settings(tmp_path), OAuthRepository())
    requests = []
    metadata = YouTubeMetadata(
        title="A Story About a Lost Kite", description="A fictional story about a lost kite.",
        hashtags=["#Story", "#AutoShortsAI"], tags=["fictional story", "lost kite"],
        category_id="24", language=language, thumbnail_text="The Lost Kite",
        audience_classification="general",
    ).model_dump()

    async def google(request):
        body = await request.aread()
        if request.url.host == "oauth2.googleapis.com":
            return httpx.Response(200, json={"access_token": "short-lived"})
        if request.method == "POST":
            import json
            payload = json.loads(body)
            requests.append(payload)
            return httpx.Response(200, headers={"Location": "https://upload.googleapis.com/session/public"})
        return httpx.Response(201, json={"id": "published-id"})

    await service.client.aclose()
    service.client = httpx.AsyncClient(transport=httpx.MockTransport(google))
    work = YouTubeUploadWorkItem(
        approval_id=uuid4(), video_job_id=uuid4(), telegram_user_id=7, chat_id=70,
        mp4_path=str(path), upload_claim_token=uuid4(), upload_attempt_count=1,
        encrypted_refresh_token=service.encrypt_refresh_token("refresh"), channel_id="channel",
        metadata_json=metadata, made_for_kids=True, privacy_status="public",
    )
    try:
        assert await service.upload(work, lambda _value: _true()) == "published-id"
        payload = requests[0]
        assert payload["status"] == {"privacyStatus": "public", "selfDeclaredMadeForKids": True}
        assert payload["snippet"]["title"] == metadata["title"]
        assert payload["snippet"]["categoryId"] == metadata["category_id"]
        assert payload["snippet"]["defaultLanguage"] == language_code
        assert "#Story" in payload["snippet"]["description"]
    finally:
        await service.close()


def test_youtube_http_error_diagnostic_is_safe_and_bounded():
    from telegram_ai_agent.stories.youtube import YouTubeFlowError

    secret_title = "PrivateStoryTitle123"
    response = httpx.Response(400, json={"error": {
        "code": 400, "message": f"Invalid metadata for {secret_title}",
        "errors": [{"reason": "invalidValue"}],
    }})
    with pytest.raises(YouTubeFlowError) as raised:
        YouTubeService._check_response(
            response, stage="youtube_upload_initialize", sensitive_texts=(secret_title,),
        )
    error = raised.value
    assert error.code == "youtube_upload_initialize_rejected"
    assert error.http_status == 400
    assert error.provider_error_code == "invalidValue"
    assert secret_title not in error.provider_error_message
    assert error.provider_error_message.startswith("Invalid metadata for")


async def _true():
    return True


@pytest.mark.asyncio
async def test_publication_prepare_checkpoints_render_and_general_audience_before_upload(monkeypatch):
    import telegram_ai_agent.stories.youtube_worker as module

    events = []
    video_path = str(Path("C:/isolated/job/shorts.mp4"))

    class Repo:
        async def persist_rendered_youtube_publication(self, *_args, **kwargs):
            events.append(("render_checkpoint", kwargs["output_path"]))
            return True

        async def complete_youtube_publication(self, *_args, **kwargs):
            events.append(("complete", kwargs["metadata_json"], kwargs["audience_required"]))
            return True

        async def get_youtube_account(self, user_id):
            events.append(("account_lookup", user_id))
            return None

        async def fail_youtube_publication(self, *_args, **kwargs):
            raise AssertionError("successful preparation must not fail")

    class Pipeline:
        async def render_publication(self, _work):
            events.append(("render",))
            return Path(video_path)

    worker = object.__new__(YouTubeUploadWorker)
    worker.repository = Repo()
    worker.video_pipeline = Pipeline()
    worker.settings = SimpleNamespace()
    worker.service = SimpleNamespace(
        begin_oauth=AsyncMock(return_value="https://accounts.google.com/connect"),
    )
    sent = []
    async def send_message(**kwargs):
        events.append(("connect_prompt", kwargs["chat_id"]))
        sent.append(kwargs)
    worker.application = SimpleNamespace(bot=SimpleNamespace(send_message=send_message))

    async def heartbeat(_work, _owner):
        await asyncio.Event().wait()

    monkeypatch.setattr(worker, "_maintain_publication_lease", heartbeat)
    metadata = {
        "title": "A story", "description": "A fictional story.", "hashtags": ["#Story"],
        "tags": ["story"], "category_id": "22", "language": "English",
        "thumbnail_text": "A story", "audience_classification": "general",
    }
    async def generate(*_args, **_kwargs):
        return metadata
    monkeypatch.setattr(module, "generate_youtube_metadata", generate)
    work = SimpleNamespace(
        audio_duration_seconds=60, video_job_id=uuid4(), publication_id=uuid4(), claim_token=uuid4(),
        telegram_user_id=7123, chat_id=27123,
        story_text="Exact story", topic="topic", genre="drama", language="English", metadata_json=None,
    )
    await worker._prepare_publication(work)
    assert events == [
        ("render",), ("render_checkpoint", video_path), ("complete", metadata, False),
        ("account_lookup", 7123), ("connect_prompt", 27123),
    ]
    worker.service.begin_oauth.assert_awaited_once_with(work.video_job_id, 7123)
    assert sent[0]["reply_markup"].inline_keyboard[0][0].text == "Connect YouTube"


@pytest.mark.asyncio
async def test_connected_user_does_not_receive_unnecessary_oauth_prompt():
    user_id = 22
    sent = []
    class Repo:
        async def get_youtube_account(self, passed_user_id):
            assert passed_user_id == user_id
            return SimpleNamespace(channel_id="owned-channel")

    class Service:
        async def begin_oauth(self, *_args):
            raise AssertionError("a connected user must not be asked to connect again")

    async def send_message(**kwargs):
        sent.append(kwargs)

    worker = object.__new__(YouTubeUploadWorker)
    worker.repository = Repo()
    worker.service = Service()
    worker.application = SimpleNamespace(bot=SimpleNamespace(send_message=send_message))
    await worker._offer_oauth_if_unconnected(SimpleNamespace(video_job_id=uuid4(), telegram_user_id=user_id))
    assert sent == []


@pytest.mark.asyncio
async def test_ambiguous_oauth_prompt_failure_does_not_fail_prepared_publication():
    class Repo:
        async def get_youtube_account(self, _user_id):
            return None

    class Service:
        async def begin_oauth(self, *_args):
            return "https://accounts.google.com/connect"

    async def fail_send(**_kwargs):
        raise RuntimeError("telegram send failed")

    worker = object.__new__(YouTubeUploadWorker)
    worker.repository = Repo()
    worker.service = Service()
    worker.application = SimpleNamespace(bot=SimpleNamespace(send_message=fail_send))
    await worker._offer_oauth_if_unconnected(SimpleNamespace(video_job_id=uuid4(), telegram_user_id=23, chat_id=230))


@pytest.mark.asyncio
async def test_story_video_error_in_publication_is_persisted_without_masking(monkeypatch):
    import telegram_ai_agent.stories.youtube_worker as module
    from telegram_ai_agent.stories.video import StoryVideoError

    failed = []

    class Repo:
        async def fail_youtube_publication(self, *_args, **kwargs):
            failed.append(kwargs)
            return "queued"

    class Pipeline:
        async def render_publication(self, _work):
            raise StoryVideoError("deterministic_render_failure")

    worker = object.__new__(YouTubeUploadWorker)
    worker.repository = Repo()
    worker.video_pipeline = Pipeline()
    worker.settings = SimpleNamespace()

    async def heartbeat(_work, _owner):
        await asyncio.Event().wait()

    monkeypatch.setattr(worker, "_maintain_publication_lease", heartbeat)
    work = SimpleNamespace(audio_duration_seconds=60, video_job_id=uuid4(), publication_id=uuid4(),
                           claim_token=uuid4())
    await worker._prepare_publication(work)
    assert failed == [{"error_code": "deterministic_render_failure", "max_attempts": 6,
                       "failure_stage": "render"}]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("header_seconds", "remaining_seconds"), [(10, 10), (761, 761), (761, 7.2)],
)
async def test_publication_metadata_cooldown_defers_durable_job_without_terminal_failure(
    monkeypatch, header_seconds, remaining_seconds,
):
    from telegram_ai_agent.agents.groq_cooldown import GroqCooldownActive
    import telegram_ai_agent.stories.youtube_worker as module

    events = []

    class Repository:
        async def persist_rendered_youtube_publication(self, *_args, **_kwargs):
            events.append("render_checkpoint")
            return True

        async def defer_youtube_publication_for_cooldown(self, *args, **kwargs):
            events.append(("deferred", args, kwargs))
            return "queued"

        async def fail_youtube_publication(self, *_args, **_kwargs):
            raise AssertionError("cooldown must not use the ordinary failure transition")

    class Pipeline:
        async def render_publication(self, _work):
            events.append("render")
            return Path("reused-shorts.mp4")

    class Cooldown:
        def remaining_seconds(self):
            return remaining_seconds

    async def generate(*_args, **_kwargs):
        raise GroqCooldownActive(header_seconds, limit_type="TPM")

    monkeypatch.setattr(module, "generate_youtube_metadata", generate)
    worker = YouTubeUploadWorker.__new__(YouTubeUploadWorker)
    worker.repository = Repository()
    worker.video_pipeline = Pipeline()
    worker.settings = SimpleNamespace(groq_model="model")
    worker._groq_cooldown = Cooldown()
    worker.application = SimpleNamespace(bot=SimpleNamespace())

    async def heartbeat(_work, _owner):
        await asyncio.Event().wait()

    monkeypatch.setattr(worker, "_maintain_publication_lease", heartbeat)
    work = SimpleNamespace(
        audio_duration_seconds=60, video_job_id=uuid4(), publication_id=uuid4(),
        claim_token=uuid4(), story_text="Persisted story", topic="topic", genre="drama",
        language="English", metadata_json=None,
    )
    await worker._prepare_publication(work)

    assert events[0:2] == ["render", "render_checkpoint"]
    deferred = events[2]
    assert deferred[0] == "deferred"
    assert deferred[1] == (work.publication_id, work.claim_token)
    assert deferred[2]["retry_after_seconds"] == math.ceil(remaining_seconds)


@pytest.mark.asyncio
async def test_youtube_publication_cooldown_deferral_preserves_lease_until_deadline():
    from telegram_ai_agent.database.repository import YOUTUBE_PUBLICATION_MAX_RECOVERY_ATTEMPTS

    row = SimpleNamespace(
        state="rendering", lease_token=uuid4(), lease_expires_at=None, attempt_count=1,
        recovery_attempt_count=0, error_code=None, failure_stage=None, updated_at=None,
    )

    class Session:
        async def __aenter__(self): return self
        async def __aexit__(self, *_args): return False
        def begin(self): return self
        async def scalar(self, _statement): return row

    repository = Repository.__new__(Repository)
    repository.sessions = lambda: Session()
    token = row.lease_token
    status = await repository.defer_youtube_publication_for_cooldown(
        uuid4(), token, retry_after_seconds=761,
    )
    assert status == "queued"
    assert row.state == "queued"
    assert row.lease_token == token
    lease_expr = row.lease_expires_at.compile()
    assert "interval '1 second'" in str(lease_expr)
    assert lease_expr.params["cooldown_seconds"] == 761
    assert row.error_code == "groq_rate_limited"
    assert row.failure_stage == "metadata"

    row.state = "rendering"
    row.attempt_count = 3
    row.recovery_attempt_count = YOUTUBE_PUBLICATION_MAX_RECOVERY_ATTEMPTS
    status = await repository.defer_youtube_publication_for_cooldown(
        uuid4(), token, retry_after_seconds=10,
    )
    assert status == "failed"  # The configured finite recovery budget is exhausted.
    assert row.lease_token is None and row.lease_expires_at is None


@pytest.mark.asyncio
async def test_previously_persisted_youtube_metadata_is_reused_without_regeneration(monkeypatch):
    import telegram_ai_agent.stories.youtube_worker as module

    metadata = {
        "title": "Saved title", "description": "Saved description.", "hashtags": ["#Story"],
        "tags": ["story"], "category_id": "22", "language": "English",
        "thumbnail_text": "Saved title", "audience_classification": "uncertain",
    }
    events = []

    class Repository:
        async def persist_rendered_youtube_publication(self, *_args, **_kwargs): return True
        async def complete_youtube_publication(self, *_args, **kwargs):
            events.append(kwargs["metadata_json"])
            return True

    class Pipeline:
        async def render_publication(self, work): return Path(work.output_path)

    worker = YouTubeUploadWorker.__new__(YouTubeUploadWorker)
    worker.repository = Repository()
    worker.video_pipeline = Pipeline()
    worker.settings = SimpleNamespace()
    worker.service = SimpleNamespace()
    worker.application = SimpleNamespace(bot=SimpleNamespace())
    monkeypatch.setattr(module, "generate_youtube_metadata", AsyncMock(side_effect=AssertionError("must reuse")))
    async def heartbeat(_work, _owner): await asyncio.Event().wait()
    monkeypatch.setattr(worker, "_maintain_publication_lease", heartbeat)
    work = SimpleNamespace(
        audio_duration_seconds=60, video_job_id=uuid4(), publication_id=uuid4(), claim_token=uuid4(),
        story_text="Persisted story", topic="topic", genre="drama", language="English",
        metadata_json=metadata, output_path="existing-shorts.mp4", telegram_user_id=42, chat_id=42,
    )
    await worker._prepare_publication(work)
    assert events == [metadata]


@pytest.mark.asyncio
async def test_resumable_restart_probes_completed_upload_instead_of_uploading_twice(tmp_path):
    path = tmp_path / "approved.mp4"
    path.write_bytes(b"exact approved media")
    service = YouTubeService(settings(tmp_path), OAuthRepository())
    requests = []

    async def google(request):
        requests.append((request.method, request.url.host, request.headers.get("content-range")))
        if request.url.host == "oauth2.googleapis.com":
            return httpx.Response(200, json={"access_token": "short-lived"})
        if request.method == "PUT":
            return httpx.Response(201, json={"id": "already-uploaded-video"})
        raise AssertionError("A persisted resumable session must be probed, not initialized again")

    await service.client.aclose()
    service.client = httpx.AsyncClient(transport=httpx.MockTransport(google))
    work = YouTubeUploadWorkItem(
        approval_id=uuid4(), video_job_id=uuid4(), telegram_user_id=7, chat_id=70,
        mp4_path=str(path), upload_claim_token=uuid4(), upload_attempt_count=2,
        encrypted_refresh_token=service.encrypt_refresh_token("durable-refresh"), channel_id="channel-id",
        resumable_session_encrypted=service.encrypt_refresh_token("https://upload.googleapis.com/session/resume"),
    )

    async def persist(_session):
        raise AssertionError("Completed session recovery should not need another session write")

    try:
        assert await service.upload(work, persist) == "already-uploaded-video"
        assert requests == [
            ("POST", "oauth2.googleapis.com", None),
            ("PUT", "upload.googleapis.com", "bytes */20"),
        ]
    finally:
        await service.close()


@pytest.mark.asyncio
async def test_youtube_worker_restores_exact_approved_mp4_from_r2(monkeypatch, tmp_path):
    """A restarted upload hydrates only the exact user/video asset before upload."""
    import hashlib
    import telegram_ai_agent.stories.youtube_worker as module

    video_id = uuid4()
    user_id = 8123
    content = b"the previously approved Telegram MP4"
    digest = hashlib.sha256(content).hexdigest()
    output_root = tmp_path / "video"
    saved = SimpleNamespace(
        object_key=f"users/{user_id}/{uuid4()}/final_video.mp4",
        checksum_sha256=digest, file_size_bytes=len(content), duration_seconds=42.0,
    )
    lookup = []
    completed = []
    downloaded = []

    class Repo:
        async def get_story_media_object_for_video(self, *, video_job_id, telegram_user_id, media_kind):
            lookup.append((video_job_id, telegram_user_id, media_kind))
            return saved

        async def complete_youtube_upload(self, approval_id, claim_token, *, youtube_video_id):
            completed.append((approval_id, claim_token, youtube_video_id))
            return True

    class Store:
        async def download_file(self, *, key, destination, expected_checksum, expected_size, storage_root):
            downloaded.append((key, expected_checksum, expected_size, storage_root))
            destination = Path(destination)
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(content)
            return destination

    class Service:
        async def upload(self, work, persist_session):
            assert Path(work.mp4_path).read_bytes() == content
            return "confirmed-youtube-id"

    worker = YouTubeUploadWorker.__new__(YouTubeUploadWorker)
    worker.repository = Repo()
    worker.service = Service()
    worker.settings = SimpleNamespace(r2_enabled=True, story_video_storage_dir=output_root,
                                      youtube_max_upload_attempts=3)
    worker.application = SimpleNamespace(
        bot_data={"media_store": Store()},
        bot=SimpleNamespace(send_message=AsyncMock()),
    )
    worker._semaphore = asyncio.Semaphore(1)
    work = YouTubeUploadWorkItem(
        video_job_id=video_id, telegram_user_id=user_id, mp4_path=str(output_root / "missing.mp4"),
        approval_id=uuid4(), upload_claim_token=uuid4(), upload_attempt_count=1, chat_id=9012,
        encrypted_refresh_token="encrypted", channel_id="channel",
    )

    async def heartbeat(_work, _owner):
        await asyncio.Event().wait()

    monkeypatch.setattr(worker, "_maintain_lease", heartbeat)
    monkeypatch.setattr(module, "validate_final_video_artifact", AsyncMock())
    await worker._upload(work)

    assert lookup == [(video_id, user_id, "final_video_mp4")]
    assert downloaded == [(saved.object_key, digest, len(content), output_root.resolve())]
    assert completed == [(work.approval_id, work.upload_claim_token, "confirmed-youtube-id")]
    module.validate_final_video_artifact.assert_awaited_once()
    worker.application.bot.send_message.assert_awaited_once()


@pytest.mark.asyncio
async def test_yes_no_callback_is_idempotent_and_user_scoped(monkeypatch):
    from telegram_ai_agent.bot import handlers

    video_id = uuid4()
    operations = []

    class Repository:
        def __init__(self, _session_factory):
            pass

        async def resolve_youtube_consent(self, passed_id, user_id, *, yes):
            operations.append((passed_id, user_id, yes))
            return "format_pending" if yes and user_id == 7 else "denied" if user_id == 7 else None

    class Service:
        async def begin_oauth(self, *_args):
            raise AssertionError("connected YES must queue directly; NO must never initiate OAuth")

    monkeypatch.setattr(handlers, "Repository", Repository)
    answers = []

    class Query:
        def __init__(self, action, user_id=7):
            self.data = f"youtube:{action}:{video_id}"
            self.from_user = SimpleNamespace(id=user_id)
            self.message = SimpleNamespace(chat_id=70)

        async def answer(self, text, **kwargs):
            answers.append(text)

        async def edit_message_text(self, text, **kwargs):
            answers.append(text)

    application = SimpleNamespace(
        bot_data={"youtube_runtime_enabled": True, "session_factory": object(), "youtube_service": Service()},
        bot=SimpleNamespace(send_message=lambda **_kwargs: None),
    )
    for action in ("yes", "yes", "no", "no"):
        await handlers.youtube_callback(
            SimpleNamespace(callback_query=Query(action)), SimpleNamespace(application=application)
        )
    await handlers.youtube_callback(
        SimpleNamespace(callback_query=Query("yes", user_id=99)), SimpleNamespace(application=application)
    )
    assert operations == [
        (video_id, 7, True), (video_id, 7, True), (video_id, 7, False), (video_id, 7, False),
        (video_id, 99, True),
    ]
    assert answers.count("Which version should I publish?") == 2
    assert all("format was already selected" not in answer for answer in answers)
    assert sum("skipped for this video" in answer for answer in answers) == 4
    assert "This video request does not belong to your account." in answers


@pytest.mark.asyncio
async def test_yes_requires_format_then_audience_before_public_upload(monkeypatch):
    from telegram_ai_agent.bot import handlers

    video_id = uuid4()
    events = []

    class Repository:
        def __init__(self, _session_factory):
            pass

        async def resolve_youtube_consent(self, *_args, **_kwargs):
            events.append("consent_yes")
            return "format_pending"

        async def select_youtube_publication_format(self, passed_id, user_id, selected):
            events.append(("format", passed_id, user_id, selected))
            return "queued"

        async def set_youtube_publication_audience(self, passed_id, user_id, *, made_for_kids):
            events.append(("audience", passed_id, user_id, made_for_kids))
            return "oauth_pending"

    class Service:
        async def begin_oauth(self, passed_id, user_id):
            events.append(("oauth", passed_id, user_id))
            return "https://accounts.google.com/connect"

    monkeypatch.setattr(handlers, "Repository", Repository)
    sent = []
    async def send_message(**kwargs):
        sent.append(kwargs)

    class Query:
        def __init__(self, action):
            self.data = f"youtube:{action}:{video_id}"
            self.from_user = SimpleNamespace(id=17)
            self.message = SimpleNamespace(chat_id=27)
        async def answer(self, *_args, **_kwargs):
            pass
        async def edit_message_text(self, *_args, **_kwargs):
            pass

    app = SimpleNamespace(
        bot_data={"youtube_runtime_enabled": True, "session_factory": object(), "youtube_service": Service()},
        bot=SimpleNamespace(send_message=send_message),
    )
    async def invoke(action):
        await handlers.youtube_callback(SimpleNamespace(callback_query=Query(action)), SimpleNamespace(application=app))

    await invoke("yes")
    assert events == ["consent_yes"]
    await invoke("formatshorts")
    assert events[-1] == ("format", video_id, 17, "shorts")
    await invoke("kidsyes")
    assert events[-1] == ("oauth", video_id, 17)
    assert sent and sent[0]["chat_id"] == 27
    assert "public" not in " ".join(str(item) for item in sent)


@pytest.mark.asyncio
async def test_first_time_yes_sends_owner_bound_oauth_link(monkeypatch):
    from telegram_ai_agent.bot import handlers

    video_id = uuid4()
    sent = []

    class Repository:
        def __init__(self, _session_factory):
            pass

        async def resolve_youtube_consent(self, passed_id, user_id, *, yes):
            assert (passed_id, user_id, yes) == (video_id, 7, True)
            return "oauth_pending"

    class Service:
        async def begin_oauth(self, passed_id, user_id):
            assert (passed_id, user_id) == (video_id, 7)
            return "https://accounts.google.com/authorize?state=opaque"

    class Query:
        data = f"youtube:yes:{video_id}"
        from_user = SimpleNamespace(id=7)
        message = SimpleNamespace(chat_id=70)

        async def answer(self, *_args, **_kwargs):
            pass

    class Bot:
        async def send_message(self, **kwargs):
            sent.append(kwargs)

    monkeypatch.setattr(handlers, "Repository", Repository)
    app = SimpleNamespace(
        bot_data={"youtube_runtime_enabled": True, "session_factory": object(), "youtube_service": Service()},
        bot=Bot(),
    )
    await handlers.youtube_callback(SimpleNamespace(callback_query=Query()), SimpleNamespace(application=app))
    assert sent[0]["chat_id"] == 70
    assert "accounts.google.com" in sent[0]["reply_markup"].inline_keyboard[0][0].url


@pytest.mark.asyncio
async def test_retry_upload_callback_is_idempotent_and_user_scoped(monkeypatch):
    from telegram_ai_agent.bot import handlers

    video_id = uuid4()
    calls = []

    class Repository:
        def __init__(self, _session_factory):
            pass

        async def retry_failed_youtube_upload(self, passed_id, user_id):
            calls.append((passed_id, user_id))
            return passed_id == video_id and user_id == 7 and len(calls) == 1

    monkeypatch.setattr(handlers, "Repository", Repository)
    answers = []

    class Query:
        def __init__(self, user_id):
            self.data = f"youtube:retry:{video_id}"
            self.from_user = SimpleNamespace(id=user_id)
            self.message = SimpleNamespace(chat_id=70)

        async def answer(self, text, **kwargs):
            answers.append((text, kwargs))

    app = SimpleNamespace(bot_data={"youtube_runtime_enabled": True, "session_factory": object()})
    for user in (7, 7, 99):
        await handlers.youtube_callback(SimpleNamespace(callback_query=Query(user)), SimpleNamespace(application=app))
    assert calls == [(video_id, 7), (video_id, 7), (video_id, 99)]
    assert "queued" in answers[0][0]
    assert all("cannot be retried" in answer[0] for answer in answers[1:])


@pytest.mark.asyncio
async def test_retry_failed_upload_resets_only_retryable_owned_approval():
    user_id, video_id = 7, uuid4()
    approval = SimpleNamespace(
        video_job_id=video_id, telegram_user_id=user_id, status="failed",
        error_code="youtube_upload_timeout", prompt_message_id=42,
        upload_attempt_count=3, upload_claim_token=uuid4(), upload_lease_expires_at=object(),
        next_upload_at=object(),
    )

    class Session:
        async def __aenter__(self): return self
        async def __aexit__(self, *_args): return False
        def begin(self): return self
        async def scalar(self, _statement): return approval
        async def get(self, _model, passed_user_id):
            assert passed_user_id == user_id
            return object()

    repository = Repository.__new__(Repository)
    repository.sessions = lambda: Session()
    assert await repository.retry_failed_youtube_upload(video_id, user_id) is True
    assert approval.status == "queued"
    assert approval.upload_attempt_count == 0
    assert approval.upload_claim_token is None
    assert approval.next_upload_at is None

    approval.error_code = "youtube_authorization_invalid"
    assert await repository.retry_failed_youtube_upload(video_id, user_id) is False


@pytest.mark.asyncio
async def test_telegram_video_delivery_finishes_before_consent_prompt(tmp_path):
    events = []
    mp4 = tmp_path / "approved.mp4"
    mp4.write_bytes(b"synthetic mp4 bytes")

    class Bot:
        async def send_video(self, **kwargs):
            events.append("telegram_mp4_delivered")
            assert kwargs["chat_id"] == 70
            assert kwargs.get("caption") is None
            return SimpleNamespace(video=SimpleNamespace(file_id="telegram-file-id"))

        async def send_message(self, **kwargs):
            events.append("youtube_question_sent")
            assert kwargs["chat_id"] == 70
            assert kwargs["text"] == YOUTUBE_PROMPT
            assert "YES" in str(kwargs["reply_markup"].inline_keyboard)
            assert "NO" in str(kwargs["reply_markup"].inline_keyboard)
            return SimpleNamespace(message_id=42)

    class VideoRepository:
        async def complete_story_video_delivery(self, *args, **kwargs):
            events.append("telegram_delivery_recorded")
            assert kwargs["telegram_file_id"] == "telegram-file-id"
            assert kwargs["youtube_enqueue_after"] is not None
            return True

    class ConsentRepository:
        async def complete_youtube_consent_prompt(self, *args):
            events.append("question_recorded")
            return True

    app = SimpleNamespace(bot=Bot(), bot_data={"youtube_runtime_enabled": True})
    video_worker = StoryVideoWorker.__new__(StoryVideoWorker)
    video_worker.application = app
    video_worker.settings = SimpleNamespace(
        story_video_storage_dir=tmp_path,
        youtube_upload_enqueue_after=object(),
        story_video_max_attempts=3,
    )
    video_worker.repository = VideoRepository()
    video_worker._semaphore = asyncio.Semaphore(1)
    video_worker._maintain_lease = lambda *args, **kwargs: asyncio.sleep(3600)
    video_worker._delete_progress = lambda work: asyncio.sleep(0)
    video_work = StoryVideoWorkItem(
        video_id=uuid4(), story_job_id=uuid4(), audio_asset_id=uuid4(), claim_token=uuid4(),
        telegram_user_id=7, chat_id=70, conversation_id=None, story_text="synthetic story",
        genre="adventure", language="English", emotion_analysis=None, audio_path="audio.wav",
        story_duration_seconds=60, output_path=str(mp4),
    )
    await video_worker._deliver(video_work)

    youtube_worker = YouTubeUploadWorker.__new__(YouTubeUploadWorker)
    youtube_worker.application = app
    youtube_worker.repository = ConsentRepository()
    prompt = YouTubeConsentWorkItem(
        approval_id=uuid4(), video_job_id=video_work.video_id, telegram_user_id=7,
        chat_id=70, prompt_claim_token=uuid4(), prompt_attempt_count=1,
    )
    await youtube_worker._send_consent_prompt(prompt)
    assert events == [
        "telegram_mp4_delivered", "telegram_delivery_recorded", "youtube_question_sent", "question_recorded"
    ]


@pytest.mark.asyncio
async def test_telegram_video_delivery_failure_does_not_enqueue_consent():
    events = []

    class Bot:
        async def send_video(self, **_kwargs):
            events.append("video_send_attempted")
            raise RuntimeError("Telegram delivery failed")

    class Repository:
        async def complete_story_video_delivery(self, *_args, **_kwargs):
            events.append("delivery_completed")

        async def fail_story_video_delivery(self, *_args, **_kwargs):
            events.append("delivery_failed")
            return "pending"

    worker = StoryVideoWorker.__new__(StoryVideoWorker)
    worker.application = SimpleNamespace(bot=Bot(), bot_data={"youtube_runtime_enabled": True})
    worker.settings = SimpleNamespace(story_video_storage_dir=Path("."), story_video_max_attempts=3)
    worker.repository = Repository()
    worker._semaphore = asyncio.Semaphore(1)
    worker._maintain_lease = lambda *_args, **_kwargs: asyncio.sleep(3600)
    work = StoryVideoWorkItem(
        video_id=uuid4(), story_job_id=uuid4(), audio_asset_id=uuid4(), claim_token=uuid4(),
        telegram_user_id=7, chat_id=70, conversation_id=None, story_text="story", genre="adventure",
        language="English", emotion_analysis=None, audio_path="audio.wav", story_duration_seconds=60,
        telegram_file_id="video-file-id", delivery_attempt_count=1,
    )
    await worker._deliver(work)
    assert events == ["video_send_attempted", "delivery_failed"]


class _Result:
    def __init__(self, rowcount=1):
        self.rowcount = rowcount

    def scalars(self):
        return self

    def all(self):
        return []


class _RepositorySession:
    def __init__(self, *, created_at=None, delivered_at=None):
        self.created_at = created_at
        self.delivered_at = delivered_at
        self.statements = []

    async def __aenter__(self):
        return self

    async def __aexit__(self, *_args):
        return False

    def begin(self):
        return self

    def begin_nested(self):
        return self

    async def execute(self, statement):
        self.statements.append(statement)
        return _Result()

    async def get(self, _model, _video_id):
        return SimpleNamespace(
            created_at=self.created_at, output_path="C:/video/current.mp4",
            telegram_user_id=7, chat_id=70,
        )

    async def scalar(self, _statement):
        return self.delivered_at


@pytest.mark.asyncio
async def test_pre_cutoff_video_job_does_not_create_approval_even_if_delivered_after_cutoff():
    cutoff = datetime(2026, 12, 18, tzinfo=timezone.utc)
    session = _RepositorySession(
        created_at=datetime(2026, 12, 17, tzinfo=timezone.utc),
        delivered_at=datetime(2026, 12, 19, tzinfo=timezone.utc),
    )
    repository = Repository.__new__(Repository)
    repository.sessions = lambda: session

    completed = await repository.complete_story_video_delivery(
        uuid4(), uuid4(), telegram_file_id="telegram-file", youtube_enqueue_after=cutoff,
    )

    assert completed is True
    assert all(getattr(getattr(statement, "table", None), "name", None) != "story_video_youtube_approvals"
               for statement in session.statements)


@pytest.mark.asyncio
async def test_reconciliation_query_requires_video_job_created_after_cutoff():
    from sqlalchemy.dialects import postgresql

    cutoff = datetime(2026, 12, 18, tzinfo=timezone.utc)
    session = _RepositorySession()
    repository = Repository.__new__(Repository)
    repository.sessions = lambda: session

    await repository.reconcile_missing_youtube_approvals(created_after=cutoff)

    sql = str(session.statements[0].compile(dialect=postgresql.dialect()))
    assert "story_video_jobs.created_at >=" in sql
    assert "story_video_jobs.delivered_at >=" in sql


@pytest.mark.asyncio
async def test_consent_prompt_failure_is_terminal_after_one_ambiguous_send():
    from telegram_ai_agent.stories.youtube_worker import YOUTUBE_CONSENT_PROMPT_MAX_ATTEMPTS

    assert YOUTUBE_CONSENT_PROMPT_MAX_ATTEMPTS == 1
    calls = []

    class Bot:
        async def send_message(self, **_kwargs):
            raise TimeoutError("send result uncertain")

    class Repository:
        async def fail_youtube_consent_prompt(self, *args, **kwargs):
            calls.append(kwargs)
            return "unavailable"

    worker = YouTubeUploadWorker.__new__(YouTubeUploadWorker)
    worker.application = SimpleNamespace(bot=Bot())
    worker.repository = Repository()
    await worker._send_consent_prompt(YouTubeConsentWorkItem(
        uuid4(), uuid4(), 7, 70, uuid4(), 1,
    ))
    assert calls[0]["max_attempts"] == 1


@pytest.mark.asyncio
async def test_oauth_failure_releases_state_for_owner_retry(tmp_path):
    class Repository(OAuthRepository):
        def __init__(self):
            super().__init__()
            self.reset = []

        async def reset_youtube_oauth_state(self, state_hash):
            self.reset.append(state_hash)
            return True

    repository = Repository()
    service = YouTubeService(settings(tmp_path), repository)
    try:
        state = "opaque-state"
        await service.release_oauth_attempt(state)
        assert repository.reset == [service.state_hash(state)]
    finally:
        await service.close()


@pytest.mark.asyncio
async def test_revoked_refresh_token_is_reported_as_reconnect_required(tmp_path):
    service = YouTubeService(settings(tmp_path), OAuthRepository())

    async def google(_request):
        return httpx.Response(400, json={"error": "invalid_grant"})

    await service.client.aclose()
    service.client = httpx.AsyncClient(transport=httpx.MockTransport(google))
    try:
        with pytest.raises(YouTubeFlowError) as error:
            await service._refresh_access_token("refresh")
        assert error.value.authorization_invalid is True
        assert error.value.code == "youtube_authorization_invalid"
    finally:
        await service.close()


@pytest.mark.asyncio
async def test_oauth_callback_cancelled_and_success_paths_are_user_bound():
    from aiohttp.test_utils import make_mocked_request
    from telegram_ai_agent.database.repository import YouTubeOAuthContext
    from telegram_ai_agent.stories.youtube_oauth_server import YouTubeOAuthCallbackServer

    operations = []

    class Service:
        async def release_oauth_attempt(self, state):
            operations.append(("release", state))

        async def finish_oauth(self, *, state, code):
            operations.append(("finish", state, code))
            return YouTubeOAuthContext(uuid4(), uuid4(), 7, 70, "C:/video/exact.mp4")

    sent = []

    class Bot:
        async def send_message(self, **kwargs):
            sent.append(kwargs)

    server = YouTubeOAuthCallbackServer(Service(), Bot())
    cancelled = await server.callback(make_mocked_request(
        "GET", "/youtube/oauth/callback?error=access_denied&state=state-a",
    ))
    assert cancelled.status == 400
    assert operations == [("release", "state-a")]

    success = await server.callback(make_mocked_request(
        "GET", "/youtube/oauth/callback?code=code-a&state=state-b",
    ))
    assert success.status == 200
    assert operations[-1] == ("finish", "state-b", "code-a")
    assert sent == [{
        "chat_id": 70,
        "text": "YouTube channel connected successfully. Your approved video is queued for upload.",
    }]


@pytest.mark.asyncio
async def test_oauth_callback_server_binds_once_serves_route_and_shuts_down_cleanly(caplog):
    import httpx
    from telegram_ai_agent.stories.youtube_oauth_server import YouTubeOAuthCallbackServer

    released = []

    class Service:
        async def release_oauth_attempt(self, state):
            released.append(state)

        async def finish_oauth(self, **_kwargs):
            raise AssertionError("provider-error callback must not exchange an authorization code")

    caplog.set_level("INFO", logger="telegram_ai_agent.stories.youtube_oauth_server")
    server = YouTubeOAuthCallbackServer(Service())
    await server.start("127.0.0.1", 0)
    runner, site = server.runner, server.site
    actual_port = site._server.sockets[0].getsockname()[1]
    await server.start("127.0.0.1", 0)
    assert server.runner is runner and server.site is site

    try:
        async with httpx.AsyncClient() as client:
            response = await client.get(
                f"http://127.0.0.1:{actual_port}/youtube/oauth/callback",
                params={"error": "access_denied", "state": "opaque-state-value"},
            )
            missing_route = await client.get(f"http://127.0.0.1:{actual_port}/")
        assert response.status_code == 400
        assert "connection incomplete" in response.text
        assert missing_route.status_code == 404
        assert released == ["opaque-state-value"]
        assert any(getattr(record, "callback_bind_port", None) == 0 for record in caplog.records)
    finally:
        await server.close()
        await server.close()
    assert server.runner is None and server.site is None


@pytest.mark.asyncio
async def test_callback_server_start_failure_is_logged_and_cleans_partial_runner(caplog):
    import socket
    from telegram_ai_agent.stories.youtube_oauth_server import YouTubeOAuthCallbackServer

    occupied = socket.socket()
    occupied.bind(("127.0.0.1", 0))
    occupied.listen(1)
    server = YouTubeOAuthCallbackServer(object())
    try:
        with pytest.raises(OSError):
            await server.start("127.0.0.1", occupied.getsockname()[1])
        assert server.runner is None and server.site is None
        record = next(record for record in caplog.records if record.getMessage() == "YouTube OAuth callback server start failed")
        assert record.exception_class == "OSError"
        assert isinstance(record.socket_errno, int) or isinstance(getattr(record, "socket_winerror", None), int)
    finally:
        await server.close()
        occupied.close()


@pytest.mark.asyncio
async def test_oauth_callback_error_logs_no_codes_or_tokens(caplog):
    from aiohttp.test_utils import make_mocked_request
    from telegram_ai_agent.stories.youtube import YouTubeFlowError
    from telegram_ai_agent.stories.youtube_oauth_server import YouTubeOAuthCallbackServer

    auth_code = "authorization-code-never-log-this"
    oauth_state = "opaque-state-never-log-this"

    class Service:
        async def release_oauth_attempt(self, _state):
            pass

        async def finish_oauth(self, **_kwargs):
            raise YouTubeFlowError("youtube_oauth_state_expired_or_invalid")

    server = YouTubeOAuthCallbackServer(Service())
    response = await server.callback(make_mocked_request(
        "GET", f"/youtube/oauth/callback?code={auth_code}&state={oauth_state}",
    ))
    assert response.status == 400
    record = next(record for record in caplog.records if record.getMessage() == "YouTube OAuth callback failed")
    assert record.oauth_error_code == "youtube_oauth_state_expired_or_invalid"
    assert auth_code not in caplog.text and oauth_state not in caplog.text


@pytest.mark.asyncio
async def test_terminal_retryable_upload_failure_offers_one_new_bounded_cycle():
    from telegram_ai_agent.stories.youtube_worker import YouTubeUploadWorker

    sent = []
    fail_calls = []

    class Bot:
        async def send_message(self, **kwargs):
            sent.append(kwargs)

    class Repository:
        async def fail_youtube_upload(self, *args, **kwargs):
            fail_calls.append(kwargs)
            return "failed"

    class Service:
        async def upload(self, *_args):
            raise YouTubeFlowError("youtube_upload_timeout", retryable=True)

    worker = YouTubeUploadWorker.__new__(YouTubeUploadWorker)
    worker.application = SimpleNamespace(bot=Bot())
    worker.repository = Repository()
    worker.service = Service()
    worker.settings = SimpleNamespace(youtube_max_upload_attempts=2)
    worker._semaphore = asyncio.Semaphore(1)
    worker._maintain_lease = lambda *_args: asyncio.sleep(3600)
    work = SimpleNamespace(
        approval_id=uuid4(), upload_claim_token=uuid4(), video_job_id=uuid4(),
        upload_attempt_count=2, chat_id=70,
    )
    await worker._upload(work)
    assert fail_calls[0]["retryable"] is True
    keyboard = sent[0]["reply_markup"]
    assert keyboard.inline_keyboard[0][0].text == "Retry Upload"
    assert keyboard.inline_keyboard[0][0].callback_data == f"youtube:retry:{work.video_job_id}"
