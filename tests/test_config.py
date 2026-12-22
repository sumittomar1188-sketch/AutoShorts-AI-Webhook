import pytest
from pydantic import SecretStr
from pydantic import ValidationError
from sqlalchemy.engine import make_url

from telegram_ai_agent.config import Settings


@pytest.mark.parametrize("scheme", ["postgresql://", "postgres://", "postgresql+asyncpg://"])
def test_settings_accepts_supported_postgres_url_schemes(scheme):
    settings = Settings(
        _env_file=None,
        telegram_bot_token=SecretStr("telegram-test"),
        groq_api_key=SecretStr("groq-test"),
        tavily_api_key=SecretStr("tavily-test"),
        database_url=SecretStr(f"{scheme}user:placeholder@localhost/telegram_ai_db"),
    )

    assert settings.database_url.get_secret_value().startswith(scheme)


@pytest.mark.parametrize("url", [
    "mysql://user:placeholder@localhost/telegram_ai_db",
    "sqlite:///telegram_ai_db",
    "postgresql+psycopg://user:placeholder@localhost/telegram_ai_db",
])
def test_settings_rejects_unsupported_database_url_schemes(url):
    with pytest.raises(ValidationError, match="DATABASE_URL must use a PostgreSQL URL"):
        Settings(
            _env_file=None,
            telegram_bot_token=SecretStr("telegram-test"),
            groq_api_key=SecretStr("groq-test"),
            tavily_api_key=SecretStr("tavily-test"),
            database_url=SecretStr(url),
        )


def _settings_with_webhook_url(url):
    return Settings(
        _env_file=None,
        telegram_bot_token=SecretStr("telegram-test"),
        telegram_webhook_secret=SecretStr("webhook-secret-123"),
        telegram_webhook_url=url,
        groq_api_key=SecretStr("groq-test"),
        tavily_api_key=SecretStr("tavily-test"),
        database_url=SecretStr("postgresql://user:placeholder@localhost/telegram_ai_db"),
    )


@pytest.mark.parametrize("url", [
    "https://public.example",
    "https://public.example/",
    "https://public.example:8443",
])
def test_settings_accepts_public_https_webhook_base_url(url):
    settings = _settings_with_webhook_url(url)

    assert settings.telegram_webhook_url == url.rstrip("/")


@pytest.mark.parametrize("url", [
    "http://public.example",
    "not-a-url",
    "https://",
    "https://user:pass@public.example",
    "https://public.example/telegram/webhook",
    "https://public.example?token=secret",
    "https://public.example:99999",
])
def test_settings_rejects_invalid_public_webhook_base_url(url):
    with pytest.raises(ValidationError, match="TELEGRAM_WEBHOOK_URL"):
        _settings_with_webhook_url(url)


def test_checkpoint_url_translates_asyncpg_timeout_for_psycopg():
    settings = Settings(
        telegram_bot_token=SecretStr("telegram-test"),
        groq_api_key=SecretStr("groq-test"),
        groq_model="test-model",
        tavily_api_key=SecretStr("tavily-test"),
        database_url=SecretStr(
            "postgresql://user:placeholder@localhost/telegram_ai_db?timeout=30&sslmode=require"
        ),
    )

    checkpoint_url = make_url(settings.checkpoint_database_url)

    assert checkpoint_url.drivername == "postgresql"
    assert checkpoint_url.database == "telegram_ai_db"
    assert "timeout" not in checkpoint_url.query
    assert checkpoint_url.query["connect_timeout"] == "30"
    assert checkpoint_url.query["sslmode"] == "require"


def test_asyncpg_url_translates_hosted_postgres_sslmode_to_supported_ssl_argument():
    settings = Settings(
        _env_file=None,
        telegram_bot_token=SecretStr("telegram-test"),
        groq_api_key=SecretStr("groq-test"),
        tavily_api_key=SecretStr("tavily-test"),
        database_url=SecretStr(
            "postgresql://user:placeholder@db.example/app?sslmode=verify-full"
        ),
    )

    app_url = make_url(settings.sqlalchemy_database_url)
    checkpoint_url = make_url(settings.checkpoint_database_url)
    assert app_url.drivername == "postgresql+asyncpg"
    assert app_url.query == {"ssl": "verify-full"}
    assert checkpoint_url.query == {"sslmode": "verify-full"}


def test_asyncpg_url_rejects_conflicting_ssl_and_sslmode_options():
    try:
        settings = Settings(
            _env_file=None,
            telegram_bot_token=SecretStr("telegram-test"),
            groq_api_key=SecretStr("groq-test"),
            tavily_api_key=SecretStr("tavily-test"),
            database_url=SecretStr(
                "postgresql://user:placeholder@db.example/app?ssl=require&sslmode=disable"
            ),
        )
        settings.sqlalchemy_database_url
    except ValueError as exc:
        assert "ssl and sslmode options must agree" in str(exc)
    else:
        raise AssertionError("Conflicting PostgreSQL TLS options must be rejected")


def test_settings_reject_database_override_query_parameters():
    try:
        Settings(
            telegram_bot_token=SecretStr("telegram-test"),
            groq_api_key=SecretStr("groq-test"),
            groq_model="test-model",
            tavily_api_key=SecretStr("tavily-test"),
            database_url=SecretStr(
                "postgresql://user:placeholder@localhost/telegram_ai_db?database=telegram_ai_agent_test"
            ),
        )
    except ValidationError as exc:
        assert "database override" in str(exc)
    else:
        raise AssertionError("Database override query parameters must be rejected")


def test_gemini_tts_settings_use_secret_key_and_explicit_persistent_storage(tmp_path):
    settings = Settings(
        _env_file=None,
        telegram_bot_token=SecretStr("telegram-test"),
        groq_api_key=SecretStr("groq-test"),
        tavily_api_key=SecretStr("tavily-test"),
        database_url=SecretStr("postgresql://user:placeholder@localhost/telegram_ai_db"),
        gemini_api_key=SecretStr("gemini-test"),
        story_audio_storage_dir=tmp_path.resolve(),
    )
    assert settings.story_audio_enabled is True
    assert str(settings.gemini_api_key) == "**********"
    assert settings.gemini_tts_timeout_seconds == 180
    assert settings.gemini_tts_max_attempts == 3
    assert settings.story_audio_max_concurrent_jobs == 1
    assert not hasattr(settings, "ffmpeg_binary")
    assert not hasattr(settings, "ffprobe_binary")


def test_gemini_tts_environment_names_load_into_typed_settings(tmp_path):
    env_file = tmp_path / "tts.env"
    env_file.write_text(
        "GEMINI_API_KEY=test-only-key\n"
        f"STORY_AUDIO_STORAGE_DIR={tmp_path.resolve()}\n",
        encoding="utf-8",
    )
    settings = Settings(
        _env_file=env_file,
        telegram_bot_token=SecretStr("telegram-test"),
        groq_api_key=SecretStr("groq-test"),
        tavily_api_key=SecretStr("tavily-test"),
        database_url=SecretStr("postgresql://user:placeholder@localhost/telegram_ai_db"),
    )

    assert settings.gemini_api_key is not None
    assert settings.story_audio_storage_dir == tmp_path.resolve()
    assert settings.story_audio_enabled is True
    assert "test-only-key" not in repr(settings)


def test_gemini_tts_is_disabled_without_durable_storage(tmp_path):
    settings = Settings(
        _env_file=None,
        telegram_bot_token=SecretStr("telegram-test"),
        groq_api_key=SecretStr("groq-test"),
        tavily_api_key=SecretStr("tavily-test"),
        database_url=SecretStr("postgresql://user:placeholder@localhost/telegram_ai_db"),
        gemini_api_key=SecretStr("gemini-test"),
    )
    assert settings.story_audio_enabled is False


def test_story_audio_storage_requires_absolute_path():
    try:
        Settings(
            _env_file=None,
            telegram_bot_token=SecretStr("telegram-test"),
            groq_api_key=SecretStr("groq-test"),
            tavily_api_key=SecretStr("tavily-test"),
            database_url=SecretStr("postgresql://user:placeholder@localhost/telegram_ai_db"),
            story_audio_storage_dir="relative/audio",
        )
    except ValidationError as exc:
        assert "absolute persistent path" in str(exc)
    else:
        raise AssertionError("A relative and potentially ephemeral storage path must be rejected")


def test_story_video_scene_storage_requires_absolute_path(tmp_path):
    settings = Settings(
        _env_file=None,
        telegram_bot_token=SecretStr("telegram-test"),
        groq_api_key=SecretStr("groq-test"),
        tavily_api_key=SecretStr("tavily-test"),
        database_url=SecretStr("postgresql://user:placeholder@localhost/telegram_ai_db"),
        story_video_scene_storage_dir=tmp_path.resolve() / "scenes",
    )
    assert settings.story_video_scene_storage_dir == tmp_path.resolve() / "scenes"

    with pytest.raises(ValidationError, match="STORY_VIDEO_SCENE_STORAGE_DIR must be an absolute path"):
        Settings(
            _env_file=None,
            telegram_bot_token=SecretStr("telegram-test"),
            groq_api_key=SecretStr("groq-test"),
            tavily_api_key=SecretStr("tavily-test"),
            database_url=SecretStr("postgresql://user:placeholder@localhost/telegram_ai_db"),
            story_video_scene_storage_dir="relative/scenes",
        )


def test_r2_is_off_by_default_and_retention_is_disabled():
    settings = Settings(
        _env_file=None, telegram_bot_token=SecretStr("telegram-test"),
        groq_api_key=SecretStr("groq-test"), tavily_api_key=SecretStr("tavily-test"),
        database_url=SecretStr("postgresql://user:placeholder@localhost/telegram_ai_db"),
    )
    assert settings.r2_enabled is False
    assert settings.r2_configured is False
    assert settings.media_retention_days == 0
    assert settings.local_scene_retention_days == 0


def test_r2_enabled_requires_bucket_account_and_credentials():
    try:
        Settings(
            _env_file=None, telegram_bot_token=SecretStr("telegram-test"),
            groq_api_key=SecretStr("groq-test"), tavily_api_key=SecretStr("tavily-test"),
            database_url=SecretStr("postgresql://user:placeholder@localhost/telegram_ai_db"),
            r2_enabled=True,
        )
    except ValidationError as exc:
        assert "R2_ACCOUNT_ID" in str(exc)
        assert "R2_SECRET_ACCESS_KEY" not in str(exc)
    else:
        raise AssertionError("R2 must not initialize without its typed configuration")


def test_media_retention_rejects_negative_values():
    try:
        Settings(
            _env_file=None, telegram_bot_token=SecretStr("telegram-test"),
            groq_api_key=SecretStr("groq-test"), tavily_api_key=SecretStr("tavily-test"),
            database_url=SecretStr("postgresql://user:placeholder@localhost/telegram_ai_db"),
            media_retention_days=-1,
        )
    except ValidationError as exc:
        assert "retention" in str(exc).lower()
    else:
        raise AssertionError("Negative retention must be rejected")


def test_story_video_remains_off_by_default_and_requires_explicit_configuration(tmp_path):
    settings = Settings(
        _env_file=None,
        telegram_bot_token=SecretStr("telegram-test"),
        groq_api_key=SecretStr("groq-test"),
        tavily_api_key=SecretStr("tavily-test"),
        database_url=SecretStr("postgresql://user:placeholder@localhost/telegram_ai_db"),
        gemini_api_key=SecretStr("gemini-test"),
        story_audio_storage_dir=tmp_path.resolve(),
    )
    assert settings.story_video_enabled is False
    assert settings.story_video_worker_enabled is False
    assert settings.story_video_configured is False
    assert settings.cloudflare_api_token is None


def test_story_video_configuration_requires_storage_and_provider_credentials(tmp_path):
    settings = Settings(
        _env_file=None,
        telegram_bot_token=SecretStr("telegram-test"),
        groq_api_key=SecretStr("groq-test"),
        tavily_api_key=SecretStr("tavily-test"),
        database_url=SecretStr("postgresql://user:placeholder@localhost/telegram_ai_db"),
        gemini_api_key=SecretStr("gemini-test"),
        story_audio_storage_dir=tmp_path.resolve(),
        story_video_enabled=True,
        story_video_worker_enabled=True,
        story_video_enqueue_after="2026-12-17T11:50:00Z",
        story_video_storage_dir=tmp_path.resolve() / "video",
        cloudflare_account_id="account-test",
        cloudflare_api_token=SecretStr("cloudflare-test"),
    )
    assert settings.story_video_configured is True
    assert "cloudflare-test" not in repr(settings)


def test_youtube_upload_is_disabled_by_default(tmp_path):
    settings = Settings(
        _env_file=None, telegram_bot_token=SecretStr("telegram-test"),
        groq_api_key=SecretStr("groq-test"), tavily_api_key=SecretStr("tavily-test"),
        database_url=SecretStr("postgresql://user:placeholder@localhost/telegram_ai_db"),
        gemini_api_key=SecretStr("gemini-test"), story_audio_storage_dir=tmp_path.resolve(),
    )
    assert settings.youtube_upload_enabled is False
    assert settings.youtube_upload_configured is False
    assert settings.youtube_default_privacy_status == "private"


def test_disabled_youtube_ignores_invalid_optional_settings_and_preserves_video_config(tmp_path):
    settings = Settings(
        _env_file=None, telegram_bot_token=SecretStr("telegram-test"),
        groq_api_key=SecretStr("groq-test"), tavily_api_key=SecretStr("tavily-test"),
        database_url=SecretStr("postgresql://user:placeholder@localhost/telegram_ai_db"),
        gemini_api_key=SecretStr("gemini-test"), story_audio_storage_dir=tmp_path.resolve(),
        story_video_enabled=True, story_video_worker_enabled=True,
        story_video_enqueue_after="2026-12-17T11:50:00Z",
        story_video_storage_dir=tmp_path.resolve() / "video",
        cloudflare_account_id="account-test", cloudflare_api_token=SecretStr("cloudflare-test"),
        youtube_upload_enabled=False,
        youtube_upload_enqueue_after="not-a-datetime",
        youtube_oauth_client_id="", youtube_oauth_client_secret=None,
        youtube_oauth_redirect_uri="not-a-url", youtube_token_encryption_key=SecretStr("invalid"),
        youtube_oauth_bind_port="not-a-port", youtube_http_timeout_seconds="invalid",
        youtube_max_upload_attempts="invalid", youtube_default_privacy_status="not-a-status",
    )
    assert settings.youtube_upload_configured is False
    assert settings.story_video_configured is True
    assert settings.story_audio_enabled is True
    assert settings.youtube_default_privacy_status == "private"
    assert settings.youtube_oauth_bind_port == 8765


def test_youtube_privacy_status_accepts_supported_values(tmp_path):
    from cryptography.fernet import Fernet

    for privacy in ("private", "unlisted", "public"):
        settings = Settings(
            _env_file=None, telegram_bot_token=SecretStr("telegram-test"),
            groq_api_key=SecretStr("groq-test"), tavily_api_key=SecretStr("tavily-test"),
            database_url=SecretStr("postgresql://user:placeholder@localhost/telegram_ai_db"),
            gemini_api_key=SecretStr("gemini-test"), story_audio_storage_dir=tmp_path.resolve(),
            story_video_enabled=True, story_video_worker_enabled=True,
            story_video_enqueue_after="2026-12-17T11:50:00Z",
            story_video_storage_dir=tmp_path.resolve() / "video",
            cloudflare_account_id="account-test", cloudflare_api_token=SecretStr("cloudflare-test"),
            youtube_upload_enabled=True, youtube_default_privacy_status=privacy,
            youtube_upload_enqueue_after="2026-12-18T00:00:00Z",
            youtube_oauth_client_id="client-id.apps.googleusercontent.com",
            youtube_oauth_client_secret=SecretStr("oauth-secret"),
            youtube_oauth_redirect_uri="https://bot.example.com/youtube/oauth/callback",
            youtube_token_encryption_key=SecretStr(Fernet.generate_key().decode()),
        )
        assert settings.youtube_default_privacy_status == privacy


def test_youtube_privacy_status_is_rejected_when_enabled(tmp_path):
    settings = dict(
        _env_file=None, telegram_bot_token=SecretStr("telegram-test"),
        groq_api_key=SecretStr("groq-test"), tavily_api_key=SecretStr("tavily-test"),
        database_url=SecretStr("postgresql://user:placeholder@localhost/telegram_ai_db"),
        youtube_upload_enabled=True, youtube_default_privacy_status="unlisted-public",
    )
    try:
        Settings(**settings)
    except ValidationError as exc:
        assert "YOUTUBE_DEFAULT_PRIVACY_STATUS" in str(exc)
    else:
        raise AssertionError("Unsupported YouTube privacy values must be rejected when enabled")


def test_enabled_youtube_rejects_empty_oauth_secret_and_hostless_redirect(tmp_path):
    from cryptography.fernet import Fernet

    common = dict(
        _env_file=None, telegram_bot_token=SecretStr("telegram-test"),
        groq_api_key=SecretStr("groq-test"), tavily_api_key=SecretStr("tavily-test"),
        database_url=SecretStr("postgresql://user:placeholder@localhost/telegram_ai_db"),
        gemini_api_key=SecretStr("gemini-test"), story_audio_storage_dir=tmp_path.resolve(),
        story_video_enabled=True, story_video_worker_enabled=True,
        story_video_enqueue_after="2026-12-17T11:50:00Z",
        story_video_storage_dir=tmp_path.resolve() / "video",
        cloudflare_account_id="account-test", cloudflare_api_token=SecretStr("cloudflare-test"),
        youtube_upload_enabled=True, youtube_upload_enqueue_after="2026-12-18T00:00:00Z",
        youtube_oauth_client_id="client-id.apps.googleusercontent.com",
        youtube_oauth_client_secret=SecretStr("oauth-secret"),
        youtube_oauth_redirect_uri="https://bot.example.com/youtube/oauth/callback",
        youtube_token_encryption_key=SecretStr(Fernet.generate_key().decode()),
    )
    for change in (
        {"youtube_oauth_client_secret": SecretStr("")},
        {"youtube_oauth_redirect_uri": "https:///youtube/oauth/callback"},
        {"youtube_oauth_redirect_uri": "https://bot.example.com/oauth/youtube/callback"},
    ):
        try:
            Settings(**(common | change))
        except ValidationError:
            pass
        else:
            raise AssertionError("Invalid OAuth credentials or callback URLs must fail when YouTube is enabled")


def test_youtube_upload_requires_complete_secure_configuration(tmp_path):
    from cryptography.fernet import Fernet

    settings = Settings(
        _env_file=None, telegram_bot_token=SecretStr("telegram-test"),
        groq_api_key=SecretStr("groq-test"), tavily_api_key=SecretStr("tavily-test"),
        database_url=SecretStr("postgresql://user:placeholder@localhost/telegram_ai_db"),
        gemini_api_key=SecretStr("gemini-test"), story_audio_storage_dir=tmp_path.resolve(),
        story_video_enabled=True, story_video_worker_enabled=True,
        story_video_enqueue_after="2026-12-17T11:50:00Z",
        story_video_storage_dir=tmp_path.resolve() / "video",
        cloudflare_account_id="account-test", cloudflare_api_token=SecretStr("cloudflare-test"),
        youtube_upload_enabled=True, youtube_upload_enqueue_after="2026-12-18T00:00:00Z",
        youtube_oauth_client_id="client-id.apps.googleusercontent.com",
        youtube_oauth_client_secret=SecretStr("oauth-secret"),
        youtube_oauth_redirect_uri="https://bot.example.com/youtube/oauth/callback",
        youtube_token_encryption_key=SecretStr(Fernet.generate_key().decode()),
    )
    assert settings.youtube_upload_configured is True
    assert "oauth-secret" not in repr(settings)


def test_youtube_upload_rejects_an_invalid_token_encryption_key(tmp_path):
    from cryptography.fernet import Fernet

    values = dict(
        _env_file=None, telegram_bot_token=SecretStr("telegram-test"),
        groq_api_key=SecretStr("groq-test"), tavily_api_key=SecretStr("tavily-test"),
        database_url=SecretStr("postgresql://user:placeholder@localhost/telegram_ai_db"),
        gemini_api_key=SecretStr("gemini-test"), story_audio_storage_dir=tmp_path.resolve(),
        story_video_enabled=True, story_video_worker_enabled=True,
        story_video_enqueue_after="2026-12-17T11:50:00Z",
        story_video_storage_dir=tmp_path.resolve() / "video",
        cloudflare_account_id="account-test", cloudflare_api_token=SecretStr("cloudflare-test"),
        youtube_upload_enabled=True, youtube_upload_enqueue_after="2026-12-18T00:00:00Z",
        youtube_oauth_client_id="client-id.apps.googleusercontent.com",
        youtube_oauth_client_secret=SecretStr("oauth-secret"),
        youtube_oauth_redirect_uri="https://bot.example.com/youtube/oauth/callback",
        youtube_token_encryption_key=SecretStr("invalid-key"),
    )
    try:
        Settings(**values)
    except ValidationError as exc:
        assert "valid Fernet key" in str(exc)
    else:
        raise AssertionError("Invalid YouTube refresh-token encryption keys must be rejected")
