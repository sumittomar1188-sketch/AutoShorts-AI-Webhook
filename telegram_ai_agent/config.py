from functools import lru_cache
from datetime import datetime
from pathlib import Path
import re
from urllib.parse import urlparse, urlsplit

from pydantic import SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict
from sqlalchemy.engine import make_url


class Settings(BaseSettings):
    telegram_bot_token: SecretStr
    telegram_webhook_secret: SecretStr | None = None
    telegram_webhook_url: str | None = None
    telegram_webhook_path: str = "/telegram/webhook"
    webhook_host: str = "127.0.0.1"
    webhook_port: int = 8012
    groq_api_key: SecretStr
    groq_model: str = "llama-3.3-70b-versatile"
    tavily_api_key: SecretStr
    database_url: SecretStr
    gemini_api_key: SecretStr | None = None
    story_audio_storage_dir: Path | None = None
    gemini_tts_timeout_seconds: float = 180.0
    gemini_tts_max_attempts: int = 3
    gemini_tts_retry_base_seconds: float = 5.0
    story_audio_max_concurrent_jobs: int = 1
    story_audio_job_lease_seconds: int = 300
    story_video_enabled: bool = False
    story_video_worker_enabled: bool = False
    story_video_enqueue_after: datetime | None = None
    story_video_storage_dir: Path | None = None
    story_video_scene_storage_dir: Path | None = None
    story_video_max_concurrent_jobs: int = 1
    story_video_max_attempts: int = 3
    story_video_lease_seconds: int = 900
    story_video_poll_seconds: float = 2.0
    story_video_http_timeout_seconds: float = 300.0
    story_video_ffmpeg: str = "ffmpeg"
    story_video_ffprobe: str = "ffprobe"
    story_video_music_dir: Path | None = None
    cloudflare_account_id: str | None = None
    cloudflare_api_token: SecretStr | None = None
    youtube_upload_enabled: bool = False
    youtube_default_privacy_status: str = "private"
    youtube_upload_enqueue_after: datetime | None = None
    youtube_oauth_client_id: str | None = None
    youtube_oauth_client_secret: SecretStr | None = None
    youtube_oauth_redirect_uri: str | None = None
    youtube_token_encryption_key: SecretStr | None = None
    youtube_oauth_bind_host: str = "127.0.0.1"
    youtube_oauth_bind_port: int = 8765
    youtube_http_timeout_seconds: float = 120.0
    youtube_max_upload_attempts: int = 3
    log_level: str = "INFO"
    llm_timeout_seconds: float = 25.0
    max_message_length: int = 4000
    langgraph_strict_msgpack: bool = True
    max_context_tokens: int = 6000
    keep_recent_context_tokens: int = 2200
    context_reserved_tokens: int = 1400
    groq_max_retries: int = 1
    groq_max_inline_retry_after_seconds: float = 30.0
    groq_max_concurrent_requests: int = 4
    groq_retry_base_seconds: float = 0.5
    groq_retry_max_seconds: float = 5.0
    groq_max_output_tokens: int = 700
    story_max_output_tokens: int = 4096
    tavily_max_results: int = 3
    tavily_result_max_chars: int = 700
    tavily_timeout_seconds: float = 10.0
    tavily_max_retries: int = 1
    story_english_narration_wpm: int = 130
    story_hindi_narration_wpm: int = 105
    story_max_revision_attempts: int = 2
    story_max_language_correction_attempts: int = 2
    story_max_emotion_attempts: int = 2
    story_max_concurrent_jobs: int = 2
    story_max_job_attempts: int = 3
    story_job_lease_seconds: int = 120
    story_worker_poll_seconds: float = 1.0
    r2_enabled: bool = False
    r2_account_id: str | None = None
    r2_bucket_name: str | None = None
    r2_access_key_id: SecretStr | None = None
    r2_secret_access_key: SecretStr | None = None
    media_retention_days: int = 0
    local_scene_retention_days: int = 0

    @field_validator("telegram_webhook_path")
    @classmethod
    def validate_telegram_webhook_path(cls, value: str) -> str:
        if not re.fullmatch(r"/[A-Za-z0-9/_-]{0,255}", value) or value.startswith("//"):
            raise ValueError("telegram_webhook_path must be a simple absolute URL path")
        return value

    @field_validator("telegram_webhook_url", mode="before")
    @classmethod
    def empty_telegram_webhook_url_is_unconfigured(cls, value):
        return None if isinstance(value, str) and not value.strip() else value

    @field_validator("telegram_webhook_url")
    @classmethod
    def validate_telegram_webhook_url(cls, value: str | None) -> str | None:
        if value is None:
            return None
        try:
            parsed = urlsplit(value)
            port = parsed.port
        except ValueError as exc:
            raise ValueError("TELEGRAM_WEBHOOK_URL must be a valid public HTTPS base URL") from exc
        if (
            parsed.scheme != "https"
            or not parsed.hostname
            or parsed.username is not None
            or parsed.password is not None
            or parsed.path not in {"", "/"}
            or parsed.query
            or parsed.fragment
            or (port is not None and not 1 <= port <= 65535)
        ):
            raise ValueError("TELEGRAM_WEBHOOK_URL must be a valid public HTTPS base URL")
        return value.rstrip("/")

    @field_validator("webhook_port")
    @classmethod
    def validate_webhook_port(cls, value: int) -> int:
        if not 1 <= value <= 65535:
            raise ValueError("webhook_port must be between 1 and 65535")
        return value

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    @model_validator(mode="before")
    @classmethod
    def ignore_youtube_settings_when_disabled(cls, values):
        """Keep optional YouTube configuration from blocking unrelated bot startup."""
        if not isinstance(values, dict):
            return values
        enabled = values.get("youtube_upload_enabled", False)
        if isinstance(enabled, str):
            enabled = enabled.strip().lower() in {"1", "true", "yes", "on"}
        if enabled:
            return values
        normalized = dict(values)
        normalized.update({
            "youtube_default_privacy_status": "private",
            "youtube_upload_enqueue_after": None,
            "youtube_oauth_client_id": None,
            "youtube_oauth_client_secret": None,
            "youtube_oauth_redirect_uri": None,
            "youtube_token_encryption_key": None,
            "youtube_oauth_bind_host": "127.0.0.1",
            "youtube_oauth_bind_port": 8765,
            "youtube_http_timeout_seconds": 120.0,
            "youtube_max_upload_attempts": 3,
        })
        return normalized

    @field_validator("gemini_api_key", mode="before")
    @classmethod
    def empty_gemini_key_is_unconfigured(cls, value):
        return None if value == "" else value

    @field_validator("cloudflare_account_id", mode="before")
    @classmethod
    def empty_cloudflare_account_is_unconfigured(cls, value):
        return None if value == "" else value

    @field_validator("cloudflare_account_id")
    @classmethod
    def validate_cloudflare_account_id(cls, value):
        if value is not None and not re.fullmatch(r"[A-Za-z0-9_-]{1,128}", value):
            raise ValueError("CLOUDFLARE_ACCOUNT_ID has an invalid format")
        return value

    @field_validator("cloudflare_api_token", mode="before")
    @classmethod
    def empty_cloudflare_token_is_unconfigured(cls, value):
        return None if value == "" else value

    @field_validator("database_url")
    @classmethod
    def validate_postgres_url(cls, value: SecretStr) -> SecretStr:
        url = value.get_secret_value()
        if not url.startswith(("postgresql://", "postgres://", "postgresql+asyncpg://")):
            raise ValueError("DATABASE_URL must use a PostgreSQL URL")
        parsed = make_url(url)
        override_keys = {str(key).lower() for key in parsed.query}.intersection(
            {"database", "dbname", "service", "servicefile"}
        )
        if override_keys:
            raise ValueError("DATABASE_URL must not contain database override or service parameters")
        return value

    @model_validator(mode="after")
    def validate_runtime_limits(self) -> "Settings":
        if self.max_context_tokens <= 0 or self.context_reserved_tokens < 0 or self.keep_recent_context_tokens <= 0:
            raise ValueError("Context token limits must be positive, with non-negative reserved tokens")
        if self.max_context_tokens <= self.context_reserved_tokens:
            raise ValueError("MAX_CONTEXT_TOKENS must exceed CONTEXT_RESERVED_TOKENS")
        if self.keep_recent_context_tokens >= self.max_context_tokens - self.context_reserved_tokens:
            raise ValueError("KEEP_RECENT_CONTEXT_TOKENS must leave room for system and tool instructions")
        if not 0 <= self.groq_max_retries <= 3:
            raise ValueError("GROQ_MAX_RETRIES must be between 0 and 3")
        if self.groq_max_inline_retry_after_seconds < 0:
            raise ValueError("GROQ_MAX_INLINE_RETRY_AFTER_SECONDS must be non-negative")
        if self.groq_max_concurrent_requests < 1:
            raise ValueError("GROQ_MAX_CONCURRENT_REQUESTS must be at least 1")
        if self.groq_max_output_tokens < 1 or self.max_message_length < 1:
            raise ValueError("Message and model output limits must be positive")
        if self.story_max_output_tokens < 1024:
            raise ValueError("STORY_MAX_OUTPUT_TOKENS must be at least 1024")
        if not 0 <= self.tavily_max_retries <= 2:
            raise ValueError("TAVILY_MAX_RETRIES must be between 0 and 2")
        if self.tavily_max_results < 1 or self.tavily_result_max_chars < 1:
            raise ValueError("Tavily result limits must be positive")
        if self.groq_retry_base_seconds <= 0 or self.groq_retry_max_seconds < self.groq_retry_base_seconds:
            raise ValueError("Groq retry delays must be positive and maximum must be at least the base delay")
        if self.llm_timeout_seconds <= 0 or self.tavily_timeout_seconds <= 0:
            raise ValueError("Provider timeouts must be positive")
        if self.story_english_narration_wpm < 40 or self.story_hindi_narration_wpm < 40:
            raise ValueError("Story narration speeds must be at least 40 words per minute")
        if not 0 <= self.story_max_revision_attempts <= 4:
            raise ValueError("STORY_MAX_REVISION_ATTEMPTS must be between 0 and 4")
        if not 0 <= self.story_max_language_correction_attempts <= 3:
            raise ValueError("STORY_MAX_LANGUAGE_CORRECTION_ATTEMPTS must be between 0 and 3")
        if not 1 <= self.story_max_emotion_attempts <= 4:
            raise ValueError("STORY_MAX_EMOTION_ATTEMPTS must be between 1 and 4")
        if self.story_max_concurrent_jobs < 1 or self.story_max_job_attempts < 1:
            raise ValueError("Story job concurrency and attempts must be positive")
        if self.story_job_lease_seconds < 30 or self.story_worker_poll_seconds <= 0:
            raise ValueError("Story worker lease and poll intervals must be positive")
        if self.gemini_tts_timeout_seconds <= 0 or not 1 <= self.gemini_tts_max_attempts <= 5:
            raise ValueError("Gemini TTS timeout must be positive and attempts must be between 1 and 5")
        if self.gemini_tts_retry_base_seconds <= 0 or self.story_audio_max_concurrent_jobs < 1:
            raise ValueError("Gemini TTS retry delay and audio concurrency must be positive")
        if self.story_audio_job_lease_seconds < self.gemini_tts_timeout_seconds:
            raise ValueError("STORY_AUDIO_JOB_LEASE_SECONDS must be at least the Gemini TTS timeout")
        if self.story_audio_storage_dir is not None and not self.story_audio_storage_dir.is_absolute():
            raise ValueError("STORY_AUDIO_STORAGE_DIR must be an absolute persistent path")
        if self.story_video_max_concurrent_jobs < 1 or self.story_video_max_attempts < 1:
            raise ValueError("Story video concurrency and attempts must be positive")
        if self.story_video_lease_seconds < self.story_video_http_timeout_seconds or self.story_video_poll_seconds <= 0:
            raise ValueError("Story video lease must cover provider timeout and poll interval must be positive")
        if self.story_video_http_timeout_seconds <= 0:
            raise ValueError("STORY_VIDEO_HTTP_TIMEOUT_SECONDS must be positive")
        if self.media_retention_days < 0 or self.local_scene_retention_days < 0:
            raise ValueError("Media retention days must be non-negative; zero means retain indefinitely")
        if self.media_retention_days > 0 and not self.r2_enabled:
            raise ValueError("MEDIA_RETENTION_DAYS requires R2_ENABLED=true")
        if self.local_scene_retention_days > 0 and self.story_video_storage_dir is None:
            raise ValueError("LOCAL_SCENE_RETENTION_DAYS requires STORY_VIDEO_STORAGE_DIR")
        if self.r2_enabled:
            if not self.r2_account_id or not re.fullmatch(r"[A-Za-z0-9_-]{1,128}", self.r2_account_id):
                raise ValueError("R2_ACCOUNT_ID is required and must have a valid format when R2 is enabled")
            if not self.r2_bucket_name or not re.fullmatch(r"[A-Za-z0-9._-]{3,63}", self.r2_bucket_name):
                raise ValueError("R2_BUCKET_NAME is required and must have a valid format when R2 is enabled")
            if (self.r2_access_key_id is None or not self.r2_access_key_id.get_secret_value()
                    or self.r2_secret_access_key is None or not self.r2_secret_access_key.get_secret_value()):
                raise ValueError("R2 credentials are required when R2 is enabled")
        if self.youtube_upload_enabled:
            if self.youtube_oauth_bind_port < 1 or self.youtube_oauth_bind_port > 65535:
                raise ValueError("YOUTUBE_OAUTH_BIND_PORT must be between 1 and 65535")
            if self.youtube_http_timeout_seconds <= 0 or not 1 <= self.youtube_max_upload_attempts <= 5:
                raise ValueError("YouTube timeout and upload attempts are invalid")
            if self.youtube_default_privacy_status not in {"private", "unlisted", "public"}:
                raise ValueError("YOUTUBE_DEFAULT_PRIVACY_STATUS must be private, unlisted, or public")
            if (not self.youtube_oauth_client_id or self.youtube_oauth_client_secret is None
                    or not self.youtube_oauth_client_secret.get_secret_value()
                    or not self.youtube_oauth_redirect_uri or self.youtube_token_encryption_key is None
                    or self.youtube_upload_enqueue_after is None):
                raise ValueError("YouTube OAuth, encryption, redirect and enqueue cutoff settings are required")
            if self.youtube_upload_enqueue_after.tzinfo is None:
                raise ValueError("YOUTUBE_UPLOAD_ENQUEUE_AFTER must include a timezone")
            redirect_uri = urlparse(self.youtube_oauth_redirect_uri)
            if (redirect_uri.scheme != "https" or not redirect_uri.hostname
                    or redirect_uri.username or redirect_uri.password):
                raise ValueError("YOUTUBE_OAUTH_REDIRECT_URI must use HTTPS")
            if redirect_uri.path != "/youtube/oauth/callback":
                raise ValueError("YOUTUBE_OAUTH_REDIRECT_URI must end in /youtube/oauth/callback")
            if not self.story_video_configured:
                raise ValueError("YouTube uploads require the Story Video pipeline to be fully configured")
            try:
                from cryptography.fernet import Fernet
                Fernet(self.youtube_token_encryption_key.get_secret_value().encode("ascii"))
            except Exception as exc:
                raise ValueError("YOUTUBE_TOKEN_ENCRYPTION_KEY must be a valid Fernet key") from exc
        if self.story_video_enabled and self.story_video_worker_enabled:
            if self.story_video_enqueue_after is None:
                raise ValueError("STORY_VIDEO_ENQUEUE_AFTER is required to avoid backfilling historical stories")
            if self.story_video_enqueue_after.tzinfo is None:
                raise ValueError("STORY_VIDEO_ENQUEUE_AFTER must include a timezone")
        for name in ("story_video_storage_dir", "story_video_scene_storage_dir", "story_video_music_dir"):
            value = getattr(self, name)
            if value is not None and not value.is_absolute():
                raise ValueError(f"{name.upper()} must be an absolute path")
        return self

    @property
    def story_audio_enabled(self) -> bool:
        return self.gemini_api_key is not None and self.story_audio_storage_dir is not None

    @property
    def story_video_configured(self) -> bool:
        return bool(
            self.story_video_enabled and self.story_video_worker_enabled
            and self.story_video_enqueue_after is not None
            and self.story_video_storage_dir is not None
            and self.cloudflare_account_id and self.cloudflare_api_token is not None
            and self.story_audio_enabled
        )

    @property
    def youtube_upload_configured(self) -> bool:
        return bool(self.youtube_upload_enabled)

    @property
    def r2_configured(self) -> bool:
        return bool(self.r2_enabled)

    @property
    def sqlalchemy_database_url(self) -> str:
        url = make_url(self.database_url.get_secret_value())
        query = dict(url.query)
        # Hosted PostgreSQL providers commonly give libpq-style ``sslmode``.
        # SQLAlchemy's asyncpg dialect forwards query keys directly, while
        # asyncpg expects ``ssl``. Keep the psycopg/checkpointer URL unchanged.
        sslmode = query.pop("sslmode", None)
        ssl = query.get("ssl")
        if sslmode is not None:
            if ssl is not None and ssl != sslmode:
                raise ValueError("DATABASE_URL ssl and sslmode options must agree")
            query["ssl"] = sslmode
        return url.set(drivername="postgresql+asyncpg", query=query).render_as_string(
            hide_password=False
        )

    @property
    def checkpoint_database_url(self) -> str:
        url = make_url(self.database_url.get_secret_value())
        query = dict(url.query)
        # The application engine uses asyncpg's ``timeout`` option. LangGraph's
        # PostgreSQL saver uses psycopg/libpq, where the equivalent is
        # ``connect_timeout``; forwarding ``timeout`` prevents startup.
        if "timeout" in query and "connect_timeout" not in query:
            query["connect_timeout"] = query.pop("timeout")
        else:
            query.pop("timeout", None)
        return url.set(drivername="postgresql", query=query).render_as_string(
            hide_password=False
        )


@lru_cache
def get_settings() -> Settings:
    return Settings()
