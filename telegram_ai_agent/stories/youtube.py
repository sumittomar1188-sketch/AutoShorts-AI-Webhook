"""Consent-bound, Telegram-user-isolated YouTube OAuth and resumable uploads."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from hashlib import sha256
from pathlib import Path
import secrets
import asyncio
import re
from urllib.parse import urlencode, urlparse

import httpx
from cryptography.fernet import Fernet, InvalidToken

from telegram_ai_agent.database.repository import Repository, YouTubeUploadWorkItem
from telegram_ai_agent.observability import sanitize_log_text

GOOGLE_AUTH_URL = "https://accounts.google.com/o/oauth2/v2/auth"
GOOGLE_TOKEN_URL = "https://oauth2.googleapis.com/token"
YOUTUBE_API_URL = "https://youtube.googleapis.com/youtube/v3"
YOUTUBE_UPLOAD_URL = "https://www.googleapis.com/upload/youtube/v3/videos"
YOUTUBE_SCOPES = ("https://www.googleapis.com/auth/youtube.upload",
                  "https://www.googleapis.com/auth/youtube.readonly")


class YouTubeFlowError(RuntimeError):
    def __init__(self, code: str, *, retryable: bool = False, authorization_invalid: bool = False,
                 http_status: int | None = None, provider_error_code: str | int | None = None,
                 provider_error_message: str | None = None):
        self.code = code
        self.retryable = retryable
        self.authorization_invalid = authorization_invalid
        self.http_status = http_status
        self.provider_error_code = provider_error_code
        self.provider_error_message = provider_error_message
        super().__init__(code)


class YouTubeService:
    def __init__(self, settings, repository: Repository):
        self.settings = settings
        self.repository = repository
        self.client = httpx.AsyncClient(timeout=httpx.Timeout(settings.youtube_http_timeout_seconds))
        self.fernet = Fernet(settings.youtube_token_encryption_key.get_secret_value().encode("ascii"))

    async def close(self) -> None:
        await self.client.aclose()

    @staticmethod
    def state_hash(state: str) -> str:
        return sha256(state.encode("utf-8")).hexdigest()

    def _oauth_url(self, state: str) -> str:
        query = urlencode({
            "client_id": self.settings.youtube_oauth_client_id,
            "redirect_uri": self.settings.youtube_oauth_redirect_uri,
            "response_type": "code",
            "scope": " ".join(YOUTUBE_SCOPES),
            "state": state,
            "access_type": "offline",
            "prompt": "consent",
            "include_granted_scopes": "true",
        })
        return f"{GOOGLE_AUTH_URL}?{query}"

    async def begin_oauth(self, video_job_id, telegram_user_id: int) -> str | None:
        state = secrets.token_urlsafe(32)
        saved = await self.repository.set_youtube_oauth_state(
            video_job_id, telegram_user_id, state_hash=self.state_hash(state),
            expires_at=datetime.now(timezone.utc) + timedelta(minutes=10),
        )
        return self._oauth_url(state) if saved else None

    async def begin_reconnect(self, video_job_id, telegram_user_id: int) -> str | None:
        state = secrets.token_urlsafe(32)
        saved = await self.repository.set_youtube_reconnect_state(
            video_job_id, telegram_user_id, state_hash=self.state_hash(state),
            expires_at=datetime.now(timezone.utc) + timedelta(minutes=10),
        )
        return self._oauth_url(state) if saved else None

    async def finish_oauth(self, *, state: str, code: str):
        if not state or len(state) > 256 or not code or len(code) > 4096:
            raise YouTubeFlowError("youtube_oauth_callback_invalid")
        state_hash = self.state_hash(state)
        context = await self.repository.get_youtube_oauth_context(state_hash)
        if context is None:
            raise YouTubeFlowError("youtube_oauth_state_expired_or_invalid")
        try:
            response = await self.client.post(GOOGLE_TOKEN_URL, data={
                "code": code,
                "client_id": self.settings.youtube_oauth_client_id,
                "client_secret": self.settings.youtube_oauth_client_secret.get_secret_value(),
                "redirect_uri": self.settings.youtube_oauth_redirect_uri,
                "grant_type": "authorization_code",
            })
        except httpx.TimeoutException as exc:
            raise YouTubeFlowError("youtube_oauth_timeout", retryable=True) from exc
        except httpx.HTTPError as exc:
            raise YouTubeFlowError("youtube_oauth_connection_failed", retryable=True) from exc
        if response.status_code >= 500 or response.status_code == 429:
            raise YouTubeFlowError("youtube_oauth_provider_unavailable", retryable=True)
        if response.status_code >= 400:
            raise YouTubeFlowError("youtube_oauth_exchange_rejected")
        try:
            token_data = response.json()
            access_token = token_data["access_token"]
            refresh_token = token_data.get("refresh_token")
            scopes = token_data.get("scope")
        except (ValueError, KeyError, TypeError) as exc:
            raise YouTubeFlowError("youtube_oauth_response_invalid") from exc
        if not isinstance(access_token, str) or not access_token:
            raise YouTubeFlowError("youtube_oauth_response_invalid")
        if not refresh_token:
            account = await self.repository.get_youtube_account(context.telegram_user_id)
            if account is None:
                raise YouTubeFlowError("youtube_refresh_token_missing")
            refresh_token = self.decrypt_refresh_token(account.encrypted_refresh_token)
        channel = await self._verify_channel(access_token)
        encrypted = self.encrypt_refresh_token(refresh_token)
        saved = await self.repository.complete_youtube_oauth(
            state_hash, channel_id=channel["id"], channel_title=channel["title"],
            encrypted_refresh_token=encrypted, scopes=scopes if isinstance(scopes, str) else None,
        )
        if not saved:
            raise YouTubeFlowError("youtube_oauth_state_already_used")
        return context

    async def release_oauth_attempt(self, state: str) -> None:
        if isinstance(state, str) and state and len(state) <= 256:
            await self.repository.reset_youtube_oauth_state(self.state_hash(state))

    async def _verify_channel(self, access_token: str) -> dict[str, str]:
        try:
            response = await self.client.get(
                f"{YOUTUBE_API_URL}/channels", params={"part": "snippet", "mine": "true"},
                headers={"Authorization": f"Bearer {access_token}"},
            )
        except httpx.TimeoutException as exc:
            raise YouTubeFlowError("youtube_channel_check_timeout", retryable=True) from exc
        except httpx.HTTPError as exc:
            raise YouTubeFlowError("youtube_channel_check_failed", retryable=True) from exc
        if response.status_code >= 500 or response.status_code == 429:
            raise YouTubeFlowError("youtube_channel_check_unavailable", retryable=True)
        if response.status_code == 401:
            raise YouTubeFlowError("youtube_authorization_invalid", authorization_invalid=True)
        if response.status_code >= 400:
            raise YouTubeFlowError("youtube_channel_check_rejected")
        try:
            items = response.json().get("items", [])
            first = items[0]
            channel_id = first["id"]
            title = first["snippet"]["title"]
        except (ValueError, KeyError, IndexError, TypeError, AttributeError) as exc:
            raise YouTubeFlowError("youtube_channel_not_found") from exc
        if not isinstance(channel_id, str) or not isinstance(title, str):
            raise YouTubeFlowError("youtube_channel_response_invalid")
        return {"id": channel_id[:128], "title": title[:255]}

    def encrypt_refresh_token(self, refresh_token: str) -> str:
        return self.fernet.encrypt(refresh_token.encode("utf-8")).decode("ascii")

    def decrypt_refresh_token(self, encrypted: str) -> str:
        try:
            return self.fernet.decrypt(encrypted.encode("ascii")).decode("utf-8")
        except (InvalidToken, UnicodeError, ValueError) as exc:
            raise YouTubeFlowError("youtube_token_decryption_failed") from exc

    async def upload(self, work: YouTubeUploadWorkItem, persist_session) -> str:
        root = Path(self.settings.story_video_storage_dir).resolve()
        path = Path(work.mp4_path).resolve()
        if not path.is_relative_to(root) or not path.is_file() or path.stat().st_size <= 0:
            raise YouTubeFlowError("youtube_approved_mp4_unavailable")
        refresh_token = self.decrypt_refresh_token(work.encrypted_refresh_token)
        access_token = await self._refresh_access_token(refresh_token)
        size = path.stat().st_size
        topic = self._clean_metadata_text(work.story_topic, 80) or "Story"
        genre = self._clean_metadata_text(work.genre, 40) or "story"
        language = self._clean_metadata_text(work.language, 40) or "English"
        if work.metadata_json is not None:
            from telegram_ai_agent.stories.youtube_metadata import YouTubeMetadata
            details = YouTubeMetadata.model_validate(work.metadata_json).model_dump()
            description = details["description"]
            hashtags = " ".join(details["hashtags"])
            if hashtags and hashtags not in description:
                description = (description.rstrip() + "\n\n" + hashtags)[:5000]
            default_language = {"english": "en", "hindi": "hi"}.get(details["language"].casefold())
            if default_language is None:
                raise YouTubeFlowError("youtube_metadata_language_unsupported")
            snippet = {
                "title": details["title"], "description": description,
                "tags": details["tags"], "categoryId": details["category_id"],
                "defaultLanguage": default_language,
            }
        else:
            # Keep compatibility for previously approved legacy work items.
            snippet = {
                "title": self._clean_metadata_text(f"AutoShorts AI | {topic}", 100),
                "description": f"A {genre} story video created with AutoShorts AI. Narration language: {language}.",
                "tags": ["AutoShorts AI", "AI story", genre, language],
                "categoryId": "22",
            }
        metadata = {"snippet": snippet, "status": {
            "privacyStatus": work.privacy_status or self.settings.youtube_default_privacy_status,
            "selfDeclaredMadeForKids": bool(work.made_for_kids),
        }}
        if work.resumable_session_encrypted:
            upload_url = self.decrypt_refresh_token(work.resumable_session_encrypted)
            self._validate_resumable_url(upload_url)
            offset, completed_id = await self._probe_upload(upload_url, access_token, size)
            if completed_id:
                return completed_id
        else:
            try:
                init = await self.client.post(
                    YOUTUBE_UPLOAD_URL,
                    params={"uploadType": "resumable", "part": "snippet,status"},
                    headers={
                        "Authorization": f"Bearer {access_token}",
                        "Content-Type": "application/json; charset=UTF-8",
                        "X-Upload-Content-Type": "video/mp4",
                        "X-Upload-Content-Length": str(size),
                    }, json=metadata,
                )
            except httpx.TimeoutException as exc:
                raise YouTubeFlowError("youtube_upload_initialize_timeout", retryable=True) from exc
            except httpx.HTTPError as exc:
                raise YouTubeFlowError("youtube_upload_initialize_failed", retryable=True) from exc
            sensitive_metadata = tuple(
                value for value in (snippet.get("title"), snippet.get("description"), *snippet.get("tags", []))
                if isinstance(value, str) and value
            )
            self._check_response(init, stage="youtube_upload_initialize", sensitive_texts=sensitive_metadata)
            upload_url = init.headers.get("Location")
            self._validate_resumable_url(upload_url)
            persisted = await persist_session(self.encrypt_refresh_token(upload_url))
            if not persisted:
                raise YouTubeFlowError("youtube_upload_claim_lost")
            offset = 0

        with path.open("rb") as source:
            source.seek(offset)
            while offset < size:
                chunk = await asyncio.to_thread(source.read, min(8 * 1024 * 1024, size - offset))
                if not chunk:
                    raise YouTubeFlowError("youtube_upload_file_read_failed", retryable=True)
                end = offset + len(chunk) - 1
                try:
                    uploaded = await self.client.put(
                        upload_url, content=chunk, headers={
                            "Authorization": f"Bearer {access_token}",
                            "Content-Type": "video/mp4", "Content-Length": str(len(chunk)),
                            "Content-Range": f"bytes {offset}-{end}/{size}",
                        },
                    )
                except httpx.TimeoutException as exc:
                    raise YouTubeFlowError("youtube_upload_timeout", retryable=True) from exc
                except httpx.HTTPError as exc:
                    raise YouTubeFlowError("youtube_upload_connection_failed", retryable=True) from exc
                if uploaded.status_code in {200, 201}:
                    return self._video_id(uploaded)
                if uploaded.status_code == 308:
                    offset = self._accepted_offset(uploaded.headers.get("Range"))
                    source.seek(offset)
                    continue
                self._check_response(uploaded, stage="youtube_upload", sensitive_texts=sensitive_metadata)
                raise YouTubeFlowError("youtube_upload_response_invalid")
        raise YouTubeFlowError("youtube_upload_incomplete", retryable=True)

    async def _probe_upload(self, upload_url: str, access_token: str, size: int) -> tuple[int, str | None]:
        try:
            response = await self.client.put(upload_url, content=b"", headers={
                "Authorization": f"Bearer {access_token}", "Content-Length": "0",
                "Content-Range": f"bytes */{size}",
            })
        except httpx.TimeoutException as exc:
            raise YouTubeFlowError("youtube_upload_resume_timeout", retryable=True) from exc
        except httpx.HTTPError as exc:
            raise YouTubeFlowError("youtube_upload_resume_failed", retryable=True) from exc
        if response.status_code in {200, 201}:
            return size, self._video_id(response)
        if response.status_code == 308:
            return self._accepted_offset(response.headers.get("Range")), None
        if response.status_code in {404, 410}:
            raise YouTubeFlowError("youtube_upload_session_expired")
        self._check_response(response, stage="youtube_upload_resume")
        raise YouTubeFlowError("youtube_upload_resume_invalid")

    @staticmethod
    def _accepted_offset(value: str | None) -> int:
        if not value:
            return 0
        try:
            prefix, last = value.split("=", 1)
            if prefix != "bytes" or "-" not in last:
                raise ValueError
            return int(last.rsplit("-", 1)[1]) + 1
        except (ValueError, TypeError) as exc:
            raise YouTubeFlowError("youtube_upload_range_invalid") from exc

    @staticmethod
    def _clean_metadata_text(value: str, max_length: int) -> str:
        value = re.sub(r"[\x00-\x1f\x7f]+", " ", str(value or ""))
        return " ".join(value.split())[:max_length]

    @staticmethod
    def _video_id(response: httpx.Response) -> str:
        try:
            video_id = response.json()["id"]
        except (ValueError, KeyError, TypeError) as exc:
            raise YouTubeFlowError("youtube_upload_response_invalid") from exc
        if not isinstance(video_id, str) or not video_id:
            raise YouTubeFlowError("youtube_upload_response_invalid")
        return video_id[:128]

    @staticmethod
    def _validate_resumable_url(upload_url: str | None) -> None:
        parsed = urlparse(upload_url or "")
        hostname = (parsed.hostname or "").lower()
        if (parsed.scheme != "https"
                or not (hostname == "googleapis.com" or hostname.endswith(".googleapis.com"))):
            raise YouTubeFlowError("youtube_resumable_url_invalid")

    async def _refresh_access_token(self, refresh_token: str) -> str:
        try:
            response = await self.client.post(GOOGLE_TOKEN_URL, data={
                "client_id": self.settings.youtube_oauth_client_id,
                "client_secret": self.settings.youtube_oauth_client_secret.get_secret_value(),
                "refresh_token": refresh_token, "grant_type": "refresh_token",
            })
        except httpx.TimeoutException as exc:
            raise YouTubeFlowError("youtube_token_refresh_timeout", retryable=True) from exc
        except httpx.HTTPError as exc:
            raise YouTubeFlowError("youtube_token_refresh_failed", retryable=True) from exc
        if response.status_code == 401 or response.status_code == 400:
            raise YouTubeFlowError("youtube_authorization_invalid", authorization_invalid=True)
        if response.status_code >= 500 or response.status_code == 429:
            raise YouTubeFlowError("youtube_token_refresh_unavailable", retryable=True)
        if response.status_code >= 400:
            raise YouTubeFlowError("youtube_token_refresh_rejected")
        try:
            token = response.json()["access_token"]
        except (ValueError, KeyError, TypeError) as exc:
            raise YouTubeFlowError("youtube_token_response_invalid") from exc
        if not isinstance(token, str) or not token:
            raise YouTubeFlowError("youtube_token_response_invalid")
        return token

    @staticmethod
    def _check_response(response: httpx.Response, *, stage: str,
                        sensitive_texts: tuple[str, ...] = ()) -> None:
        if response.status_code >= 500 or response.status_code == 429:
            raise YouTubeFlowError(f"{stage}_provider_unavailable", retryable=True)
        if response.status_code == 401:
            raise YouTubeFlowError("youtube_authorization_invalid", authorization_invalid=True)
        if response.status_code >= 400:
            provider_code = None
            provider_message = None
            try:
                body = response.json()
                error = body.get("error", {}) if isinstance(body, dict) else {}
                if isinstance(error, dict):
                    candidate = error.get("code")
                    if isinstance(candidate, int):
                        provider_code = candidate
                    errors = error.get("errors")
                    if isinstance(errors, list) and errors and isinstance(errors[0], dict):
                        reason = errors[0].get("reason")
                        if isinstance(reason, str) and re.fullmatch(r"[A-Za-z0-9_.-]{1,100}", reason):
                            provider_code = reason
                    message = error.get("message")
                    if isinstance(message, str):
                        provider_message = sanitize_log_text(message, sensitive_texts=sensitive_texts)
            except (ValueError, AttributeError, TypeError):
                pass
            raise YouTubeFlowError(
                f"{stage}_rejected", http_status=response.status_code,
                provider_error_code=provider_code, provider_error_message=provider_message,
            )
