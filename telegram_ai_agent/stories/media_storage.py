"""Private, idempotent Cloudflare R2 storage for canonical story media.

Only the original WAV and validated final MP4 are accepted. Scene images and
derived YouTube renders stay local and are never uploaded by this module.
"""

import asyncio
import hashlib
import logging
import os
from pathlib import Path
import re
from uuid import UUID

from telegram_ai_agent.config import Settings

logger = logging.getLogger(__name__)


class MediaStorageError(RuntimeError):
    def __init__(self, code: str, *, exception_class: str | None = None):
        self.code = code
        self.exception_class = exception_class
        super().__init__(code)


def object_key(telegram_user_id: int, story_job_id: UUID, media_kind: str) -> str:
    if telegram_user_id <= 0 or media_kind not in {"narration_wav", "final_video_mp4"}:
        raise ValueError("invalid_story_media_association")
    suffix = "narration.wav" if media_kind == "narration_wav" else "final_video.mp4"
    return f"users/{telegram_user_id}/{story_job_id}/{suffix}"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


class R2MediaStore:
    """Small async facade over the synchronous S3-compatible boto3 client."""

    def __init__(self, settings: Settings, *, client=None):
        if not settings.r2_enabled:
            raise ValueError("R2 is not enabled")
        self.bucket = settings.r2_bucket_name
        self.client = client
        if self.client is None:
            try:
                import boto3
            except ImportError as exc:
                raise RuntimeError("boto3 dependency is unavailable") from exc
            self.client = boto3.client(
                "s3",
                endpoint_url=f"https://{settings.r2_account_id}.r2.cloudflarestorage.com",
                region_name="auto",
                aws_access_key_id=settings.r2_access_key_id.get_secret_value(),
                aws_secret_access_key=settings.r2_secret_access_key.get_secret_value(),
            )

    def close(self) -> None:
        close = getattr(self.client, "close", None)
        if callable(close):
            close()

    async def upload_file(
        self, path: Path, *, key: str, checksum_sha256: str, content_type: str,
    ) -> None:
        if not path.is_file() or path.stat().st_size <= 0:
            raise MediaStorageError("media_upload_source_missing")
        if sha256_file(path) != checksum_sha256:
            raise MediaStorageError("media_upload_checksum_mismatch")

        def upload():
            with path.open("rb") as body:
                self.client.put_object(
                    Bucket=self.bucket, Key=key, Body=body, ContentType=content_type,
                    Metadata={"sha256": checksum_sha256},
                )

        try:
            await asyncio.to_thread(upload)
        except Exception as exc:
            logger.error("R2 media upload failed", extra={
                "media_kind": "narration_wav" if content_type == "audio/wav" else "final_video_mp4",
                "exception_class": type(exc).__name__,
            })
            raise MediaStorageError("r2_media_upload_failed", exception_class=type(exc).__name__) from None

    async def download_file(
        self, *, key: str, destination: Path, expected_checksum: str, expected_size: int,
        storage_root: Path,
    ) -> Path:
        root = storage_root.resolve()
        target = destination.resolve()
        if not target.is_relative_to(root):
            raise MediaStorageError("media_download_path_outside_storage")

        await asyncio.to_thread(target.parent.mkdir, parents=True, exist_ok=True)
        temporary = target.with_name(target.name + ".download.tmp")

        def download() -> tuple[int, str]:
            response = self.client.get_object(Bucket=self.bucket, Key=key)
            body = response["Body"]
            digest = hashlib.sha256()
            size = 0
            try:
                with temporary.open("wb") as output:
                    while True:
                        block = body.read(1024 * 1024)
                        if not block:
                            break
                        output.write(block)
                        digest.update(block)
                        size += len(block)
            finally:
                body.close()
            return size, digest.hexdigest()

        try:
            size, digest = await asyncio.to_thread(download)
        except Exception as exc:
            try:
                temporary.unlink(missing_ok=True)
            except OSError:
                pass
            raise MediaStorageError("r2_media_download_failed", exception_class=type(exc).__name__) from None
        if size != expected_size or digest != expected_checksum:
            await asyncio.to_thread(temporary.unlink, missing_ok=True)
            raise MediaStorageError("r2_media_checksum_mismatch")
        try:
            await asyncio.to_thread(os.replace, temporary, target)
        except Exception as exc:
            try:
                temporary.unlink(missing_ok=True)
            except OSError:
                pass
            raise MediaStorageError("media_download_write_failed", exception_class=type(exc).__name__) from None
        return target

    async def delete_object(self, *, key: str) -> None:
        if not re.fullmatch(r"users/[0-9]+/[0-9a-fA-F-]{36}/(?:narration\.wav|final_video\.mp4)", key):
            raise MediaStorageError("refused_unrecognized_media_key")
        try:
            await asyncio.to_thread(self.client.delete_object, Bucket=self.bucket, Key=key)
        except Exception as exc:
            raise MediaStorageError("r2_media_delete_failed", exception_class=type(exc).__name__) from None


def cleanup_scene_images(
    storage_root: Path, video_job_id: UUID, *, scene_storage_root: Path | None = None
) -> int:
    """Remove only generated scene-image files for an eligible, rejected publication."""
    root = storage_root.resolve()
    job_dir = (root / "jobs" / str(video_job_id)).resolve()
    if root not in job_dir.parents:
        return 0
    if scene_storage_root is None:
        scenes_dir = job_dir / "scenes"
    else:
        scene_root = Path(scene_storage_root).resolve()
        scenes_dir = (scene_root / str(video_job_id)).resolve()
        if scene_root not in scenes_dir.parents:
            return 0
    if not scenes_dir.is_dir():
        return 0
    removed = 0
    for path in scenes_dir.iterdir():
        if not path.is_file() or not re.fullmatch(r"scene_[0-9]{2}(?:_retry_[a-fA-F0-9]+)?\.(?:jpg|png|webp)", path.name):
            continue
        path.unlink()
        removed += 1
    return removed


class MediaRetentionWorker:
    """Conservative cleanup; only acts after a persisted NO/unavailable decision."""

    def __init__(self, application, settings):
        from telegram_ai_agent.database.repository import Repository

        self.application = application
        self.settings = settings
        self.repository = Repository(application.bot_data["session_factory"])
        self._stopping = asyncio.Event()

    async def start(self):
        self._stopping.clear()
        while not self._stopping.is_set():
            try:
                if self.settings.media_retention_days > 0:
                    store = self.application.bot_data.get("media_store")
                    if store is not None:
                        for item in await self.repository.expired_story_media_objects():
                            try:
                                await store.delete_object(key=item.object_key)
                                if item.id is not None:
                                    await self.repository.delete_story_media_object(item.id)
                                logger.info("Expired R2 media object removed after consent state was terminal",
                                            extra={"media_kind": item.media_kind,
                                                   "retention_policy": "expired_and_terminal_no"})
                            except Exception as exc:
                                logger.error("Expired R2 media cleanup failed",
                                             extra={"media_kind": item.media_kind,
                                                    "exception_class": type(exc).__name__,
                                                    "error_code": getattr(exc, "code", "media_cleanup_failed")})
                if self.settings.local_scene_retention_days > 0:
                    ids = await self.repository.fully_rejected_video_ids_for_scene_cleanup(
                        retention_days=self.settings.local_scene_retention_days
                    )
                    root = Path(self.settings.story_video_storage_dir)
                    scene_root = getattr(self.settings, "story_video_scene_storage_dir", None)
                    for video_id in ids:
                        try:
                            removed = await asyncio.to_thread(
                                cleanup_scene_images, root, video_id, scene_storage_root=scene_root
                            )
                            if removed:
                                logger.info("Terminal video scene images cleaned from local storage",
                                            extra={"scene_image_count": removed,
                                                   "cleanup_policy": "delivered_and_terminal_no"})
                        except OSError as exc:
                            logger.error("Local story scene cleanup failed",
                                         extra={"exception_class": type(exc).__name__})
            except asyncio.CancelledError:
                break
            except Exception as exc:
                logger.error("Media retention scan failed", extra={"exception_class": type(exc).__name__})
            try:
                await asyncio.wait_for(self._stopping.wait(), timeout=3600)
            except asyncio.TimeoutError:
                pass

    async def stop(self):
        self._stopping.set()
