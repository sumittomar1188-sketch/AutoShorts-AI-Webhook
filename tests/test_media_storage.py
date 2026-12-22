import hashlib
import io
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

import pytest

from telegram_ai_agent.stories.media_storage import (
    MediaStorageError, R2MediaStore, cleanup_scene_images, object_key,
)


class FakeBody(io.BytesIO):
    def close(self):
        self.closed_by_test = True
        super().close()


class FakeS3:
    def __init__(self):
        self.objects = {}
        self.put_calls = []

    def put_object(self, **kwargs):
        key = kwargs["Key"]
        self.objects[key] = kwargs["Body"].read()
        self.put_calls.append((key, kwargs["ContentType"]))

    def get_object(self, **kwargs):
        return {"Body": FakeBody(self.objects[kwargs["Key"]])}

    def delete_object(self, **kwargs):
        self.objects.pop(kwargs["Key"], None)


@pytest.mark.asyncio
async def test_r2_round_trip_checks_checksum_and_writes_only_exact_media_key(tmp_path):
    story_id = uuid4()
    payload = b"synthetic verified media bytes"
    source = tmp_path / "narration.wav"
    source.write_bytes(payload)
    digest = hashlib.sha256(payload).hexdigest()
    client = FakeS3()
    settings = SimpleNamespace(r2_enabled=True, r2_bucket_name="test-bucket")
    store = R2MediaStore(settings, client=client)
    key = object_key(4242, story_id, "narration_wav")

    await store.upload_file(source, key=key, checksum_sha256=digest, content_type="audio/wav")
    destination = tmp_path / "restored" / "narration.wav"
    await store.download_file(key=key, destination=destination, expected_checksum=digest,
                              expected_size=len(payload), storage_root=tmp_path)

    assert key == f"users/4242/{story_id}/narration.wav"
    assert destination.read_bytes() == payload
    assert client.put_calls == [(key, "audio/wav")]


@pytest.mark.asyncio
async def test_r2_refuses_checksum_mismatch_and_path_escape(tmp_path):
    client = FakeS3()
    store = R2MediaStore(SimpleNamespace(r2_enabled=True, r2_bucket_name="test-bucket"), client=client)
    key = f"users/7/{uuid4()}/final_video.mp4"
    client.objects[key] = b"video"
    with pytest.raises(MediaStorageError, match="checksum"):
        await store.download_file(key=key, destination=tmp_path / "out.mp4", expected_checksum="0" * 64,
                                  expected_size=5, storage_root=tmp_path)
    with pytest.raises(MediaStorageError, match="outside_storage"):
        await store.download_file(key=key, destination=tmp_path.parent / "out.mp4",
                                  expected_checksum=hashlib.sha256(b"video").hexdigest(),
                                  expected_size=5, storage_root=tmp_path)


def test_r2_key_allowlist_never_accepts_scene_image_kind():
    with pytest.raises(ValueError):
        object_key(7, uuid4(), "scene_image")


def test_scene_cleanup_removes_only_scene_images_after_eligibility_is_established(tmp_path):
    video_id = uuid4()
    scene_dir = tmp_path / "jobs" / str(video_id) / "scenes"
    scene_dir.mkdir(parents=True)
    for name in ("scene_01.jpg", "scene_02_retry_ab12.png", "scene_plan.json", "narration.wav"):
        (scene_dir / name).write_bytes(b"synthetic")
    assert cleanup_scene_images(tmp_path, video_id) == 2
    assert {path.name for path in scene_dir.iterdir()} == {"scene_plan.json", "narration.wav"}


def test_scene_cleanup_refuses_path_escape(tmp_path):
    assert cleanup_scene_images(tmp_path, uuid4()) == 0


def test_scene_cleanup_supports_separate_configured_scene_root(tmp_path):
    video_id = uuid4()
    scene_root = tmp_path / "scenes"
    scene_dir = scene_root / str(video_id)
    scene_dir.mkdir(parents=True)
    (scene_dir / "scene_01.jpg").write_bytes(b"synthetic")
    (scene_dir / "scene_plan.json").write_text("{}", encoding="utf-8")

    assert cleanup_scene_images(tmp_path / "videos", video_id, scene_storage_root=scene_root) == 1
    assert [path.name for path in scene_dir.iterdir()] == ["scene_plan.json"]
