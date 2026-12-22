import base64
import json
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

import httpx
import pytest
from pydantic import SecretStr

from telegram_ai_agent.stories.video import (
    StoryScenePlan,
    StoryVideoError,
    StoryVideoPipeline,
    _scene_images_dir,
    VideoCharacter,
    VideoScene,
    create_scene_plan,
    _parse_scene_plan_response,
    _deterministic_scene_plan,
    _image_suffix,
    generate_image,
    genre_style,
    image_prompt,
    _music_for_genre,
    render_video,
    _run_async,
    validate_scene_plan,
)


STORY = "Asha entered the forest. She found the old bridge. A storm began. Asha helped a child. They crossed the river. The village lights appeared. They returned home safely."


def test_scene_images_use_configured_separate_storage_root(tmp_path):
    video_id = uuid4()
    root = tmp_path / "scenes"
    job_dir = tmp_path / "videos" / "jobs" / str(video_id)

    assert _scene_images_dir(
        SimpleNamespace(story_video_scene_storage_dir=root), video_id, job_dir
    ) == root / str(video_id)
    assert _scene_images_dir(SimpleNamespace(), video_id, job_dir) == job_dir / "scenes"


def plan_for_story():
    excerpts = [
        "Asha entered the forest", "She found the old bridge", "A storm began",
        "Asha helped a child", "They crossed the river", "The village lights appeared",
        "They returned home safely",
    ]
    return StoryScenePlan(
        visual_style="cinematic storybook illustration with consistent characters",
        characters=[VideoCharacter(name="Asha", profile="Young woman, dark braid, red shawl")],
        scenes=[VideoScene(
            scene_number=index, story_reference=excerpt, description=f"Chronological scene {index}",
            image_prompt=f"A cinematic detailed image prompt for story scene number {index}",
            characters_present=["Asha"] if index in {1, 3, 4, 7} else [],
            location="forest path", lighting="soft moonlight", mood="hopeful", camera_composition="medium shot",
        ) for index, excerpt in enumerate(excerpts, 1)],
    )


def test_seven_dynamic_scenes_match_story_order_and_character_profiles():
    plan = validate_scene_plan(plan_for_story(), STORY)
    assert len(plan.scenes) == 7
    assert [s.scene_number for s in plan.scenes] == list(range(1, 8))
    assert "Asha: Young woman" in image_prompt(plan, plan.scenes[0])
    assert "no text" in image_prompt(plan, plan.scenes[0]).lower()
    with pytest.raises(StoryVideoError, match="scene_reference_not_found"):
        validate_scene_plan(plan, STORY.replace("old bridge", "new tunnel"))


@pytest.mark.asyncio
async def test_scene_analysis_uses_final_story_and_returns_exactly_seven_scenes(monkeypatch):
    prompts = []

    class Model:
        async def ainvoke(self, prompt):
            prompts.append(prompt)
            return SimpleNamespace(content=plan_for_story().model_dump_json())

    async def retry(operation, **_kwargs):
        return await operation()

    monkeypatch.setattr("telegram_ai_agent.stories.video._make_model", lambda _settings: Model())
    monkeypatch.setattr("telegram_ai_agent.stories.video.call_with_groq_retries", retry)
    settings = SimpleNamespace(groq_model="test", groq_max_concurrent_requests=1,
        groq_max_retries=0, groq_retry_base_seconds=0.1, groq_retry_max_seconds=0.2,
        groq_max_inline_retry_after_seconds=1)
    plan = await create_scene_plan(settings, story_text=STORY, genre="adventure", language="en", emotion_analysis={})
    assert len(plan.scenes) == 7
    assert STORY in prompts[0]
    assert "exactly seven" in prompts[0]


@pytest.mark.asyncio
async def test_truncated_scene_plan_gets_one_bounded_repair(monkeypatch):
    prompts = []

    class Model:
        async def ainvoke(self, prompt):
            prompts.append(prompt)
            if len(prompts) == 1:
                return SimpleNamespace(content='{"scenes":', response_metadata={"finish_reason": "length"})
            return SimpleNamespace(content=plan_for_story().model_dump_json(), response_metadata={"finish_reason": "stop"})

    async def retry(operation, **_kwargs):
        return await operation()

    monkeypatch.setattr("telegram_ai_agent.stories.video._make_model", lambda _settings: Model())
    monkeypatch.setattr("telegram_ai_agent.stories.video.call_with_groq_retries", retry)
    settings = SimpleNamespace(groq_model="test", groq_max_concurrent_requests=1,
        groq_max_retries=0, groq_retry_base_seconds=0.1, groq_retry_max_seconds=0.2,
        groq_max_inline_retry_after_seconds=1)
    result = await create_scene_plan(settings, story_text=STORY, genre="adventure", language="en", emotion_analysis={})
    assert len(result.scenes) == 7
    assert len(prompts) == 2
    assert "validation problem" in prompts[1]
    assert "finish_reason=length" in prompts[1]
    assert '{"scenes":' not in prompts[1]


def test_scene_plan_parser_accepts_markdown_fence_and_surrounding_explanation():
    serialized = plan_for_story().model_dump_json()
    fenced = SimpleNamespace(content=f"```json\n{serialized}\n```", response_metadata={"finish_reason": "stop"})
    explained = SimpleNamespace(content=f"Here is the scene plan:\n{serialized}\nThat is the complete plan.")

    assert len(_parse_scene_plan_response(fenced, STORY).scenes) == 7
    assert len(_parse_scene_plan_response(explained, STORY).scenes) == 7


def test_scene_plan_parser_handles_escaped_quotes_braces_and_backslashes():
    special_story = 'Asha said "look {inside}" and carried a \\ lantern. ' + STORY
    plan = plan_for_story()
    plan.scenes[0].story_reference = 'Asha said "look {inside}" and carried a \\ lantern'
    response = SimpleNamespace(content=plan.model_dump_json())

    parsed = _parse_scene_plan_response(response, special_story)

    assert parsed.scenes[0].story_reference in special_story


@pytest.mark.parametrize("content", [
    '{"visual_style":"too short","characters":[],"scenes":[],}',
    '{"visual_style":"valid enough style","characters":[],"scenes":[]}',
])
def test_scene_plan_parser_rejects_malformed_json_and_invalid_schema(content):
    with pytest.raises(StoryVideoError, match="scene_plan_response_invalid"):
        _parse_scene_plan_response(SimpleNamespace(content=content), STORY)


@pytest.mark.asyncio
async def test_scene_plan_repair_success_uses_existing_groq_retry_controls(monkeypatch):
    prompts = []
    retry_calls = []
    semaphore = object()
    cooldown = object()

    class Model:
        async def ainvoke(self, prompt):
            prompts.append(prompt)
            return SimpleNamespace(content="not json" if len(prompts) == 1 else plan_for_story().model_dump_json())

    async def retry(operation, **kwargs):
        retry_calls.append(kwargs)
        return await operation()

    monkeypatch.setattr("telegram_ai_agent.stories.video._make_model", lambda _settings: Model())
    monkeypatch.setattr("telegram_ai_agent.stories.video.get_shared_groq_semaphore", lambda *_args: semaphore)
    monkeypatch.setattr("telegram_ai_agent.stories.video.get_shared_groq_cooldown", lambda *_args: cooldown)
    monkeypatch.setattr("telegram_ai_agent.stories.video.call_with_groq_retries", retry)
    config = SimpleNamespace(groq_model="test", groq_max_concurrent_requests=1,
        groq_max_retries=0, groq_retry_base_seconds=0.1, groq_retry_max_seconds=0.2,
        groq_max_inline_retry_after_seconds=1)

    plan = await create_scene_plan(config, story_text=STORY, genre="adventure", language="en", emotion_analysis={})

    assert len(plan.scenes) == 7
    assert len(prompts) == len(retry_calls) == 2
    assert [call["operation_name"] for call in retry_calls] == [
        "story_video_scene_analysis", "story_video_scene_analysis_repair",
    ]
    assert all(call["semaphore"] is semaphore and call["cooldown"] is cooldown for call in retry_calls)
    assert "scene_plan_json_object_not_found" in prompts[1]


@pytest.mark.asyncio
async def test_repair_failure_returns_deterministic_seven_scene_fallback(monkeypatch):
    calls = []

    class Model:
        async def ainvoke(self, _prompt):
            calls.append(1)
            return SimpleNamespace(content="{ malformed", response_metadata={"finish_reason": "stop"})

    async def retry(operation, **_kwargs):
        return await operation()

    monkeypatch.setattr("telegram_ai_agent.stories.video._make_model", lambda _settings: Model())
    monkeypatch.setattr("telegram_ai_agent.stories.video.call_with_groq_retries", retry)
    config = SimpleNamespace(groq_model="test", groq_max_concurrent_requests=1,
        groq_max_retries=0, groq_retry_base_seconds=0.1, groq_retry_max_seconds=0.2,
        groq_max_inline_retry_after_seconds=1)

    plan = await create_scene_plan(config, story_text=STORY, genre="horror", language="en", emotion_analysis={})

    assert len(calls) == 2  # one generation plus one repair, never an unbounded loop
    assert len(plan.scenes) == 7
    assert [scene.scene_number for scene in plan.scenes] == list(range(1, 8))
    assert all(scene.story_reference in STORY for scene in plan.scenes)
    assert all("horror" in scene.image_prompt.lower() for scene in plan.scenes)


def test_deterministic_scene_fallback_is_bound_to_the_supplied_story():
    other_story = "Mira found a hidden garden. " + STORY
    plan = _deterministic_scene_plan(other_story, "adventure")

    assert len(plan.scenes) == 7
    assert all(scene.story_reference in other_story for scene in plan.scenes)
    assert not any(scene.story_reference in STORY and scene.story_reference not in other_story for scene in plan.scenes)


@pytest.mark.parametrize(("genre", "expected"), [
    ("horror", "horror"), ("comedy", "comedy"), ("emotional", "emotional"),
    ("thriller", "thriller"), ("adventure", "adventure"),
])
def test_genre_aware_style(genre, expected):
    assert expected in genre_style(genre)


def test_optional_music_uses_only_matching_local_legal_asset_names():
    root = Path.cwd() / f"video-music-test-{uuid4().hex}"
    root.mkdir()
    (root / "horror.wav").write_bytes(b"local audio")
    try:
        assert _music_for_genre(root, "psychological horror") == root / "horror.wav"
        assert _music_for_genre(root, "comedy") is None
        assert _music_for_genre(None, "adventure") is None
    finally:
        (root / "horror.wav").unlink()
        root.rmdir()


def test_cloudflare_image_base64_response_is_validated_and_signature_detected():
    image_bytes = b"\xff\xd8\xff" + b"x" * 100

    async def handler(request):
        assert request.url.path.endswith("@cf/black-forest-labs/flux-1-schnell")
        assert request.headers["Authorization"] == "Bearer test-token"
        assert json.loads(request.content)["steps"] == 4
        return httpx.Response(200, json={"success": True, "result": {"image": base64.b64encode(image_bytes).decode()}})

    target = Path.cwd() / f"video-test-image-{uuid4().hex}"

    async def run():
        client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        try:
            saved = await generate_image(client, account_id="account", api_token="test-token",
                                         prompt="scene", save_path=target)
        finally:
            await client.aclose()
        return saved

    import asyncio
    saved = asyncio.run(run())
    assert saved.suffix == ".jpg"
    assert saved.read_bytes() == image_bytes
    saved.unlink()
    assert _image_suffix(b"\x89PNG\r\n\x1a\n" + b"x") == ".png"
    assert _image_suffix(b"RIFF0000WEBP" + b"x") == ".webp"


def test_cloudflare_429_is_not_retried():
    calls = 0

    async def handler(_request):
        nonlocal calls
        calls += 1
        return httpx.Response(429, headers={"Retry-After": "12"})

    async def run():
        client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        try:
            with pytest.raises(StoryVideoError) as exc:
                await generate_image(client, account_id="account", api_token="not-logged",
                                     prompt="scene", save_path=Path("unused"))
            assert exc.value.code == "cloudflare_rate_limited"
            assert exc.value.retry_after_seconds == 12
        finally:
            await client.aclose()

    import asyncio
    asyncio.run(run())
    assert calls == 1


@pytest.mark.asyncio
async def test_cloudflare_400_preserves_sanitized_structured_error_and_scene_context():
    prompt = "private image prompt that must never appear in diagnostics"
    story = "private story passage that must not be logged"
    token = "sensitive-cloudflare-token"
    account = "sensitive-account-id"
    captured = {}

    async def handler(request):
        captured["content_type"] = request.headers.get("content-type")
        captured["auth"] = request.headers.get("authorization")
        captured["payload"] = json.loads(request.content)
        return httpx.Response(400, headers={
            "content-type": "application/json", "cf-ray": "ray-safe-123",
        }, json={"success": False, "errors": [{
            "code": 10042,
            "message": f"Invalid prompt input: {prompt}; source={story}; token={token}; account={account}",
        }]})

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    try:
        with pytest.raises(StoryVideoError) as raised:
            await generate_image(
                client, account_id=account, api_token=token, prompt=prompt,
                save_path=Path("unused"), scene_number=5, video_job_id="video-id",
                sensitive_texts=(story,),
            )
    finally:
        await client.aclose()

    error = raised.value
    assert error.code == "cloudflare_request_rejected"
    assert error.status_code == 400
    assert error.provider_error_code == 10042
    assert prompt not in error.provider_error_message
    assert story not in error.provider_error_message
    assert token not in error.provider_error_message
    assert account not in error.provider_error_message
    assert "Invalid prompt input" in error.provider_error_message
    assert error.response_content_type == "application/json"
    assert error.provider_response_state == "structured_error"
    assert error.cf_ray_id == "ray-safe-123"
    assert (error.model_id, error.scene_number, error.processing_stage, error.video_job_id) == (
        "@cf/black-forest-labs/flux-1-schnell", 5, "scene_image_generation", "video-id",
    )
    assert captured["content_type"].startswith("application/json")
    assert captured["auth"] == f"Bearer {token}"
    assert captured["payload"] == {"prompt": prompt, "steps": 4}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("status", "headers", "body", "expected_code", "response_state"),
    [
        (400, {"content-type": "application/json"}, b"{broken", "cloudflare_request_rejected", "malformed_json"),
        (400, {"content-type": "text/plain"}, b"invalid payload", "cloudflare_request_rejected", "non_json"),
        (400, {"content-type": "application/json"}, b"", "cloudflare_request_rejected", "empty"),
        (400, {"content-type": "application/json"}, b"x" * 20_000, "cloudflare_request_rejected", "oversized"),
        (401, {"content-type": "application/json"}, b'{"errors":[{"code":10001,"message":"bad token"}]}', "cloudflare_authentication_failed", "structured_error"),
        (403, {"content-type": "application/json"}, b'{"errors":[{"code":10002,"message":"permission denied"}]}', "cloudflare_authentication_failed", "structured_error"),
        (429, {"content-type": "application/json", "Retry-After": "9"}, b'{"errors":[{"code":10003,"message":"rate limited"}]}', "cloudflare_rate_limited", "structured_error"),
        (503, {"content-type": "application/json"}, b'{"errors":[{"code":10004,"message":"capacity unavailable"}]}', "cloudflare_server_error", "structured_error"),
    ],
)
async def test_cloudflare_error_response_classes_are_distinguished(
    status, headers, body, expected_code, response_state,
):
    calls = 0
    async def handler(_request):
        nonlocal calls
        calls += 1
        return httpx.Response(status, headers=headers, content=body)

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    try:
        with pytest.raises(StoryVideoError) as raised:
            await generate_image(client, account_id="account", api_token="token",
                                 prompt="private prompt", save_path=Path("unused"), scene_number=3)
    finally:
        await client.aclose()
    error = raised.value
    assert error.code == expected_code
    assert error.status_code == status
    assert error.provider_response_state == response_state
    assert calls == 1
    if status == 429:
        assert error.retry_after_seconds == 9
    if status in {401, 403, 429, 503}:
        assert error.provider_error_code is not None


@pytest.mark.asyncio
@pytest.mark.parametrize("failure,expected_code", [
    (httpx.ReadTimeout("sensitive timeout detail"), "cloudflare_timeout"),
    (httpx.ConnectError("sensitive connection detail"), "cloudflare_connection_error"),
])
async def test_cloudflare_timeout_and_connection_errors_preserve_safe_cause(failure, expected_code):
    async def handler(_request):
        raise failure
    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    try:
        with pytest.raises(StoryVideoError) as raised:
            await generate_image(client, account_id="account", api_token="token",
                                 prompt="private prompt", save_path=Path("unused"), scene_number=2,
                                 video_job_id="video-id")
    finally:
        await client.aclose()
    assert raised.value.code == expected_code
    assert isinstance(raised.value.__cause__, type(failure))


@pytest.mark.asyncio
async def test_render_video_uses_required_dimensions_fps_codecs_and_duration(monkeypatch):
    tmp_path = Path.cwd() / f"video-test-render-{uuid4().hex}"
    tmp_path.mkdir()
    plan = plan_for_story()
    images = []
    for index in range(7):
        path = tmp_path / f"{index}.jpg"
        path.write_bytes(b"image")
        images.append(path)
    audio = tmp_path / "narration.wav"
    audio.write_bytes(b"wav")
    seen = []

    async def fake_run(command, *, cwd, timeout):
        seen.append(command)
        output = Path(command[-1])
        if output.name == "final_video.mp4":
            output.write_bytes(b"mp4")
        return SimpleNamespace(stdout="", stderr="")

    probe_calls = 0

    async def fake_probe(_ffprobe, path, *, timeout=30):
        nonlocal probe_calls
        probe_calls += 1
        if Path(path).name == "narration.wav":
            return {"duration": 60.0, "streams": []}
        return {"duration": 60.0, "streams": [
                {"codec_type": "video", "codec_name": "h264", "width": 1280, "height": 1280, "r_frame_rate": "25/1", "pix_fmt": "yuv420p"},
            {"codec_type": "audio", "codec_name": "aac"},
        ], "format": {"format_name": "mov,mp4,m4a,3gp,3g2,mj2"}}

    monkeypatch.setattr("telegram_ai_agent.stories.video._run_async", fake_run)
    monkeypatch.setattr("telegram_ai_agent.stories.video.probe_media_async", fake_probe)
    settings = SimpleNamespace(story_video_ffprobe="ffprobe", story_video_ffmpeg="ffmpeg",
        story_video_http_timeout_seconds=30,
        story_video_music_dir=None)
    final, subtitle_mode = await render_video(settings, job_dir=tmp_path, images=images, plan=plan,
        audio_path=audio, story=STORY, genre="adventure", language="en")
    assert final.is_file() and subtitle_mode == "disabled"
    assert not list(tmp_path.glob("*.srt"))
    final_command = next(command for command in seen if command[-1].endswith("final_video.mp4"))
    decode_command = seen[-1]
    assert decode_command[-6:] == ["-xerror", "-i", str(final), "-f", "null", "-"]
    assert decode_command[0] == settings.story_video_ffmpeg
    assert "1280x1280" in " ".join(seen[0])
    assert "-r" in final_command and final_command[final_command.index("-r") + 1] == "25"
    assert "libx264" in final_command and "aac" in final_command and "yuv420p" in final_command
    assert "-t" not in final_command  # Narration is not truncated during final muxing.
    assert "-vf" in final_command and "out_range=tv" in " ".join(final_command)
    assert "-color_range" in final_command and "-filter_complex" not in final_command
    assert not list(tmp_path.glob("*.srt"))
    assert probe_calls == 2
    for path in tmp_path.iterdir():
        path.unlink()
    tmp_path.rmdir()


@pytest.mark.asyncio
@pytest.mark.parametrize(("width", "height"), [(1080, 1920), (1920, 1080)])
async def test_format_renders_preserve_full_narration_and_requested_aspect(monkeypatch, tmp_path, width, height):
    plan = plan_for_story()
    images = []
    for index in range(7):
        image = tmp_path / f"scene-{index}.jpg"
        image.write_bytes(b"synthetic image")
        images.append(image)
    audio = tmp_path / "narration.wav"
    audio.write_bytes(b"complete source narration")
    commands = []

    async def fake_run(command, *, cwd, timeout):
        commands.append(command)
        if command[-1].endswith("format.mp4"):
            Path(command[-1]).write_bytes(b"synthetic mp4")
        return SimpleNamespace(stdout="", stderr="")

    async def fake_probe(_ffprobe, path, *, timeout=30):
        if Path(path) == audio:
            return {"duration": 60.0, "streams": []}
        return {"duration": 60.0, "streams": [
            {"codec_type": "video", "codec_name": "h264", "width": width, "height": height, "r_frame_rate": "25/1", "pix_fmt": "yuv420p"},
            {"codec_type": "audio", "codec_name": "aac"},
        ], "format": {"format_name": "mp4"}}

    monkeypatch.setattr("telegram_ai_agent.stories.video._run_async", fake_run)
    monkeypatch.setattr("telegram_ai_agent.stories.video.probe_media_async", fake_probe)
    config = SimpleNamespace(story_video_ffprobe="ffprobe", story_video_ffmpeg="ffmpeg",
                             story_video_http_timeout_seconds=20, story_video_music_dir=None)
    final, _ = await render_video(config, job_dir=tmp_path, images=images, plan=plan,
        audio_path=audio, story=STORY, genre="drama", language="English",
        width=width, height=height, output_name="format.mp4", include_music=False)
    final_command = next(command for command in commands if command[-1].endswith("format.mp4"))
    assert f"{width}x{height}" in " ".join(commands[0])
    assert final.is_file() and final_command[-1].endswith("format.mp4")
    assert final_command[final_command.index("-r") + 1] == "25"
    assert "libx264" in final_command and "yuv420p" in final_command and "aac" in final_command
    assert str(audio) in final_command


@pytest.mark.asyncio
async def test_publication_reuses_existing_shorts_and_normalizes_without_touching_original_assets(monkeypatch, tmp_path):
    video_id = uuid4()
    root = tmp_path / "video"
    audio_root = tmp_path / "audio"
    job = root / "jobs" / str(video_id)
    images = job / "scenes"
    images.mkdir(parents=True)
    for index in range(1, 8):
        (images / f"scene_{index:02d}.jpg").write_bytes(b"\xff\xd8\xff" + b"synthetic-image")
    audio_root.mkdir()
    wav = audio_root / "narration.wav"
    wav.write_bytes(b"original-narration-wav")
    variant = job / "youtube_shorts"
    variant.mkdir()
    old = variant / f"{video_id}_youtube_shorts.mp4"
    old.write_bytes(b"existing-yuvj-short")
    old_bytes, wav_bytes = old.read_bytes(), wav.read_bytes()
    seen = []

    async def probe(_ffprobe, path, *, timeout=30):
        path = Path(path)
        pixel = "yuvj420p" if path == old else "yuv420p"
        return {"duration": 37.44, "format": {"format_name": "mov,mp4"}, "streams": [
            {"codec_type": "video", "codec_name": "h264", "width": 1080, "height": 1920,
             "r_frame_rate": "25/1", "pix_fmt": pixel},
            {"codec_type": "audio", "codec_name": "aac"},
        ]}

    async def run(command, *, cwd, timeout):
        seen.append(command)
        if command[-1].endswith(".tmp.mp4"):
            Path(command[-1]).write_bytes(b"normalized-derived-copy")
        return SimpleNamespace(stdout="", stderr="")

    monkeypatch.setattr("telegram_ai_agent.stories.video.probe_media_async", probe)
    monkeypatch.setattr("telegram_ai_agent.stories.video._run_async", run)
    pipeline = StoryVideoPipeline.__new__(StoryVideoPipeline)
    pipeline.settings = SimpleNamespace(
        story_video_storage_dir=root, story_audio_storage_dir=audio_root,
        story_video_ffmpeg="ffmpeg", story_video_ffprobe="ffprobe",
        story_video_http_timeout_seconds=30,
    )
    plan = plan_for_story()
    work = SimpleNamespace(
        video_job_id=video_id, audio_path=str(wav), audio_duration_seconds=37.42,
        scene_plan=plan.model_dump(mode="json"), story_text=STORY, genre="drama",
        language="English", publishing_format="shorts", output_path=None,
    )
    result = await pipeline.render_publication(work)
    assert result.name == f"{video_id}_youtube_shorts_yuv420p.mp4"
    assert result.read_bytes() == b"normalized-derived-copy"
    assert old.read_bytes() == old_bytes
    assert wav.read_bytes() == wav_bytes
    normalization = next(command for command in seen if "-c:a" in command and "copy" in command)
    assert "out_range=tv" in " ".join(normalization) and "-color_range" in normalization


@pytest.mark.asyncio
async def test_publication_regenerates_only_missing_temporary_scene(monkeypatch, tmp_path):
    video_id = uuid4()
    root, audio_root = tmp_path / "video", tmp_path / "audio"
    job, scenes = root / "jobs" / str(video_id), root / "jobs" / str(video_id) / "scenes"
    scenes.mkdir(parents=True)
    for index in range(1, 8):
        if index != 4:
            (scenes / f"scene_{index:02d}.jpg").write_bytes(b"\xff\xd8\xffsynthetic-image")
    audio_root.mkdir()
    wav = audio_root / "narration.wav"
    wav.write_bytes(b"original-wav")
    generated = []

    async def fake_generate(_client, *, prompt, save_path, **_kwargs):
        generated.append(prompt)
        path = Path(str(save_path) + ".jpg")
        path.write_bytes(b"\xff\xd8\xffreplacement")
        return path

    async def fake_render(_settings, *, job_dir, images, output_name, **_kwargs):
        assert len(images) == 7
        output = Path(job_dir) / output_name
        output.write_bytes(b"synthetic-short")
        return output, "disabled"

    async def no_ffmpeg(*_args, **_kwargs):
        return SimpleNamespace(stdout="", stderr="")

    monkeypatch.setattr("telegram_ai_agent.stories.video.generate_image", fake_generate)
    monkeypatch.setattr("telegram_ai_agent.stories.video.render_video", fake_render)
    monkeypatch.setattr("telegram_ai_agent.stories.video._run_async", no_ffmpeg)
    pipeline = StoryVideoPipeline.__new__(StoryVideoPipeline)
    pipeline.client = object()
    pipeline.settings = SimpleNamespace(
        story_video_storage_dir=root, story_audio_storage_dir=audio_root,
        story_video_ffmpeg="ffmpeg", story_video_ffprobe="ffprobe",
        story_video_http_timeout_seconds=30,
        cloudflare_api_token=SecretStr("synthetic-token"), cloudflare_account_id="synthetic-account",
    )
    plan = plan_for_story()
    work = SimpleNamespace(
        video_job_id=video_id, audio_path=str(wav), audio_duration_seconds=37.42,
        scene_plan=plan.model_dump(mode="json"), story_text=STORY, genre="drama",
        language="English", publishing_format="shorts", output_path=None,
    )

    output = await pipeline.render_publication(work)
    assert output.is_file()
    assert len(generated) == 1
    assert "scene number 4" in generated[0].lower()
    assert (scenes / "scene_01.jpg").is_file()


def test_video_migration_is_additive_and_preserves_story_history():
    from importlib.util import spec_from_file_location, module_from_spec
    migration = Path(__file__).parents[1] / "alembic" / "versions" / "0006_story_video_jobs.py"
    spec = spec_from_file_location("story_video_migration", migration)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    assert module.down_revision == "0005_story_audio_assets"
    source = migration.read_text(encoding="utf-8")
    assert 'op.add_column("story_jobs"' in source
    assert "op.drop_table(\"story_jobs\")" not in source
    assert "op.drop_table(\"messages\")" not in source


@pytest.mark.asyncio
async def test_cancelled_ffmpeg_subprocess_is_killed_and_awaited(monkeypatch):
    import asyncio
    import threading
    state = {"killed": False, "finished": False}
    finished = threading.Event()

    class Process:
        returncode = 0

        def communicate(self):
            finished.wait(timeout=2)
            state["finished"] = True
            return b"", b""

        def kill(self):
            state["killed"] = True
            finished.set()

    def spawn(*_args, **_kwargs):
        return Process()

    monkeypatch.setattr("telegram_ai_agent.stories.video.subprocess.Popen", spawn)
    task = asyncio.create_task(_run_async(["ffmpeg", "-version"], cwd=Path.cwd(), timeout=100))
    await asyncio.sleep(.05)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert state == {"killed": True, "finished": True}


@pytest.mark.asyncio
async def test_media_subprocess_runs_under_selector_event_loop():
    import sys
    import asyncio
    from telegram_ai_agent.stories.video import _run_async
    result = await _run_async([sys.executable, "-c", "print('media-probe-ok')"],
                              cwd=Path.cwd(), timeout=5)
    assert result.stdout.strip() == "media-probe-ok"


@pytest.mark.asyncio
async def test_saved_visuals_recovery_reuses_original_wav_and_writes_distinct_normalized_output(
    monkeypatch, tmp_path,
):
    from telegram_ai_agent.stories.video import _reuse_visuals_with_original_audio

    visuals = tmp_path / "visuals.mp4"
    visuals.write_bytes(b"saved silent visuals")
    for index in range(1, 8):
        (tmp_path / f"clip_{index:02d}.mp4").write_bytes(b"validated scene clip")
    wav = tmp_path / "narration.wav"
    wav.write_bytes(b"original Kore narration")
    original_final = tmp_path / "final_video.mp4"
    original_final.write_bytes(b"preserved failed attempt")
    commands = []

    async def probe(_ffprobe, path, *, timeout=30):
        path = Path(path)
        pixel_format = "yuv420p" if path.name == "final_video_recovered.mp4" else "yuvj420p"
        streams = [{"codec_type": "video", "codec_name": "h264", "width": 1280,
                    "height": 1280, "r_frame_rate": "25/1", "pix_fmt": pixel_format}]
        if path == tmp_path / "final_video_recovered.mp4":
            streams.append({"codec_type": "audio", "codec_name": "aac"})
        return {"duration": 12.0, "format": {"format_name": "mov,mp4"}, "streams": streams}

    async def run(command, *, cwd, timeout):
        commands.append(command)
        if command[-1].endswith("final_video_recovered.mp4"):
            Path(command[-1]).write_bytes(b"normalized and complete")
        return SimpleNamespace(stdout="", stderr="")

    monkeypatch.setattr("telegram_ai_agent.stories.video.probe_media_async", probe)
    monkeypatch.setattr("telegram_ai_agent.stories.video._run_async", run)
    settings = SimpleNamespace(
        story_video_ffmpeg="ffmpeg", story_video_ffprobe="ffprobe",
        story_video_http_timeout_seconds=30, story_video_music_dir=None,
    )

    result = await _reuse_visuals_with_original_audio(
        settings, job_dir=tmp_path, audio_path=wav, genre="comedy", duration=12.0,
        width=1280, height=1280,
    )

    assert result == tmp_path / "final_video_recovered.mp4"
    assert result.read_bytes() == b"normalized and complete"
    assert original_final.read_bytes() == b"preserved failed attempt"
    command = next(command for command in commands if command[-1].endswith("final_video_recovered.mp4"))
    assert str(wav) in command
    assert "-vf" in command and "out_range=tv" in " ".join(command)
    assert "-color_range" in command and "copy" not in command


@pytest.mark.asyncio
async def test_pipeline_regenerates_only_corrupt_scene_and_preserves_prior_file(monkeypatch, tmp_path):
    from pydantic import SecretStr

    video_root = tmp_path / "video"
    audio_root = tmp_path / "audio"
    video_id = uuid4()
    story_id = uuid4()
    job_dir = video_root / "jobs" / str(video_id)
    scenes_dir = job_dir / "scenes"
    scenes_dir.mkdir(parents=True)
    wav = audio_root / "narration.wav"
    audio_root.mkdir()
    wav.write_bytes(b"original narration")
    plan = plan_for_story()
    (job_dir / "scene_plan.json").write_text(plan.model_dump_json(), encoding="utf-8")
    bad_image = scenes_dir / "scene_01.jpg"
    bad_image.write_bytes(b"\xff\xd8\xff" + b"invalid but preserved")
    for index in range(2, 8):
        (scenes_dir / f"scene_{index:02d}.jpg").write_bytes(b"\xff\xd8\xff" + b"valid synthetic image")
    calls = []

    async def run(command, *, cwd, timeout):
        if str(bad_image) in command:
            raise StoryVideoError("media_command_failed", detail="synthetic corrupt image")
        return SimpleNamespace(stdout="", stderr="")

    async def generate(_client, *, save_path, **_kwargs):
        calls.append(save_path)
        output = save_path.with_suffix(".jpg")
        output.write_bytes(b"\xff\xd8\xff" + b"replacement image")
        return output

    async def probe(_ffprobe, path, *, timeout=30):
        return {"duration": 12.0, "streams": [], "format": {"format_name": "wav"}}

    output = job_dir / "rendered.mp4"

    async def render(_settings, **_kwargs):
        output.write_bytes(b"rendered output")
        return output, "disabled"

    monkeypatch.setattr("telegram_ai_agent.stories.video._run_async", run)
    monkeypatch.setattr("telegram_ai_agent.stories.video.generate_image", generate)
    monkeypatch.setattr("telegram_ai_agent.stories.video.probe_media_async", probe)
    monkeypatch.setattr("telegram_ai_agent.stories.video.render_video", render)
    pipeline = StoryVideoPipeline.__new__(StoryVideoPipeline)
    pipeline.client = object()
    pipeline.settings = SimpleNamespace(
        story_video_storage_dir=video_root, story_audio_storage_dir=audio_root,
        cloudflare_api_token=SecretStr("test-only"), cloudflare_account_id="account-test",
        story_video_ffmpeg="ffmpeg", story_video_ffprobe="ffprobe",
        story_video_http_timeout_seconds=30, story_video_music_dir=None,
    )
    work = SimpleNamespace(
        video_id=video_id, story_job_id=story_id, audio_path=str(wav), story_text=STORY,
        genre="adventure", language="en", emotion_analysis={},
    )

    result, _, _ = await pipeline.render(work)

    assert result == output
    assert len(calls) == 1
    assert calls[0].name.startswith("scene_01_retry_")
    assert bad_image.read_bytes().endswith(b"invalid but preserved")


@pytest.mark.asyncio
async def test_real_ffmpeg_square_render_produces_yuv420p_and_complete_audio(tmp_path):
    import wave
    from telegram_ai_agent.config import get_settings
    from telegram_ai_agent.stories.video import probe_media_async

    settings = get_settings()
    ffmpeg = Path(settings.story_video_ffmpeg)
    ffprobe = Path(settings.story_video_ffprobe)
    if not ffmpeg.is_file() or not ffprobe.is_file():
        pytest.skip("Configured FFmpeg and FFprobe executables are unavailable")

    images = []
    pixel = bytes((30, 110, 180)) * (16 * 16)
    ppm = b"P6\n16 16\n255\n" + pixel
    for index in range(7):
        image = tmp_path / f"scene_{index + 1}.ppm"
        image.write_bytes(ppm)
        images.append(image)
    audio = tmp_path / "synthetic_narration.wav"
    with wave.open(str(audio), "wb") as narration:
        narration.setnchannels(1)
        narration.setsampwidth(2)
        narration.setframerate(8000)
        narration.writeframes(b"\x00\x00" * 8000)

    config = SimpleNamespace(
        story_video_ffmpeg=str(ffmpeg), story_video_ffprobe=str(ffprobe),
        story_video_http_timeout_seconds=120, story_video_music_dir=None,
    )
    result, _ = await render_video(
        config, job_dir=tmp_path, images=images, plan=plan_for_story(), audio_path=audio,
        story=STORY, genre="adventure", language="en", include_music=False,
    )
    info = await probe_media_async(str(ffprobe), result)
    streams = {stream.get("codec_type"): stream for stream in info["streams"]}
    assert result.is_file() and result.stat().st_size > 0
    assert streams["video"]["codec_name"] == "h264"
    assert streams["video"]["width"] == streams["video"]["height"] == 1280
    assert streams["video"]["r_frame_rate"] == "25/1"
    assert streams["video"]["pix_fmt"] == "yuv420p"
    assert streams["audio"]["codec_name"] == "aac"
    assert info["duration"] == pytest.approx(1.0, abs=0.3)


def test_missing_video_schema_diagnostic_names_additive_revision_without_raw_error():
    from types import SimpleNamespace
    from telegram_ai_agent.database.schema_diagnostics import safe_story_schema_diagnostic
    original = SimpleNamespace(sqlstate="42P01", diag=SimpleNamespace(
        message_primary='relation "story_video_jobs" does not exist'))
    diagnostic = safe_story_schema_diagnostic(SimpleNamespace(orig=original))
    assert diagnostic == {
        "database_sqlstate": "42P01", "schema_object": "story_video_jobs",
        "required_migration": "0006_story_video_jobs", "schema_error": "required_story_table_missing",
    }


def test_video_job_model_has_story_and_audio_uniqueness_constraints():
    from telegram_ai_agent.database.models import StoryVideoJob
    unique_columns = {
        tuple(column.name for column in constraint.columns)
        for constraint in StoryVideoJob.__table__.constraints
        if constraint.__class__.__name__ == "UniqueConstraint"
    }
    assert ("story_job_id",) in unique_columns
    assert ("audio_asset_id",) in unique_columns


def test_youtube_format_dimensions_and_duration_policy():
    from telegram_ai_agent.stories.video import youtube_video_dimensions, StoryVideoError
    assert youtube_video_dimensions("shorts") == (1080, 1920)
    assert youtube_video_dimensions("long") == (1920, 1080)
    with pytest.raises(StoryVideoError, match="youtube_publication_format_invalid"):
        youtube_video_dimensions("square")


def test_video_association_validation_blocks_story_wav_chat_and_metadata_mismatches():
    from types import SimpleNamespace
    from telegram_ai_agent.database.repository import story_video_association_error

    story_id, audio_id, conversation_id = uuid4(), uuid4(), uuid4()
    story = SimpleNamespace(id=story_id, generated_story="Validated Vivek story.",
        telegram_user_id=17, chat_id=27, conversation_id=conversation_id,
        genre="comedy", language="en")
    audio = SimpleNamespace(id=audio_id, story_job_id=story_id, generation_status="completed",
        audio_path="/audio/vivek.wav", delivery_status="sent", status_message_id=123)
    video = SimpleNamespace(story_job_id=story_id, audio_asset_id=audio_id,
        audio_path="/audio/vivek.wav", telegram_user_id=17, chat_id=27,
        conversation_id=conversation_id, genre="comedy", language="en")
    assert story_video_association_error(video, story, audio) is None

    for mismatched_audio, mismatched_video, reason in (
        (None, video, "associated_audio_asset_missing"),
        (SimpleNamespace(**{**audio.__dict__, "story_job_id": uuid4()}), video, "story_audio_association_mismatch"),
        (audio, SimpleNamespace(**{**video.__dict__, "audio_path": "/audio/other.wav"}), "video_wav_association_mismatch"),
        (audio, SimpleNamespace(**{**video.__dict__, "chat_id": 999}), "video_chat_association_mismatch"),
        (audio, SimpleNamespace(**{**video.__dict__, "language": "hi"}), "video_story_metadata_mismatch"),
    ):
        assert story_video_association_error(mismatched_video, story, mismatched_audio) == reason


@pytest.mark.asyncio
async def test_video_queue_reconciliation_query_is_idempotent_and_durable():
    from sqlalchemy.dialects import postgresql
    from telegram_ai_agent.database.repository import Repository

    class Result:
        def all(self):
            return []

    class Session:
        statement = None

        async def __aenter__(self):
            return self

        async def __aexit__(self, *_args):
            return None

        def begin(self):
            return self

        async def execute(self, statement):
            self.statement = statement
            return Result()

    session = Session()
    repository = Repository(lambda: session)
    cutoff = datetime(2000, 1, 1, tzinfo=timezone.utc)
    assert await repository.reconcile_missing_story_video_jobs(created_after=cutoff) == 0
    sql = str(session.statement.compile(dialect=postgresql.dialect()))
    assert "story_audio_assets" in sql and "story_video_jobs" in sql
    assert "EXISTS" in sql.upper()
    assert "created_at" in sql
