import importlib.util
from pathlib import Path
from types import SimpleNamespace


ROOT = Path(__file__).resolve().parents[1]


def _run_migration(monkeypatch, filename: str, function: str):
    path = ROOT / "alembic" / "versions" / filename
    spec = importlib.util.spec_from_file_location(filename.replace(".py", ""), path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    actions = []

    def record(name):
        return lambda *args, **kwargs: actions.append((name, args, kwargs))

    fake_op = SimpleNamespace(**{
        name: record(name)
        for name in (
            "create_table", "create_index", "drop_table", "drop_index",
            "add_column", "drop_column", "create_unique_constraint", "drop_constraint",
            "create_check_constraint", "execute",
        )
    })
    monkeypatch.setattr(module, "op", fake_op)
    getattr(module, function)()
    return actions


def test_story_migration_0003_only_creates_and_drops_story_tables(monkeypatch):
    upgrade = _run_migration(monkeypatch, "0003_story_jobs.py", "upgrade")
    created_tables = [args[0] for name, args, _ in upgrade if name == "create_table"]
    assert created_tables == ["story_studio_sessions", "story_jobs"]
    assert all(name not in {"drop_table", "drop_column", "drop_index"} for name, _, _ in upgrade)

    downgrade = _run_migration(monkeypatch, "0003_story_jobs.py", "downgrade")
    dropped_tables = [args[0] for name, args, _ in downgrade if name == "drop_table"]
    assert set(dropped_tables) == {"story_jobs", "story_studio_sessions"}


def test_story_migration_0004_is_additive_and_downgrade_only_removes_story_metadata(monkeypatch):
    upgrade = _run_migration(monkeypatch, "0004_story_delivery_leases.py", "upgrade")
    assert not any(name in {"create_table", "drop_table", "drop_column", "drop_index"} for name, _, _ in upgrade)
    added = [args[1].name for name, args, _ in upgrade if name == "add_column"]
    assert "claim_token" in added
    assert "delivery_token" in added
    assert "last_update_id" in added

    downgrade = _run_migration(monkeypatch, "0004_story_delivery_leases.py", "downgrade")
    assert not any(name in {"drop_table", "create_table"} for name, _, _ in downgrade)
    assert sum(name == "drop_column" and args[0] == "story_jobs" for name, args, _ in downgrade) == 8
    assert any(name == "drop_column" and args[0] == "story_studio_sessions" for name, args, _ in downgrade)


def test_story_audio_migration_is_additive_and_links_one_asset_to_a_story(monkeypatch):
    upgrade = _run_migration(monkeypatch, "0005_story_audio_assets.py", "upgrade")
    created = [args[0] for name, args, _ in upgrade if name == "create_table"]
    assert created == ["story_audio_assets"]
    assert not any(name in {"drop_table", "drop_column", "drop_index"} for name, _, _ in upgrade)
    table_args = next(args for name, args, _ in upgrade if name == "create_table")
    table_columns = {arg.name for arg in table_args[1:] if hasattr(arg, "name")}
    assert {"story_job_id", "generation_status", "delivery_status", "audio_path", "telegram_file_id"} <= table_columns
    assert "generated_story" not in table_columns

    downgrade = _run_migration(monkeypatch, "0005_story_audio_assets.py", "downgrade")
    assert [args[0] for name, args, _ in downgrade if name == "drop_table"] == ["story_audio_assets"]


def test_youtube_migration_is_additive_and_touches_only_new_youtube_tables(monkeypatch):
    upgrade = _run_migration(monkeypatch, "0007_youtube_video_approval.py", "upgrade")
    created = [args[0] for name, args, _ in upgrade if name == "create_table"]
    assert created == ["youtube_accounts", "story_video_youtube_approvals"]
    assert not any(name in {"drop_table", "drop_column", "drop_index", "add_column"}
                   for name, _, _ in upgrade)
    approval_args = next(args for name, args, _ in upgrade
                         if name == "create_table" and args[0] == "story_video_youtube_approvals")
    columns = {arg.name for arg in approval_args[1:] if hasattr(arg, "name")}
    assert {"video_job_id", "telegram_user_id", "mp4_path", "status", "oauth_state_hash",
            "resumable_session_encrypted", "youtube_video_id"} <= columns

    downgrade = _run_migration(monkeypatch, "0007_youtube_video_approval.py", "downgrade")
    assert {args[0] for name, args, _ in downgrade if name == "drop_table"} == {
        "youtube_accounts", "story_video_youtube_approvals"
    }


def test_youtube_publication_migration_is_additive_and_preserves_existing_assets(monkeypatch):
    upgrade = _run_migration(monkeypatch, "0008_youtube_publication_formats.py", "upgrade")
    assert [args[0] for name, args, _ in upgrade if name == "create_table"] == [
        "story_video_youtube_publications"
    ]
    assert not any(name in {"drop_table", "drop_column", "add_column"} for name, _, _ in upgrade)
    table_args = next(args for name, args, _ in upgrade if name == "create_table")
    columns = {arg.name for arg in table_args[1:] if hasattr(arg, "name")}
    assert {"approval_id", "video_job_id", "telegram_user_id", "format", "state",
            "output_path", "metadata_json", "made_for_kids"} <= columns
    assert all("story_jobs" not in str(args) and "story_video_jobs" not in str(args)
               for name, args, _ in upgrade if name in {"drop_table", "drop_column"})


def test_youtube_publication_recovery_migration_only_adds_recovery_fields(monkeypatch):
    upgrade = _run_migration(monkeypatch, "0009_youtube_publication_recovery.py", "upgrade")
    additions = [args for name, args, _ in upgrade if name == "add_column"]
    assert len(additions) == 2
    assert {args[0] for args in additions} == {"story_video_youtube_publications"}
    assert {args[1].name for args in additions} == {"recovery_attempt_count", "failure_stage"}
    assert not any(name in {"drop_table", "drop_column", "drop_index", "create_table"}
                   for name, _, _ in upgrade)
    assert {name for name, _, _ in upgrade} == {
        "drop_constraint", "create_check_constraint", "add_column"
    }


def test_story_media_migration_is_additive_and_stores_metadata_only(monkeypatch):
    upgrade = _run_migration(monkeypatch, "0010_story_media_objects.py", "upgrade")
    assert [args[0] for name, args, _ in upgrade if name == "create_table"] == ["story_media_objects"]
    assert not any(name in {"drop_table", "drop_column", "drop_index", "alter_column"}
                   for name, _, _ in upgrade)
    args = next(args for name, args, _ in upgrade if name == "create_table")
    columns = {value.name for value in args[1:] if hasattr(value, "name")}
    assert {"story_job_id", "telegram_user_id", "media_kind", "object_key",
            "checksum_sha256", "file_size_bytes", "duration_seconds", "status"} <= columns
    assert "media_bytes" not in columns

    downgrade = _run_migration(monkeypatch, "0010_story_media_objects.py", "downgrade")
    assert [args[0] for name, args, _ in downgrade if name == "drop_table"] == ["story_media_objects"]
    assert "story_jobs" not in str(downgrade)


def test_telegram_webhook_receipt_migration_is_additive(monkeypatch):
    upgrade = _run_migration(monkeypatch, "0011_telegram_webhook_receipts.py", "upgrade")
    assert [args[0] for name, args, _ in upgrade if name == "create_table"] == [
        "telegram_webhook_receipts"
    ]
    assert not any(name in {"drop_table", "drop_column", "drop_index"}
                   for name, _, _ in upgrade)
    downgrade = _run_migration(monkeypatch, "0011_telegram_webhook_receipts.py", "downgrade")
    assert [args[0] for name, args, _ in downgrade if name == "drop_table"] == [
        "telegram_webhook_receipts"
    ]
