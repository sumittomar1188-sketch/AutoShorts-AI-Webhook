"""Allowlisted classification of missing Story Agent PostgreSQL schema objects."""

import re


STORY_SCHEMA_OBJECTS = {
    "story_studio_sessions": {
        "telegram_user_id", "chat_id", "stage", "genre", "idea", "last_update_id", "updated_at",
    },
    "story_jobs": {
        "id", "telegram_user_id", "chat_id", "request_update_id", "checkpoint_thread_id",
        "original_request", "topic", "genre", "language", "tone", "additional_instructions",
        "status", "generated_story", "estimated_duration_seconds", "emotion_analysis", "error_code",
        "attempt_count", "cancel_requested", "claimed_by", "claim_token", "lease_expires_at",
        "delivery_status", "delivered_chunk_count", "delivery_chunk_count",
        "delivery_lease_expires_at", "delivery_token", "delivery_error_code",
        "delivery_notice_sent", "delivery_notice_claimed", "progress_message_id", "completed_at",
        "delivered_at", "created_at", "updated_at", "conversation_id",
    },
    "story_audio_assets": {
        "id", "story_job_id", "generation_status", "delivery_status", "audio_path",
        "audio_format", "mime_type", "duration_seconds", "file_size_bytes", "voice", "model",
        "narration_style", "checksum_sha256", "telegram_file_id", "status_message_id",
        "generation_attempt_count", "delivery_attempt_count", "generation_error_code",
        "delivery_error_code", "generation_claim_token", "generation_lease_expires_at",
        "delivery_claim_token", "delivery_lease_expires_at", "next_generation_at",
        "next_delivery_at", "completion_notice_claimed", "completion_notice_sent",
        "failure_notice_claimed", "created_at", "updated_at",
    },
    "story_video_jobs": {
        "id", "story_job_id", "audio_asset_id", "conversation_id", "telegram_user_id", "chat_id",
        "genre", "language", "story_duration_seconds", "audio_duration_seconds", "audio_path", "output_path", "scene_plan",
        "subtitle_mode", "status", "delivery_status", "attempt_count", "delivery_attempt_count",
        "error_code", "claim_token", "lease_expires_at", "next_attempt_at", "delivery_claim_token",
        "delivery_lease_expires_at", "next_delivery_at", "telegram_file_id", "created_at", "updated_at",
        "completed_at", "delivered_at",
    },
    "youtube_accounts": {
        "telegram_user_id", "channel_id", "channel_title", "encrypted_refresh_token",
        "scopes", "created_at", "updated_at",
    },
    "story_video_youtube_approvals": {
        "id", "video_job_id", "telegram_user_id", "chat_id", "mp4_path", "status",
        "prompt_message_id", "prompt_attempt_count", "prompt_claim_token", "prompt_lease_expires_at",
        "next_prompt_at", "oauth_state_hash", "oauth_state_expires_at", "resumable_session_encrypted",
        "upload_attempt_count", "upload_claim_token", "upload_lease_expires_at", "next_upload_at",
        "youtube_video_id", "error_code", "created_at", "updated_at",
    },
    "story_video_youtube_publications": {
        "id", "approval_id", "video_job_id", "telegram_user_id", "chat_id", "format", "state",
        "output_path", "metadata_json", "made_for_kids", "attempt_count", "lease_token",
        "lease_expires_at", "error_code", "created_at", "updated_at",
    },
}
REQUIRED_MIGRATION_BY_TABLE = {
    "youtube_accounts": "0007_youtube_video_approval",
    "story_video_youtube_approvals": "0007_youtube_video_approval",
    "story_video_youtube_publications": "0008_youtube_publication_formats",
    "story_video_jobs": "0006_story_video_jobs",
    "story_audio_assets": "0005_story_audio_assets",
    "story_jobs": "0004_story_delivery_leases",
    "story_studio_sessions": "0003_story_jobs",
}


def _required_migration(table: str, column: str | None = None) -> str:
    if table == "story_jobs" and column == "conversation_id":
        return "0006_story_video_jobs"
    return REQUIRED_MIGRATION_BY_TABLE[table]

_RELATION_MISSING = re.compile(
    r'relation (?:"[A-Za-z0-9_]+"\.)?"([A-Za-z0-9_]+)" does not exist\Z'
)
_RELATION_DOTTED_MISSING = re.compile(
    r'relation "[A-Za-z0-9_]+\.([A-Za-z0-9_]+)" does not exist\Z'
)
_COLUMN_WITH_RELATION_MISSING = re.compile(
    r'column "([A-Za-z0-9_]+)" of relation (?:"[A-Za-z0-9_]+"\.)?"([A-Za-z0-9_]+)" does not exist\Z'
)
_COLUMN_DOTTED_RELATION_MISSING = re.compile(
    r'column "([A-Za-z0-9_]+)" of relation "[A-Za-z0-9_]+\.([A-Za-z0-9_]+)" does not exist\Z'
)
_COLUMN_MISSING = re.compile(r'column "([A-Za-z0-9_]+)" does not exist\Z')


def _message_primary(original, diagnostic) -> str:
    primary = getattr(diagnostic, "message_primary", None)
    if isinstance(primary, str) and primary:
        return primary[:512]
    # asyncpg exposes PostgreSQL's primary error message through __str__, but
    # does not expose psycopg's .diag.message_primary attribute.
    try:
        return str(original)[:512]
    except Exception:
        return ""


def safe_story_schema_diagnostic(exc: Exception) -> dict[str, str] | None:
    """Return fixed metadata for known Story tables/columns; never return raw text."""
    original = getattr(exc, "orig", None)
    if original is None:
        return None
    sqlstate = getattr(original, "sqlstate", None) or getattr(original, "pgcode", None)
    diagnostic = getattr(original, "diag", None)
    primary = _message_primary(original, diagnostic)

    if sqlstate == "42P01":  # undefined_table
        match = _RELATION_MISSING.fullmatch(primary) or _RELATION_DOTTED_MISSING.fullmatch(primary)
        if match and match.group(1) in STORY_SCHEMA_OBJECTS:
            required_migration = REQUIRED_MIGRATION_BY_TABLE[match.group(1)]
            return {
                "database_sqlstate": sqlstate,
                "schema_object": match.group(1),
                "required_migration": required_migration,
                "schema_error": "required_story_table_missing",
            }
    elif sqlstate == "42703":  # undefined_column
        match = (
            _COLUMN_WITH_RELATION_MISSING.fullmatch(primary)
            or _COLUMN_DOTTED_RELATION_MISSING.fullmatch(primary)
        )
        if match:
            column, table = match.groups()
            if table in STORY_SCHEMA_OBJECTS and column in STORY_SCHEMA_OBJECTS[table]:
                required_migration = _required_migration(table, column)
                return {
                    "database_sqlstate": sqlstate,
                    "schema_object": f"{table}.{column}",
                    "required_migration": required_migration,
                    "schema_error": "required_story_column_missing",
                }
        match = _COLUMN_MISSING.fullmatch(primary)
        if match:
            column = match.group(1)
            matching_tables = [table for table, columns in STORY_SCHEMA_OBJECTS.items() if column in columns]
            if len(matching_tables) == 1:
                matching_table = matching_tables[0]
                required_migration = _required_migration(matching_table, column)
                return {
                    "database_sqlstate": sqlstate,
                    "schema_object": f"{matching_table}.{column}",
                    "required_migration": required_migration,
                    "schema_error": "required_story_column_missing",
                }
    return None
