import logging
import json
import re
from contextlib import asynccontextmanager
from time import perf_counter
from uuid import UUID, uuid4

from langchain_core.messages import HumanMessage, RemoveMessage
from telegram_ai_agent.agents.groq_cooldown import GroqCooldownActive, get_shared_groq_cooldown
from telegram import Update
from telegram.constants import ParseMode
from telegram import InlineKeyboardButton, InlineKeyboardMarkup, Update
from telegram.ext import CallbackQueryHandler, CommandHandler, ContextTypes
from telegram.error import Conflict

from telegram_ai_agent.bot.errors import log_failure, telegram_error_message
from telegram_ai_agent.bot.formatting import (
    format_telegram_chunks,
    search_sources_from_messages,
    source_urls_from_messages,
)
from telegram_ai_agent.database.repository import Repository
from telegram_ai_agent.database.schema_diagnostics import safe_story_schema_diagnostic
from telegram_ai_agent.observability import correlation_id_var, log_context
from telegram_ai_agent.stories.youtube import YouTubeService
from telegram_ai_agent.stories.requests import (
    DEFAULT_STORY_DURATION_SECONDS,
    MAX_STORY_DURATION_SECONDS,
    MIN_STORY_DURATION_SECONDS,
    GENRES,
    parse_requested_duration,
    parse_story_request,
)

logger = logging.getLogger(__name__)
_story_studio_schema_warning_emitted = False
_STORY_STUDIO_PAYLOAD_PREFIX = "__autos_story_studio_v1__:"


def _encode_story_studio_payload(idea: str, additional: str | None) -> str:
    return _STORY_STUDIO_PAYLOAD_PREFIX + json.dumps(
        {"idea": idea, "additional": additional}, ensure_ascii=False, separators=(",", ":")
    )


def _decode_story_studio_payload(value: str | None) -> tuple[str, str | None]:
    if not value or not value.startswith(_STORY_STUDIO_PAYLOAD_PREFIX):
        return value or "", None
    try:
        payload = json.loads(value[len(_STORY_STUDIO_PAYLOAD_PREFIX):])
    except (TypeError, ValueError):
        return value, None
    if not isinstance(payload, dict) or not isinstance(payload.get("idea"), str):
        return value, None
    additional = payload.get("additional")
    return payload["idea"], additional if isinstance(additional, str) else None


def _duration_prompt() -> str:
    return "How long should the story be? Choose 1–150 seconds (for example: 1 min or 1min). Reply 'default' for 150 seconds."


def _log_story_studio_schema_fallback(error: Exception, details: dict[str, str]) -> None:
    global _story_studio_schema_warning_emitted
    if _story_studio_schema_warning_emitted:
        return
    _story_studio_schema_warning_emitted = True
    logger.error(
        "Story Studio schema is unavailable; normal chat will continue. Apply migrations through "
        "0004_story_delivery_leases to enable Story Studio",
        extra=log_context(
            exception_class=type(error).__name__,
            database_exception_class=type(getattr(error, "orig", error)).__name__,
            **details,
        ),
    )


def _repository(context: ContextTypes.DEFAULT_TYPE) -> Repository:
    return Repository(context.application.bot_data["session_factory"])


def _user_details(update: Update) -> tuple[int, str | None, str | None]:
    user = update.effective_user
    if user is None:
        raise ValueError("Telegram update has no user")
    return user.id, user.username, user.first_name


def _message_text(content) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(str(block.get("text", "")) for block in content if isinstance(block, dict))
    return str(content)


def _current_turn_messages(messages, user_text: str):
    for index in range(len(messages) - 1, -1, -1):
        message = messages[index]
        if isinstance(message, HumanMessage) and message.content == user_text:
            return messages[index:]
    return []


@asynccontextmanager
async def _serialized_user_request(context: ContextTypes.DEFAULT_TYPE, repository: Repository, telegram_user_id: int):
    queue = context.application.bot_data["request_queue"]
    context_token = None
    if correlation_id_var.get() == "unavailable":
        context_token = correlation_id_var.set(uuid4().hex)
    try:
        async with queue.hold(telegram_user_id):
            async with repository.user_request_lock(telegram_user_id):
                yield
    finally:
        if context_token is not None:
            correlation_id_var.reset(context_token)


async def _reply_formatted(
    message,
    text: str,
    allowed_urls: set[str] | None = None,
    search_sources=None,
) -> None:
    for chunk in format_telegram_chunks(text, allowed_urls, search_sources=search_sources):
        await message.reply_text(chunk, parse_mode=ParseMode.HTML)


async def start_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    telegram_id, username, first_name = _user_details(update)
    repository = _repository(context)
    async with _serialized_user_request(context, repository, telegram_id):
        await repository.get_or_create_active_conversation(telegram_id, username, first_name)
    await update.effective_message.reply_text(
        "Hi! I’m your AI assistant. Ask me anything, or use /newchat to start a fresh conversation."
    )


async def newchat_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    telegram_id, username, first_name = _user_details(update)
    repository = _repository(context)
    async with _serialized_user_request(context, repository, telegram_id):
        await repository.create_new_conversation(telegram_id, username, first_name)
    await update.effective_message.reply_text("Started a new conversation. Your previous chat is still saved.")


def _story_genre_keyboard() -> InlineKeyboardMarkup:
    names = ["Horror", "Romance", "Sci-Fi", "Mystery", "Comedy", "Motivational", "Thriller", "Adventure", "Custom Story"]
    return InlineKeyboardMarkup([
        [InlineKeyboardButton(names[index], callback_data=f"story:genre:{value}")
         for value, index in pair]
        for pair in (
            [("horror", 0), ("romance", 1)],
            [("sci-fi", 2), ("mystery", 3)],
            [("comedy", 4), ("motivational", 5)],
            [("thriller", 6), ("adventure", 7)],
            [("custom", 8)],
        )
    ])


async def _enqueue_story(update: Update, context: ContextTypes.DEFAULT_TYPE, request_text: str, *, genre: str | None = None, topic: str | None = None, additional: str | None = None) -> None:
    user = update.effective_user
    message = update.effective_message
    if user is None or message is None:
        return
    parse_text = f"{request_text}\n{additional}" if additional else request_text
    parsed = parse_story_request(parse_text, forced_genre=genre)
    requested_duration = parsed.requested_duration_seconds
    if requested_duration is not None and not MIN_STORY_DURATION_SECONDS <= requested_duration <= MAX_STORY_DURATION_SECONDS:
        await message.reply_text("Story duration must be between 1 and 150 seconds. Please choose a valid duration.")
        return
    final_topic = topic or parsed.topic
    if len(final_topic.strip()) < 3:
        await message.reply_text("What should the story be about? Please share a little more detail.")
        return
    repository = _repository(context)
    job, created = await repository.create_story_job(
        telegram_user_id=user.id,
        chat_id=message.chat_id,
        update_id=update.update_id,
        original_request=parse_text,
        topic=final_topic,
        genre=genre or parsed.genre,
        language=parsed.language,
        tone=parsed.tone,
        additional_instructions=additional,
    )
    if not created:
        await message.reply_text("This story request is already queued or being processed.")
        return
    ack = await message.reply_text("Your story request is queued. I'll send progress updates while it's being created and deliver it here when it's ready.")
    await repository.save_story_progress_message(job.id, ack.message_id)


async def story_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    user = update.effective_user
    message = update.effective_message
    if user is None or message is None:
        return
    repository = _repository(context)
    async with _serialized_user_request(context, repository, user.id):
        request_text = " ".join(context.args or []).strip()
        if request_text:
            parsed = parse_story_request(request_text)
            if len(parsed.topic) < 3:
                await message.reply_text("What should happen in the story? Add a short idea after /story.")
                return
            await _enqueue_story(update, context, request_text)
            return
        existing = await repository.get_story_studio_session(user.id)
        if existing is not None and existing.last_update_id == update.update_id:
            return
        await repository.set_story_studio_session(
            user.id, message.chat_id, "genre", last_update_id=update.update_id
        )
        await message.reply_text(
            "Welcome to Story Studio! Choose a genre:",
            reply_markup=_story_genre_keyboard(),
        )


async def story_callback(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    query = update.callback_query
    if query is None or update.effective_user is None:
        return
    await query.answer()
    data = query.data or ""
    match = re.fullmatch(r"story:genre:([a-z-]+)", data)
    if not match:
        await query.edit_message_text("That Story Studio choice is no longer valid. Send /story to start again.")
        return
    genre = match.group(1)
    if genre not in {*GENRES.keys(), "custom"}:
        await query.edit_message_text("Please choose a listed genre, or restart with /story.")
        return
    if query.message is None:
        await query.edit_message_text("That Story Studio message is unavailable. Send /story to restart.")
        return
    repository = _repository(context)
    async with _serialized_user_request(context, repository, update.effective_user.id):
        existing = await repository.get_story_studio_session(update.effective_user.id)
        if existing is not None and existing.last_update_id == update.update_id:
            return
        advanced = await repository.advance_story_studio_session(
            update.effective_user.id,
            query.message.chat_id,
            expected_stage="genre",
            stage="idea",
            genre=genre,
            update_id=update.update_id,
        )
        if not advanced:
            await query.edit_message_text("That Story Studio choice has expired. Send /story to start again.")
            return
        await query.edit_message_text(f"{genre.title()} selected. Tell me your story idea.")


async def cancel_story_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if update.effective_user is None or update.effective_message is None:
        return
    repository = _repository(context)
    job = await repository.latest_active_story_job(update.effective_user.id)
    if job is None:
        await update.effective_message.reply_text("You don’t have an active story job to cancel.")
        return
    status = await repository.request_story_cancellation(job.id, update.effective_user.id)
    await update.effective_message.reply_text(
        "Story cancellation requested." if status else "That story job is already finished."
    )


async def story_last_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    user, message = update.effective_user, update.effective_message
    if user is None or message is None:
        return
    repository = _repository(context)
    job = await repository.latest_completed_story_job(user.id)
    if job is None:
        await message.reply_text("You don’t have a completed story saved yet.")
        return
    from telegram_ai_agent.stories.worker import job_response_text

    await _reply_formatted(message, job_response_text(job))


async def _handle_story_studio_text(update: Update, context: ContextTypes.DEFAULT_TYPE) -> bool:
    user, message = update.effective_user, update.effective_message
    if user is None or message is None or not message.text:
        return False
    if "story_worker" not in context.application.bot_data:
        return False
    repository = _repository(context)
    async with _serialized_user_request(context, repository, user.id):
        session = await repository.get_story_studio_session(user.id)
        if session is None or session.chat_id != message.chat_id:
            return False
        if session.last_update_id == update.update_id:
            return True
        text = message.text.strip()
        if session.stage == "idea":
            if len(text) < 3:
                await message.reply_text("Please share a little more detail for the story idea.")
                return True
            advanced = await repository.advance_story_studio_session(
                user.id, message.chat_id, expected_stage="idea", stage="instructions",
                genre=session.genre, idea=text, update_id=update.update_id,
            )
            if not advanced:
                await message.reply_text("That story step has changed. Please follow the latest Story Studio prompt.")
                return True
            keyboard = InlineKeyboardMarkup([[InlineKeyboardButton("No extra instructions", callback_data="story:instructions:none")]])
            await message.reply_text("Any additional instructions? Send them, or tap the button to continue.", reply_markup=keyboard)
            return True
        if session.stage == "instructions":
            additional = None if text.lower() in {"skip", "none", "no", "no thanks"} else text[:2000]
            cleared = await repository.advance_story_studio_session(
                user.id, message.chat_id, expected_stage="instructions", stage="duration",
                genre=session.genre, idea=_encode_story_studio_payload(session.idea or "", additional),
                update_id=update.update_id,
            )
            if not cleared:
                await message.reply_text("That story step has changed. Please follow the latest Story Studio prompt.")
                return True
            await message.reply_text(_duration_prompt())
            return True
        if session.stage == "duration":
            selected_duration = parse_requested_duration(text)
            if text.casefold() in {"default", "default duration", "skip"}:
                selected_duration = DEFAULT_STORY_DURATION_SECONDS
            if selected_duration is None or not MIN_STORY_DURATION_SECONDS <= selected_duration <= MAX_STORY_DURATION_SECONDS:
                await message.reply_text(_duration_prompt())
                return True
            idea, additional = _decode_story_studio_payload(session.idea)
            if len(idea.strip()) < 3:
                await message.reply_text("That Story Studio draft is unavailable. Send /story to start again.")
                return True
            advanced = await repository.advance_story_studio_session(
                user.id, message.chat_id, expected_stage="duration", stage="completed",
                genre=session.genre, idea=session.idea, update_id=update.update_id,
            )
            if not advanced:
                await message.reply_text("That story step has changed. Please follow the latest Story Studio prompt.")
                return True
            request_text = f"/story {selected_duration} seconds {idea}"
            await _enqueue_story(
                update, context, request_text, genre=session.genre,
                topic=idea, additional=additional,
            )
            return True
        return False


async def story_instructions_callback(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    query = update.callback_query
    user = update.effective_user
    if query is None or user is None:
        return
    await query.answer()
    if query.message is None:
        return
    repository = _repository(context)
    async with _serialized_user_request(context, repository, user.id):
        session = await repository.get_story_studio_session(user.id)
        if session is None or session.chat_id != query.message.chat_id:
            await query.edit_message_text("That Story Studio step expired. Send /story to start again.")
            return
        if session.last_update_id == update.update_id:
            return
        if session.stage != "instructions":
            await query.edit_message_text("That Story Studio step expired. Send /story to start again.")
            return
        advanced = await repository.advance_story_studio_session(
            user.id, query.message.chat_id, expected_stage="instructions", stage="duration",
            genre=session.genre, idea=_encode_story_studio_payload(session.idea or "", None),
            update_id=update.update_id,
        )
        if not advanced:
            await query.edit_message_text("That Story Studio step expired. Send /story to start again.")
            return
        await query.edit_message_text(_duration_prompt())


async def _reconcile_failed_checkpoint_turns(agent, repository, conversation_id, config) -> set[str]:
    """Remove previously failed user turns from the latest checkpoint before a new request."""
    failed_lookup = getattr(repository, "failed_telegram_update_ids", None)
    if not callable(failed_lookup) or not callable(getattr(agent, "aget_state", None)):
        return set()
    failed_ids = await failed_lookup(conversation_id)
    state = await agent.aget_state(config)
    messages = list((getattr(state, "values", None) or {}).get("messages", []))
    stale_message_ids = {
        f"telegram-update-{update_id}" for update_id in failed_ids
    }
    removals = [
        RemoveMessage(id=message.id)
        for message in messages
        if getattr(message, "id", None) in stale_message_ids
    ]
    if removals:
        await agent.aupdate_state(config, {"messages": removals})
        logger.warning(
            "Removed failed Telegram turns from the active conversation checkpoint",
            extra=log_context(rollback_message_count=len(removals)),
        )
    return {
        message.id for message in messages
        if getattr(message, "id", None) and message.id not in stale_message_ids
    }


async def _rollback_failed_checkpoint_turn(agent, config, previous_message_ids: set[str]) -> int:
    """Restore checkpoint history to the state before the current Telegram update."""
    if not callable(getattr(agent, "aget_state", None)) or not callable(getattr(agent, "aupdate_state", None)):
        return 0
    state = await agent.aget_state(config)
    messages = list((getattr(state, "values", None) or {}).get("messages", []))
    removals = [
        RemoveMessage(id=message.id)
        for message in messages
        if getattr(message, "id", None) and message.id not in previous_message_ids
    ]
    if removals:
        await agent.aupdate_state(config, {"messages": removals})
    return len(removals)


async def _handle_text_message(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    message = update.effective_message
    if message is None or not message.text:
        return
    text = message.text.strip()
    settings = context.application.bot_data["settings"]
    if not text:
        await message.reply_text("Please send a text message.")
        return
    telegram_id, username, first_name = _user_details(update)
    try:
        try:
            if await _handle_story_studio_text(update, context):
                return
        except Exception as story_exc:
            schema_details = safe_story_schema_diagnostic(story_exc)
            schema_object = schema_details.get("schema_object", "") if schema_details else ""
            if schema_details is None or not (
                schema_object == "story_studio_sessions"
                or schema_object.startswith("story_studio_sessions.")
            ):
                raise
            _log_story_studio_schema_fallback(story_exc, schema_details)

        if len(text) > settings.max_message_length:
            await message.reply_text(f"That message is too long. Please keep it under {settings.max_message_length} characters.")
            return

        repository = _repository(context)
        async with _serialized_user_request(context, repository, telegram_id):
            conversation, _ = await repository.get_or_create_active_conversation(telegram_id, username, first_name)
            saved = await repository.save_user_message(conversation.id, text, update.update_id)
            if not saved:
                logger.info("Checking duplicate Telegram update for safe recovery", extra=log_context())
            work = await repository.begin_or_resume_telegram_update(telegram_id, update.update_id, text)
            if work.status == "completed":
                return
            if work.status == "conflict" or work.conversation is None:
                logger.warning("Telegram update did not match a recoverable saved message", extra=log_context())
                await message.reply_text("I couldn’t safely match that update to its saved conversation. Please send it again.")
                return
            conversation = work.conversation
            agent = context.application.bot_data["agent"]
            agent_config = {"configurable": {"thread_id": conversation.thread_id}}
            previous_checkpoint_message_ids: set[str] = set()
            checkpoint_snapshot_captured = False
            try:
                previous_checkpoint_message_ids = await _reconcile_failed_checkpoint_turns(
                    agent, repository, conversation.id, agent_config
                )
                checkpoint_snapshot_captured = True
                result = await agent.ainvoke(
                    {"messages": [HumanMessage(content=text, id=f"telegram-update-{update.update_id}")]},
                    config=agent_config,
                    context={"telegram_profile_first_name": first_name},
                )
                answer = _message_text(result["messages"][-1].content).strip()
                if not answer:
                    raise RuntimeError("Agent returned an empty response")
                await repository.save_assistant_message(conversation.id, answer, update.update_id)
            except Exception as request_exc:
                if checkpoint_snapshot_captured:
                    try:
                        rollback_count = await _rollback_failed_checkpoint_turn(
                            agent, agent_config, previous_checkpoint_message_ids
                        )
                        logger.info(
                            "Failed Telegram request checkpoint rollback completed",
                            extra=log_context(rollback_message_count=rollback_count),
                        )
                    except Exception as rollback_exc:
                        logger.error(
                            "Failed Telegram request checkpoint rollback failed",
                            extra=log_context(
                                exception_class=type(rollback_exc).__name__,
                                original_exception_class=type(request_exc).__name__,
                            ),
                        )
                try:
                    await repository.mark_telegram_update_failed(update.update_id)
                except Exception as status_exc:
                    logger.error(
                        "Failed to mark Telegram update as failed",
                        extra=log_context(exception_class=type(status_exc).__name__),
                    )
                raise
        current_turn = _current_turn_messages(result["messages"], text)
        allowed_urls = source_urls_from_messages(current_turn)
        search_sources = search_sources_from_messages(current_turn)
    except Exception as exc:
        category = log_failure(exc, operation="telegram_message")
        if isinstance(exc, GroqCooldownActive) and not get_shared_groq_cooldown(settings.groq_model).claim_user_notice(telegram_id):
            return
        try:
            await message.reply_text(
                telegram_error_message(category,
                    retry_after_seconds=getattr(exc, "retry_after_seconds", None),
                    limit_type=getattr(exc, "limit_type", None),
                    wait_known=getattr(exc, "wait_known", True))
            )
        except Exception as telegram_exc:
            logger.warning("Telegram error reply failed (%s)", type(telegram_exc).__name__)
        return

    try:
        await _reply_formatted(message, answer, allowed_urls, search_sources)
    except Exception as exc:
        # The generated answer is committed before delivery; Telegram may redeliver its update.
        logger.warning("Telegram response delivery failed (%s)", type(exc).__name__)


async def handle_text_message(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    message = update.effective_message
    if message is None or not message.text or not message.text.strip():
        return await _handle_text_message(update, context)
    context_token = correlation_id_var.set(uuid4().hex)
    started = perf_counter()
    logger.info("Telegram request started", extra=log_context())
    try:
        await _handle_text_message(update, context)
    finally:
        logger.info(
            "Telegram request completed",
            extra=log_context(request_duration_seconds=round(perf_counter() - started, 6)),
        )
        correlation_id_var.reset(context_token)


async def error_handler(update: object, context: ContextTypes.DEFAULT_TYPE) -> None:
    error = context.error
    if error is not None:
        update_id = getattr(update, "update_id", None)
        if isinstance(update_id, int):
            context.application.bot_data.setdefault("failed_webhook_update_ids", set()).add(update_id)
        if update is None and isinstance(error, Conflict):
            logger.error(
                "Telegram getUpdates polling conflict",
                extra=log_context(
                    operation="telegram_get_updates",
                    category="polling_conflict",
                    exception_class=type(error).__name__,
                ),
            )
            return
        log_failure(error, operation="telegram_handler")
    else:
        logger.error("Unhandled Telegram handler error without exception details")


async def youtube_callback(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    query = update.callback_query
    if query is None or query.from_user is None or not query.data:
        return
    parts = query.data.split(":", 2)
    if len(parts) != 3 or parts[0] != "youtube":
        await query.answer("This YouTube action is invalid.", show_alert=True)
        return
    action, raw_video_id = parts[1], parts[2]
    try:
        video_job_id = UUID(raw_video_id)
    except ValueError:
        await query.answer("This upload request is invalid.", show_alert=True)
        return
    user_id = query.from_user.id
    settings = context.application.bot_data.get("settings")
    if not context.application.bot_data.get("youtube_runtime_enabled", False):
        await query.answer("YouTube upload is not configured. Your Telegram video remains available.", show_alert=True)
        return
    repository = Repository(context.application.bot_data["session_factory"])
    service: YouTubeService | None = context.application.bot_data.get("youtube_service")
    try:
        if action in {"formatshorts", "formatlong"}:
            selected = "shorts" if action == "formatshorts" else "long"
            status = await repository.select_youtube_publication_format(video_job_id, user_id, selected)
            if status is None:
                await query.answer("This video choice does not belong to your account.", show_alert=True)
            elif status == "queued":
                await query.answer("Format selected. Preparing your video.")
                try:
                    await query.edit_message_text(f"{selected.title()} format selected. Your video is being prepared.")
                except Exception:
                    pass
            else:
                await query.answer("A format was already selected for this video.", show_alert=True)
            return
        if action in {"kidsyes", "kidsno"}:
            status = await repository.set_youtube_publication_audience(
                video_job_id, user_id, made_for_kids=(action == "kidsyes"))
            if status is None:
                await query.answer("This video choice does not belong to your account.", show_alert=True)
                return
            if status == "oauth_pending" and service is not None:
                link = await service.begin_oauth(video_job_id, user_id)
                if link:
                    await query.answer("Connect your YouTube channel to continue.")
                    await context.application.bot.send_message(
                        chat_id=query.message.chat_id if query.message else user_id,
                        text="Your video is ready. Connect your YouTube channel to publish it.",
                        reply_markup=InlineKeyboardMarkup([[InlineKeyboardButton("Connect YouTube", url=link)]]),
                    )
                    return
            await query.answer("Your audience choice was saved. Upload is queued." if status == "queued"
                               else "This video has already been handled.")
            return
        if action in {"yes", "no"}:
            status = await repository.resolve_youtube_consent(
                video_job_id, user_id, yes=(action == "yes")
            )
            if status is None:
                await query.answer("This video request does not belong to your account.", show_alert=True)
                return
            if action == "no":
                if status == "denied":
                    await query.answer("YouTube upload skipped for this video.")
                    try:
                        await query.edit_message_text(
                            "YouTube upload skipped for this video. The video remains available here."
                        )
                    except Exception:
                        pass
                elif status == "awaiting_consent":
                    await query.answer("This video is not ready for a decision yet.", show_alert=True)
                else:
                    await query.answer("This video already has a YouTube decision and cannot be changed.", show_alert=True)
                return
            if status == "queued":
                await query.answer("A format was already selected for this video.", show_alert=True)
                return
            if status == "format_pending":
                await query.answer("Choose a video format.")
                await query.edit_message_text(
                    "Which version should I publish?",
                    reply_markup=InlineKeyboardMarkup([[
                        InlineKeyboardButton("YouTube Shorts", callback_data=f"youtube:formatshorts:{video_job_id}"),
                        InlineKeyboardButton("Long Video", callback_data=f"youtube:formatlong:{video_job_id}"),
                    ]]),
                )
                return
            if status != "oauth_pending" or service is None:
                await query.answer("This upload request has already been handled.", show_alert=True)
                return
            link = await service.begin_oauth(video_job_id, user_id)
            if link is None:
                await query.answer("This upload request has already been handled.", show_alert=True)
                return
            await query.answer("Connect your YouTube channel to continue.")
            await context.application.bot.send_message(
                chat_id=query.message.chat_id if query.message else user_id,
                text="Connect your YouTube channel to upload this approved video.",
                reply_markup=InlineKeyboardMarkup([[InlineKeyboardButton("Connect YouTube", url=link)]]),
            )
            return
        if action == "reconnect" and service is not None:
            link = await service.begin_reconnect(video_job_id, user_id)
            if link is None:
                await query.answer("This upload cannot be reconnected. Please request a new video upload.", show_alert=True)
                return
            await query.answer("Reconnect your YouTube channel to finish the approved upload.")
            await context.application.bot.send_message(
                chat_id=query.message.chat_id if query.message else user_id,
                text="Reconnect your YouTube channel to finish this approved upload.",
                reply_markup=InlineKeyboardMarkup([[InlineKeyboardButton("Reconnect YouTube", url=link)]]),
            )
            return
        if action == "retry":
            queued = await repository.retry_failed_youtube_upload(video_job_id, user_id)
            if queued:
                await query.answer("A new bounded upload retry has been queued.")
            else:
                await query.answer("This video cannot be retried from this account or is already handled.", show_alert=True)
            return
        await query.answer("This YouTube action is no longer available.", show_alert=True)
    except Exception as exc:
        logger.error("YouTube consent callback failed safely", extra=log_context(
            video_job_id=str(video_job_id), exception_class=type(exc).__name__,
        ))
        try:
            await query.answer("The YouTube request could not be processed. Your Telegram video is unchanged.", show_alert=True)
        except Exception:
            pass
