from contextlib import asynccontextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import uuid4

import asyncpg
import pytest
from langchain_core.messages import AIMessage, HumanMessage
from sqlalchemy.exc import ProgrammingError

from telegram_ai_agent.bot.commands import command_handlers
from telegram_ai_agent.bot.handlers import (
    _handle_story_studio_text,
    _handle_text_message,
    cancel_story_command,
    story_callback,
    story_command,
)
from telegram_ai_agent.bot.handlers import _decode_story_studio_payload


def _disable_request_lock(monkeypatch):
    @asynccontextmanager
    async def unlocked(context, repository, telegram_user_id):
        yield

    monkeypatch.setattr("telegram_ai_agent.bot.handlers._serialized_user_request", unlocked)


def test_story_commands_are_registered():
    names = {name for handler in command_handlers() for name in handler.commands}
    assert {"story", "storylast", "cancelstory", "start", "newchat"} <= names


@pytest.mark.asyncio
async def test_story_without_arguments_starts_persisted_interactive_studio(monkeypatch):
    _disable_request_lock(monkeypatch)
    repository = SimpleNamespace(
        set_story_studio_session=AsyncMock(),
        get_story_studio_session=AsyncMock(return_value=None),
    )
    monkeypatch.setattr("telegram_ai_agent.bot.handlers._repository", lambda context: repository)
    message = SimpleNamespace(chat_id=300, reply_text=AsyncMock())
    update = SimpleNamespace(
        effective_user=SimpleNamespace(id=30),
        effective_message=message,
        update_id=1030,
    )
    context = SimpleNamespace(args=[], application=SimpleNamespace(bot_data={}))

    await story_command(update, context)

    repository.set_story_studio_session.assert_awaited_once_with(
        30, 300, "genre", last_update_id=1030
    )
    message.reply_text.assert_awaited_once()
    assert "Choose a genre" in message.reply_text.await_args.args[0]
    keyboard = message.reply_text.await_args.kwargs["reply_markup"]
    assert len(keyboard.inline_keyboard) == 5


@pytest.mark.asyncio
async def test_direct_story_command_queues_job_and_acknowledges_promptly(monkeypatch):
    _disable_request_lock(monkeypatch)
    job_id = uuid4()
    events = []

    async def save_progress_message(*args):
        events.append(("save_progress_message_id", args))

    repository = SimpleNamespace(
        create_story_job=AsyncMock(return_value=(SimpleNamespace(id=job_id), True)),
        save_story_progress_message=AsyncMock(side_effect=save_progress_message),
    )
    monkeypatch.setattr("telegram_ai_agent.bot.handlers._repository", lambda context: repository)

    async def send_ack(*args, **kwargs):
        events.append(("queued_confirmation", args, kwargs))
        return SimpleNamespace(message_id=404)

    message = SimpleNamespace(
        chat_id=400,
        reply_text=AsyncMock(side_effect=send_ack),
    )
    update = SimpleNamespace(
        effective_user=SimpleNamespace(id=40),
        effective_message=message,
        update_id=8400,
    )
    context = SimpleNamespace(args=["a", "monkey", "comedy"], application=SimpleNamespace(bot_data={}))

    await story_command(update, context)

    kwargs = repository.create_story_job.await_args.kwargs
    assert kwargs["telegram_user_id"] == 40
    assert kwargs["chat_id"] == 400
    assert kwargs["genre"] == "comedy"
    assert "monkey" in kwargs["topic"]
    message.reply_text.assert_awaited_once()
    assert "being created" in message.reply_text.await_args.args[0]
    repository.save_story_progress_message.assert_awaited_once_with(job_id, 404)
    assert [event[0] for event in events] == ["queued_confirmation", "save_progress_message_id"]


@pytest.mark.asyncio
async def test_genre_callback_persists_per_user_session(monkeypatch):
    _disable_request_lock(monkeypatch)
    repository = SimpleNamespace(
        get_story_studio_session=AsyncMock(return_value=None),
        advance_story_studio_session=AsyncMock(return_value=True),
    )
    monkeypatch.setattr("telegram_ai_agent.bot.handlers._repository", lambda context: repository)
    query = SimpleNamespace(
        data="story:genre:horror",
        message=SimpleNamespace(chat_id=500),
        answer=AsyncMock(),
        edit_message_text=AsyncMock(),
    )
    update = SimpleNamespace(callback_query=query, effective_user=SimpleNamespace(id=50), update_id=5050)
    context = SimpleNamespace(application=SimpleNamespace(bot_data={}))

    await story_callback(update, context)

    repository.advance_story_studio_session.assert_awaited_once_with(
        50, 500, expected_stage="genre", stage="idea", genre="horror", update_id=5050
    )
    query.answer.assert_awaited_once()


@pytest.mark.asyncio
async def test_cancelstory_uses_latest_active_owned_job(monkeypatch):
    active = SimpleNamespace(id=uuid4())
    repository = SimpleNamespace(
        latest_active_story_job=AsyncMock(return_value=active),
        request_story_cancellation=AsyncMock(return_value="running"),
    )
    monkeypatch.setattr("telegram_ai_agent.bot.handlers._repository", lambda context: repository)
    message = SimpleNamespace(reply_text=AsyncMock())
    update = SimpleNamespace(effective_user=SimpleNamespace(id=70), effective_message=message)

    await cancel_story_command(update, SimpleNamespace(application=SimpleNamespace(bot_data={"session_factory": object()})))

    repository.latest_active_story_job.assert_awaited_once_with(70)
    repository.request_story_cancellation.assert_awaited_once_with(active.id, 70)
    assert "requested" in message.reply_text.await_args.args[0]


@pytest.mark.asyncio
async def test_duplicate_story_studio_update_does_not_advance_or_enqueue(monkeypatch):
    _disable_request_lock(monkeypatch)
    repository = SimpleNamespace(
        get_story_studio_session=AsyncMock(return_value=SimpleNamespace(
            chat_id=700, stage="instructions", last_update_id=7700, genre="comedy", idea="a monkey at school",
        )),
        advance_story_studio_session=AsyncMock(),
    )
    monkeypatch.setattr("telegram_ai_agent.bot.handlers._repository", lambda context: repository)
    message = SimpleNamespace(chat_id=700, text="a monkey at school", reply_text=AsyncMock())
    update = SimpleNamespace(
        effective_user=SimpleNamespace(id=70), effective_message=message, update_id=7700,
    )
    context = SimpleNamespace(application=SimpleNamespace(bot_data={"story_worker": object()}))

    consumed = await _handle_story_studio_text(update, context)

    assert consumed is True
    repository.advance_story_studio_session.assert_not_awaited()
    message.reply_text.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("duration_text", "selected_seconds"),
    [("1 min ki only", 60), ("1min", 60), ("default", 150)],
)
async def test_story_studio_duration_reaches_persisted_job_unchanged(monkeypatch, duration_text, selected_seconds):
    _disable_request_lock(monkeypatch)
    job_id = uuid4()
    initial_session = SimpleNamespace(
        chat_id=701, stage="instructions", last_update_id=None,
        genre="horror", idea="A mother meets a chudail",
    )
    repository = SimpleNamespace(
        get_story_studio_session=AsyncMock(return_value=initial_session),
        advance_story_studio_session=AsyncMock(return_value=True),
        create_story_job=AsyncMock(return_value=(SimpleNamespace(id=job_id), True)),
        save_story_progress_message=AsyncMock(),
    )
    monkeypatch.setattr("telegram_ai_agent.bot.handlers._repository", lambda context: repository)
    context = SimpleNamespace(application=SimpleNamespace(bot_data={"story_worker": object()}))
    user = SimpleNamespace(id=71)

    instructions_message = SimpleNamespace(
        chat_id=701, text="A gentle but suspenseful ending", reply_text=AsyncMock()
    )
    instructions_update = SimpleNamespace(
        effective_user=user, effective_message=instructions_message, update_id=7701
    )
    assert await _handle_story_studio_text(instructions_update, context) is True
    first_advance = repository.advance_story_studio_session.await_args_list[0].kwargs
    assert first_advance["stage"] == "duration"
    idea, additional = _decode_story_studio_payload(first_advance["idea"])
    assert idea == "A mother meets a chudail"
    assert additional == "A gentle but suspenseful ending"
    assert "How long" in instructions_message.reply_text.await_args.args[0]

    duration_session = SimpleNamespace(
        chat_id=701, stage="duration", last_update_id=None,
        genre="horror", idea=first_advance["idea"],
    )
    repository.get_story_studio_session = AsyncMock(return_value=duration_session)
    duration_message = SimpleNamespace(chat_id=701, text=duration_text, reply_text=AsyncMock(
        return_value=SimpleNamespace(message_id=711)
    ))
    duration_update = SimpleNamespace(
        effective_user=user, effective_message=duration_message, update_id=7702
    )
    assert await _handle_story_studio_text(duration_update, context) is True

    args = repository.create_story_job.await_args.kwargs
    assert f"{selected_seconds} seconds" in args["original_request"]
    assert args["topic"] == "A mother meets a chudail"
    assert args["genre"] == "horror"
    assert args["additional_instructions"] == "A gentle but suspenseful ending"
    assert repository.save_story_progress_message.await_args.args == (job_id, 711)


@pytest.mark.asyncio
async def test_normal_chat_falls_through_when_story_studio_table_is_missing(monkeypatch, caplog):
    _disable_request_lock(monkeypatch)
    monkeypatch.setattr(
        "telegram_ai_agent.bot.handlers._story_studio_schema_warning_emitted", False
    )
    conversation = SimpleNamespace(id=uuid4(), thread_id="normal-chat-test")

    class RepositoryForNormalChat:
        async def get_story_studio_session(self, telegram_user_id):
            raise ProgrammingError(
                "SELECT story_studio_sessions.*",
                {"parameter": "not-logged"},
                asyncpg.exceptions.UndefinedTableError(
                    'relation "story_studio_sessions" does not exist'
                ),
            )

        async def get_or_create_active_conversation(self, *args):
            return conversation, False

        async def save_user_message(self, *args):
            return True

        async def begin_or_resume_telegram_update(self, *args):
            return SimpleNamespace(status="processing", conversation=conversation)

        async def save_assistant_message(self, *args):
            return None

    repository = RepositoryForNormalChat()
    monkeypatch.setattr("telegram_ai_agent.bot.handlers._repository", lambda unused: repository)
    agent = SimpleNamespace(
        ainvoke=AsyncMock(return_value={
            "messages": [HumanMessage(content="hii"), AIMessage(content="Hi! How can I help?")]
        })
    )
    message = SimpleNamespace(
        text="hii",
        chat_id=515,
        reply_text=AsyncMock(),
    )
    update = SimpleNamespace(
        effective_user=SimpleNamespace(id=51, username="public_username", first_name="Asha"),
        effective_message=message,
        update_id=5151,
    )
    context = SimpleNamespace(application=SimpleNamespace(bot_data={
        "story_worker": object(),
        "settings": SimpleNamespace(max_message_length=4000),
        "agent": agent,
    }))

    await _handle_text_message(update, context)

    agent.ainvoke.assert_awaited_once()
    message.reply_text.assert_awaited_once()
    assert message.reply_text.await_args.args[0] == "Hi! How can I help?"
    assert "normal chat will continue" in caplog.text
    assert "not-logged" not in caplog.text
    assert "hii" not in caplog.text
