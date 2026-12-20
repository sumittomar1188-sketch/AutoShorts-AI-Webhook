import asyncio
from contextlib import asynccontextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest

from telegram_ai_agent.bot.handlers import handle_text_message, newchat_command
from telegram_ai_agent.bot.handlers import _reply_formatted
from telegram_ai_agent.bot.request_queue import PerUserRequestQueue
from telegram_ai_agent.database.repository import Repository


@pytest.mark.asyncio
async def test_newchat_command_creates_conversation_and_confirms(monkeypatch):
    created = AsyncMock()

    @asynccontextmanager
    async def unlocked(self, telegram_user_id):
        yield

    monkeypatch.setattr(Repository, "user_request_lock", unlocked)
    monkeypatch.setattr(Repository, "create_new_conversation", created)
    message = SimpleNamespace(reply_text=AsyncMock())
    update = SimpleNamespace(
        effective_user=SimpleNamespace(id=111, username="sam", first_name="Sam"),
        effective_message=message,
    )
    context = SimpleNamespace(application=SimpleNamespace(bot_data={
        "session_factory": object(), "request_queue": PerUserRequestQueue(),
    }))

    await newchat_command(update, context)

    created.assert_awaited_once_with(111, "sam", "Sam")
    message.reply_text.assert_awaited_once_with("Started a new conversation. Your previous chat is still saved.")


@pytest.mark.asyncio
async def test_request_queue_preserves_user_order_without_blocking_other_users():
    queue = PerUserRequestQueue()
    first_started = asyncio.Event()
    release_first = asyncio.Event()
    order = []

    async def first_request():
        async with queue.hold(7):
            order.append("first-start")
            first_started.set()
            await release_first.wait()
            order.append("first-end")

    async def next_request(label):
        async with queue.hold(7):
            order.append(label)

    async def other_user_request():
        async with queue.hold(8):
            order.append("other-user")

    first = asyncio.create_task(first_request())
    await first_started.wait()
    second = asyncio.create_task(next_request("second"))
    third = asyncio.create_task(next_request("third"))
    await asyncio.sleep(0)
    other = asyncio.create_task(other_user_request())
    await other
    assert "other-user" in order
    release_first.set()
    await asyncio.gather(first, second, third)
    assert order.index("first-end") < order.index("second") < order.index("third")


@pytest.mark.asyncio
async def test_telegram_handler_sends_html_parse_mode():
    message = SimpleNamespace(reply_text=AsyncMock())
    await _reply_formatted(message, "**safe bold**")
    message.reply_text.assert_awaited_once_with("<b>safe bold</b>", parse_mode="HTML")


def _text_update(text, *, update_id=9101, user_id=501, first_name="Taylor", username="taylor_user"):
    message = SimpleNamespace(text=text, reply_text=AsyncMock())
    update = SimpleNamespace(
        effective_message=message,
        effective_user=SimpleNamespace(id=user_id, username=username, first_name=first_name),
        update_id=update_id,
    )
    return update, message


def _handler_context(agent):
    return SimpleNamespace(application=SimpleNamespace(bot_data={
        "session_factory": object(),
        "request_queue": PerUserRequestQueue(),
        "settings": SimpleNamespace(max_message_length=1000),
        "agent": agent,
    }))


@pytest.mark.asyncio
async def test_completed_duplicate_update_does_not_send_second_assistant_reply(monkeypatch):
    conversation = SimpleNamespace(id=uuid4(), thread_id="completed-thread")
    agent = SimpleNamespace(ainvoke=AsyncMock())

    @asynccontextmanager
    async def unlocked(self, telegram_user_id):
        yield

    monkeypatch.setattr(Repository, "user_request_lock", unlocked)
    monkeypatch.setattr(Repository, "get_or_create_active_conversation", AsyncMock(return_value=(conversation, False)))
    monkeypatch.setattr(Repository, "save_user_message", AsyncMock(return_value=False))
    monkeypatch.setattr(Repository, "begin_or_resume_telegram_update", AsyncMock(return_value=SimpleNamespace(
        status="completed", conversation=conversation, assistant_response="already delivered",
    )))
    update, message = _text_update("Hello")

    await handle_text_message(update, _handler_context(agent))

    agent.ainvoke.assert_not_awaited()
    message.reply_text.assert_not_awaited()


@pytest.mark.asyncio
async def test_failed_duplicate_update_reuses_original_thread_and_stable_message_id(monkeypatch):
    from langchain_core.messages import AIMessage, HumanMessage

    active = SimpleNamespace(id=uuid4(), thread_id="new-active-thread")
    original = SimpleNamespace(id=uuid4(), thread_id="original-thread")
    agent = SimpleNamespace(ainvoke=AsyncMock(return_value={"messages": [
        HumanMessage(content="Hello", id="telegram-update-9101"), AIMessage(content="Hi there."),
    ]}))

    @asynccontextmanager
    async def unlocked(self, telegram_user_id):
        yield

    monkeypatch.setattr(Repository, "user_request_lock", unlocked)
    monkeypatch.setattr(Repository, "get_or_create_active_conversation", AsyncMock(return_value=(active, False)))
    monkeypatch.setattr(Repository, "save_user_message", AsyncMock(return_value=False))
    monkeypatch.setattr(Repository, "begin_or_resume_telegram_update", AsyncMock(return_value=SimpleNamespace(
        status="processing", conversation=original, assistant_response=None,
    )))
    saved = AsyncMock()
    failed = AsyncMock()
    monkeypatch.setattr(Repository, "save_assistant_message", saved)
    monkeypatch.setattr(Repository, "mark_telegram_update_failed", failed)
    update, message = _text_update("Hello")

    await handle_text_message(update, _handler_context(agent))

    call = agent.ainvoke.await_args
    assert call.kwargs["config"]["configurable"]["thread_id"] == "original-thread"
    assert call.kwargs["context"] == {"telegram_profile_first_name": "Taylor"}
    assert call.args[0]["messages"][0].id == "telegram-update-9101"
    saved.assert_awaited_once_with(original.id, "Hi there.", 9101)
    failed.assert_not_awaited()
    message.reply_text.assert_awaited_once()


@pytest.mark.asyncio
async def test_agent_failure_marks_update_failed_for_redelivery(monkeypatch):
    conversation = SimpleNamespace(id=uuid4(), thread_id="retry-thread")
    agent = SimpleNamespace(ainvoke=AsyncMock(side_effect=RuntimeError("provider detail stays hidden")))

    @asynccontextmanager
    async def unlocked(self, telegram_user_id):
        yield

    monkeypatch.setattr(Repository, "user_request_lock", unlocked)
    monkeypatch.setattr(Repository, "get_or_create_active_conversation", AsyncMock(return_value=(conversation, False)))
    monkeypatch.setattr(Repository, "save_user_message", AsyncMock(return_value=True))
    monkeypatch.setattr(Repository, "begin_or_resume_telegram_update", AsyncMock(return_value=SimpleNamespace(
        status="processing", conversation=conversation, assistant_response=None,
    )))
    failed = AsyncMock()
    monkeypatch.setattr(Repository, "mark_telegram_update_failed", failed)
    update, message = _text_update("Hello", update_id=9102)

    await handle_text_message(update, _handler_context(agent))

    failed.assert_awaited_once_with(9102)
    assert "provider detail stays hidden" not in str(message.reply_text.await_args)


@pytest.mark.asyncio
async def test_failed_request_is_removed_from_checkpoint_before_unrelated_next_message(monkeypatch):
    from langchain_core.messages import AIMessage, HumanMessage, RemoveMessage

    conversation = SimpleNamespace(id=uuid4(), thread_id="rollback-thread")
    checkpoint_messages = [
        HumanMessage(content="Earlier successful turn", id="old-user"),
        AIMessage(content="Earlier answer", id="old-assistant"),
        HumanMessage(content="Failed long question", id="telegram-update-9201"),
    ]
    state = SimpleNamespace(values={"messages": checkpoint_messages})

    class Agent:
        async def aget_state(self, _config):
            return state

        async def aupdate_state(self, _config, update):
            remove_ids = {m.id for m in update["messages"] if isinstance(m, RemoveMessage)}
            state.values["messages"] = [m for m in state.values["messages"] if m.id not in remove_ids]

        async def ainvoke(self, input_value, **kwargs):
            assert all(m.id != "telegram-update-9201" for m in state.values["messages"])
            state.values["messages"].extend(input_value["messages"])
            return {"messages": [*state.values["messages"], AIMessage(content="New reply", id="new-ai")]}

    agent = Agent()

    @asynccontextmanager
    async def unlocked(self, telegram_user_id):
        yield

    monkeypatch.setattr(Repository, "user_request_lock", unlocked)
    monkeypatch.setattr(Repository, "get_or_create_active_conversation", AsyncMock(return_value=(conversation, False)))
    monkeypatch.setattr(Repository, "save_user_message", AsyncMock(return_value=True))
    monkeypatch.setattr(Repository, "begin_or_resume_telegram_update", AsyncMock(return_value=SimpleNamespace(
        status="processing", conversation=conversation, assistant_response=None,
    )))
    monkeypatch.setattr(Repository, "failed_telegram_update_ids", AsyncMock(return_value=[9201]))
    monkeypatch.setattr(Repository, "save_assistant_message", AsyncMock())
    update, message = _text_update("or batao kya hal chal", update_id=9202)

    await handle_text_message(update, _handler_context(agent))

    assert all(m.id != "telegram-update-9201" for m in state.values["messages"])
    assert sum(getattr(m, "id", None) == "telegram-update-9202" for m in state.values["messages"]) == 1
    message.reply_text.assert_awaited_once()


@pytest.mark.asyncio
async def test_failed_model_call_rolls_back_only_the_current_checkpoint_turn(monkeypatch):
    from langchain_core.messages import AIMessage, HumanMessage, RemoveMessage

    conversation = SimpleNamespace(id=uuid4(), thread_id="rollback-current-thread")
    state = SimpleNamespace(values={"messages": [
        HumanMessage(content="Prior request", id="prior-user"),
        AIMessage(content="Prior reply", id="prior-ai"),
    ]})

    class Agent:
        async def aget_state(self, _config):
            return state

        async def aupdate_state(self, _config, update):
            ids = {m.id for m in update["messages"] if isinstance(m, RemoveMessage)}
            state.values["messages"] = [m for m in state.values["messages"] if m.id not in ids]

        async def ainvoke(self, input_value, **kwargs):
            state.values["messages"].extend(input_value["messages"])
            raise RuntimeError("provider response detail must stay hidden")

    agent = Agent()

    @asynccontextmanager
    async def unlocked(self, telegram_user_id):
        yield

    monkeypatch.setattr(Repository, "user_request_lock", unlocked)
    monkeypatch.setattr(Repository, "get_or_create_active_conversation", AsyncMock(return_value=(conversation, False)))
    monkeypatch.setattr(Repository, "save_user_message", AsyncMock(return_value=True))
    monkeypatch.setattr(Repository, "begin_or_resume_telegram_update", AsyncMock(return_value=SimpleNamespace(
        status="processing", conversation=conversation, assistant_response=None,
    )))
    monkeypatch.setattr(Repository, "failed_telegram_update_ids", AsyncMock(return_value=[]))
    failed = AsyncMock()
    monkeypatch.setattr(Repository, "mark_telegram_update_failed", failed)
    update, message = _text_update("long aptitude problem", update_id=9203)

    await handle_text_message(update, _handler_context(agent))

    assert [m.id for m in state.values["messages"]] == ["prior-user", "prior-ai"]
    failed.assert_awaited_once_with(9203)
    assert "provider response detail" not in str(message.reply_text.await_args)
