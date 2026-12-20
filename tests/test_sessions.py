import os

import pytest
from langchain_core.messages import HumanMessage
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from langgraph.graph import END, START, MessagesState, StateGraph

from tests.conftest import psycopg_connection_url

TEST_DATABASE_URL = os.getenv("TEST_DATABASE_URL")
pytestmark = pytest.mark.skipif(not TEST_DATABASE_URL, reason="Set TEST_DATABASE_URL to run PostgreSQL integration tests")


@pytest.mark.asyncio
async def test_checkpoint_survives_reopening_checkpointer():
    thread_id = "restart-test-" + os.urandom(8).hex()

    async def echo(state: MessagesState):
        return {"messages": [HumanMessage(content="remembered checkpoint turn")]}

    builder = StateGraph(MessagesState)
    builder.add_node("echo", echo)
    builder.add_edge(START, "echo")
    builder.add_edge("echo", END)
    checkpointer_url = psycopg_connection_url(TEST_DATABASE_URL)
    async with AsyncPostgresSaver.from_conn_string(checkpointer_url) as first_saver:
        await first_saver.setup()
        first_graph = builder.compile(checkpointer=first_saver)
        await first_graph.ainvoke({"messages": [HumanMessage(content="first turn")]}, config={"configurable": {"thread_id": thread_id}})

    async with AsyncPostgresSaver.from_conn_string(checkpointer_url) as reopened_saver:
        second_graph = builder.compile(checkpointer=reopened_saver)
        state = await second_graph.aget_state({"configurable": {"thread_id": thread_id}})
    assert any(message.content == "remembered checkpoint turn" for message in state.values["messages"])
