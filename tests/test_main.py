import asyncio

import uvicorn


def test_uvicorn_uses_selector_loop_required_by_async_postgres_saver():
    config = uvicorn.Config(
        "telegram_ai_agent.webhook:create_app",
        loop="telegram_ai_agent.main:psycopg_loop_factory",
    )
    factory = config.get_loop_factory()
    loop = factory()
    try:
        assert isinstance(loop, asyncio.SelectorEventLoop)
    finally:
        loop.close()
