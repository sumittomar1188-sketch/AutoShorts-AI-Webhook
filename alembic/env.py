import asyncio
import os
from logging.config import fileConfig

from alembic import context
from sqlalchemy import pool
from sqlalchemy.engine import make_url
from sqlalchemy.ext.asyncio import async_engine_from_config

from telegram_ai_agent.database.models import Base

config = context.config
if config.config_file_name is not None:
    fileConfig(config.config_file_name)
database_url = os.environ.get("DATABASE_URL")
if not database_url:
    from dotenv import dotenv_values

    database_url = dotenv_values(".env").get("DATABASE_URL")
if not database_url:
    raise RuntimeError("Set DATABASE_URL in .env or the environment before running Alembic")
if database_url.startswith("postgres://"):
    database_url = "postgresql+asyncpg://" + database_url[len("postgres://") :]
elif database_url.startswith("postgresql://"):
    database_url = "postgresql+asyncpg://" + database_url[len("postgresql://") :]
parsed_database_url = make_url(database_url)
database_query_keys = {str(key).lower() for key in parsed_database_url.query}
if database_query_keys.intersection({"database", "dbname", "service", "servicefile"}):
    raise RuntimeError("DATABASE_URL must not contain database override or service parameters")
if not context.is_offline_mode() and parsed_database_url.database == "telegram_ai_agent_test":
    raise RuntimeError("Refusing application migrations against the dedicated test database")
config.set_main_option("sqlalchemy.url", database_url.replace("%", "%%"))
target_metadata = Base.metadata


def run_migrations_offline() -> None:
    context.configure(url=config.get_main_option("sqlalchemy.url"), target_metadata=target_metadata,
                      literal_binds=True, dialect_opts={"paramstyle": "named"}, compare_type=True)
    with context.begin_transaction():
        context.run_migrations()


def do_run_migrations(connection) -> None:
    context.configure(connection=connection, target_metadata=target_metadata, compare_type=True)
    with context.begin_transaction():
        context.run_migrations()


async def run_migrations_online() -> None:
    connectable = async_engine_from_config(
        config.get_section(config.config_ini_section, {}), prefix="sqlalchemy.", poolclass=pool.NullPool
    )
    async with connectable.connect() as connection:
        await connection.run_sync(do_run_migrations)
    await connectable.dispose()


if context.is_offline_mode():
    run_migrations_offline()
else:
    asyncio.run(run_migrations_online())
