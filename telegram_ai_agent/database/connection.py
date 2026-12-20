from sqlalchemy.ext.asyncio import AsyncEngine, async_sessionmaker, create_async_engine
from sqlalchemy.engine import make_url


def create_database_engine(database_url: str) -> AsyncEngine:
    # The application URL is normally asyncpg, while a few maintenance/test
    # paths use psycopg. Their connection timeout keyword names differ.
    driver = make_url(database_url).drivername.rsplit("+", 1)[-1]
    if driver == "asyncpg":
        connect_args = {"timeout": 10}
    elif driver in {"psycopg", "psycopg2"}:
        connect_args = {"connect_timeout": 10}
    else:
        connect_args = {}
    return create_async_engine(
        database_url,
        pool_pre_ping=True,
        pool_size=20,
        max_overflow=20,
        pool_timeout=10,
        connect_args=connect_args,
    )


def create_session_factory(engine: AsyncEngine) -> async_sessionmaker:
    return async_sessionmaker(engine, expire_on_commit=False)
