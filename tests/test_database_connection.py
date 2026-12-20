from telegram_ai_agent.database import connection


def _capture_engine_args(monkeypatch, url):
    captured = {}

    def fake_create_async_engine(url, **kwargs):
        captured["url"] = url
        captured.update(kwargs)
        return object()

    monkeypatch.setattr(connection, "create_async_engine", fake_create_async_engine)

    connection.create_database_engine(url)
    return captured


def test_asyncpg_engine_uses_supported_bounded_connection_options(monkeypatch):
    captured = _capture_engine_args(monkeypatch, "postgresql+asyncpg://user:pass@localhost/db")

    assert captured["connect_args"] == {"timeout": 10}
    assert captured["pool_timeout"] == 10
    assert "connect_timeout" not in captured["connect_args"]
    assert "command_timeout" not in captured["connect_args"]


def test_psycopg_engine_uses_supported_bounded_connection_options(monkeypatch):
    captured = _capture_engine_args(monkeypatch, "postgresql+psycopg://user:pass@localhost/db")

    assert captured["connect_args"] == {"connect_timeout": 10}
    assert captured["pool_timeout"] == 10
    assert "timeout" not in captured["connect_args"]
    assert "command_timeout" not in captured["connect_args"]
