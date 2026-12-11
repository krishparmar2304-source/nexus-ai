"""Database engine creation and health check."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from sqlalchemy import Engine, create_engine, event, make_url, text

from config.settings import settings
from config.sources import SOURCES


def make_engine(url: str, schema: str | None = None) -> Engine:
    """Create an engine. SQLite needs foreign keys switched on per connection.

    ``schema`` (PostgreSQL only) keeps a dataset's tables in a schema of their own.
    """
    engine = create_engine(url, pool_pre_ping=True)
    if engine.dialect.name == "sqlite":

        @event.listens_for(engine, "connect")
        def _enable_foreign_keys(dbapi_connection, _record):
            dbapi_connection.execute("PRAGMA foreign_keys=ON")

    elif schema:

        @event.listens_for(engine, "connect")
        def _use_schema(dbapi_connection, _record):
            with dbapi_connection.cursor() as cursor:
                cursor.execute(f'CREATE SCHEMA IF NOT EXISTS "{schema}"')
                cursor.execute(f'SET search_path TO "{schema}"')
            dbapi_connection.commit()

    return engine


def source_url(key: str, base: str) -> str:
    """The database of a data source. The synthetic demo data keeps the configured one."""
    url = make_url(base)
    if key == "synthetic" or url.get_backend_name() != "sqlite" or not url.database:
        return base
    path = Path(url.database)
    return f"sqlite:///{path.with_name(f'{path.stem}_{key}{path.suffix}').as_posix()}"


@lru_cache(maxsize=None)
def get_engine(source: str = "synthetic") -> Engine:
    """The shared engine of a data source. Every source has its own database (or schema)."""
    if source not in SOURCES:
        raise KeyError(f"Unknown data source: {source}")
    return make_engine(source_url(source, settings.database_url),
                       None if source == "synthetic" else f"nexus_{source}")


def check_connection(engine: Engine) -> tuple[bool, str]:
    """Return (ok, message). The message never contains the password."""
    try:
        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))
        return True, f"Connected to {engine.dialect.name}"
    except Exception as exc:  # any driver error means "not connected"
        return False, f"Cannot reach {engine.dialect.name}: {type(exc).__name__}"
