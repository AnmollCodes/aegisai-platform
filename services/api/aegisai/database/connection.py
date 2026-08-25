"""
AegisAI — Database Connection

Provides:
- Async SQLAlchemy engine with asyncpg driver
- Session factory for dependency injection
- Connection pool with configurable sizing
- Health-check function used by the /ready endpoint
- get_db() FastAPI dependency (yields a session, rolls back on error)

Design notes:
- All DB config comes from Settings — no hardcoded strings
- Pool is sized conservatively; tunable via environment
- The engine is created once and reused (module-level singleton)
- For tests, tests/conftest.py overrides the engine with a test database
"""

from __future__ import annotations

from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from typing import Any

import sqlalchemy as sa
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)

from aegisai.logging import get_logger

logger = get_logger(__name__)

# Module-level singletons — initialized once on first call to init_db()
_engine: AsyncEngine | None = None
_async_session_factory: async_sessionmaker[AsyncSession] | None = None


def init_db(database_url: str, **engine_kwargs: Any) -> AsyncEngine:
    """Initialize the database engine and session factory.

    Call once at application startup (in lifespan).
    Subsequent calls return the already-initialized engine.

    Args:
        database_url: asyncpg-compatible PostgreSQL URL.
        **engine_kwargs: Overrides for SQLAlchemy engine parameters.

    Returns:
        The initialized AsyncEngine.
    """
    global _engine, _async_session_factory  # noqa: PLW0603

    if _engine is not None:
        return _engine

    # Merge caller kwargs with safe defaults
    kwargs: dict[str, Any] = {
        "pool_size": 5,
        "max_overflow": 10,
        "pool_timeout": 30,
        "pool_recycle": 1800,
        "pool_pre_ping": True,  # Verify connections before returning from pool
        "echo": False,  # Don't log every SQL statement by default
    }
    kwargs.update(engine_kwargs)

    _engine = create_async_engine(database_url, **kwargs)
    _async_session_factory = async_sessionmaker(
        bind=_engine,
        class_=AsyncSession,
        expire_on_commit=False,  # Don't expire objects after commit (safer for async)
        autocommit=False,
        autoflush=False,
    )

    logger.info("database_initialized", pool_size=kwargs["pool_size"])
    return _engine


def get_engine() -> AsyncEngine:
    """Return the initialized engine. Raises RuntimeError if not initialized."""
    if _engine is None:
        msg = "Database not initialized. Call init_db() first."
        raise RuntimeError(msg)
    return _engine


def get_session_factory() -> async_sessionmaker[AsyncSession]:
    """Return the session factory. Raises RuntimeError if not initialized."""
    if _async_session_factory is None:
        msg = "Database not initialized. Call init_db() first."
        raise RuntimeError(msg)
    return _async_session_factory


async def get_db() -> AsyncGenerator[AsyncSession, None]:
    """FastAPI dependency: yield an async database session.

    Rolls back on exception, always closes the session.

    Usage:
        async def my_route(db: AsyncSession = Depends(get_db)) -> ...:
    """
    factory = get_session_factory()
    async with factory() as session:
        try:
            yield session
            await session.commit()
        except Exception:
            await session.rollback()
            raise


@asynccontextmanager
async def get_db_session() -> AsyncGenerator[AsyncSession, None]:
    """Context manager version for use outside of FastAPI dependency injection."""
    factory = get_session_factory()
    async with factory() as session:
        try:
            yield session
            await session.commit()
        except Exception:
            await session.rollback()
            raise


async def check_database_health() -> dict[str, str]:
    """Execute a trivial query to verify the database connection is alive.

    Used by the /ready endpoint.

    Returns:
        Dict with "status" key: "ok" or "error", plus optional "detail".

    Raises:
        Never — returns error dict instead of raising, so /ready can report
        partial dependency health.
    """
    try:
        engine = get_engine()
        async with engine.connect() as conn:
            result = await conn.execute(sa.text("SELECT 1"))
            row = result.scalar()
            if row != 1:
                return {"status": "error", "detail": "Unexpected result from SELECT 1"}
        return {"status": "ok"}
    except RuntimeError as exc:
        return {"status": "error", "detail": str(exc)}
    except Exception as exc:
        logger.error("database_health_check_failed", error=str(exc))
        return {"status": "error", "detail": "Database connection failed"}


async def close_db() -> None:
    """Dispose the engine connection pool.

    Call on application shutdown (in lifespan finally block).
    """
    global _engine, _async_session_factory  # noqa: PLW0603

    if _engine is not None:
        await _engine.dispose()
        logger.info("database_connections_closed")
        _engine = None
        _async_session_factory = None
