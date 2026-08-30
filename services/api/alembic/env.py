"""
Alembic environment configuration for AegisAI.

Key behaviors:
- Database URL is ALWAYS read from the DATABASE_URL environment variable.
  Never hardcoded — never in alembic.ini.
- Runs in async mode (asyncpg driver).
- Models are imported so Alembic can detect schema changes (autogenerate).
- Converts asyncpg URL to psycopg2-compatible URL for the sync Alembic runner,
  then wraps it in an async runner for migration execution.
"""

from __future__ import annotations

import asyncio
import os
from logging.config import fileConfig

from sqlalchemy import pool
from sqlalchemy.engine import Connection
from sqlalchemy.ext.asyncio import async_engine_from_config

from alembic import context

# ─── Alembic Config ───────────────────────────────────────────────────────────
config = context.config

# Set up Python logging from alembic.ini
if config.config_file_name is not None:
    fileConfig(config.config_file_name)

# ─── Import models for autogenerate ──────────────────────────────────────────
# All models must be imported here so Alembic sees the metadata
from aegisai.database.models import Base  # noqa: E402

target_metadata = Base.metadata


# ─── Database URL ─────────────────────────────────────────────────────────────


def get_database_url() -> str:
    """Get the database URL from environment, never from alembic.ini."""
    url = os.environ.get("DATABASE_URL")
    if not url:
        # Try loading from .env file directly for CLI convenience
        try:
            from dotenv import load_dotenv

            load_dotenv()
            url = os.environ.get("DATABASE_URL")
        except ImportError:
            pass

    if not url:
        msg = (
            "DATABASE_URL environment variable is not set.\n"
            "Set it in your .env file or environment before running Alembic."
        )
        raise RuntimeError(msg)

    return url


def make_sync_url(url: str) -> str:
    """Convert asyncpg URL to sync URL for Alembic's connection."""
    # Alembic itself uses a sync connection; we wrap it in async_engine_from_config
    # but still need the +asyncpg scheme
    if url.startswith("postgresql://") and "+asyncpg" not in url:
        url = url.replace("postgresql://", "postgresql+asyncpg://", 1)
    return url


# ─── Offline mode (generate SQL without connecting) ──────────────────────────


def run_migrations_offline() -> None:
    """Run migrations in 'offline' mode.

    Generates SQL statements without a live DB connection.
    Useful for reviewing migrations before applying.
    """
    url = get_database_url()
    context.configure(
        url=url,
        target_metadata=target_metadata,
        literal_binds=True,
        dialect_opts={"paramstyle": "named"},
        compare_type=True,
        compare_server_default=True,
    )
    with context.begin_transaction():
        context.run_migrations()


# ─── Online mode (async) ──────────────────────────────────────────────────────


def do_run_migrations(connection: Connection) -> None:
    """Execute migrations using the provided sync connection."""
    context.configure(
        connection=connection,
        target_metadata=target_metadata,
        compare_type=True,
        compare_server_default=True,
    )
    with context.begin_transaction():
        import sqlalchemy as sa

        connection.execute(
            sa.text(
                "ALTER TABLE IF EXISTS alembic_version ALTER COLUMN version_num TYPE VARCHAR(128);"
            )
        )
        context.run_migrations()


async def run_async_migrations() -> None:
    """Create async engine and run migrations."""
    url = get_database_url()
    url = make_sync_url(url)

    configuration = config.get_section(config.config_ini_section, {})
    configuration["sqlalchemy.url"] = url

    connectable = async_engine_from_config(
        configuration,
        prefix="sqlalchemy.",
        poolclass=pool.NullPool,  # No pooling for migrations
    )

    async with connectable.connect() as connection:
        await connection.run_sync(do_run_migrations)

    await connectable.dispose()


def run_migrations_online() -> None:
    """Run migrations in 'online' mode (async)."""
    asyncio.run(run_async_migrations())


# ─── Entry point ──────────────────────────────────────────────────────────────

if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()
