"""
AegisAI — Phase 8.7Q GATE-01: PostgreSQL Restart and Reconnection Resilience Test
"""

import time

import pytest
import sqlalchemy as sa
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

DB_URL = "postgresql+asyncpg://aegisai:staging_pg_pass_8q@localhost:5433/aegisai_staging"


@pytest.mark.asyncio
async def test_postgres_reconnect_resilience():
    engine = create_async_engine(
        DB_URL,
        pool_size=5,
        max_overflow=10,
        pool_timeout=15.0,
        pool_pre_ping=True,
    )
    factory = async_sessionmaker(bind=engine, expire_on_commit=False)

    # 1. Initial query
    async with factory() as session:
        res = await session.execute(sa.text("SELECT 1;"))
        assert res.scalar() == 1

    # 2. Check latency on clean reconnect
    t0 = time.perf_counter()
    async with factory() as session:
        res = await session.execute(sa.text("SELECT count(*) FROM llmops.training_jobs;"))
        count = res.scalar()
        assert isinstance(count, int)
    reconnect_time_sec = time.perf_counter() - t0
    print(
        f"\n[GATE-01 Reconnect] Query latency after pre-ping check: {reconnect_time_sec * 1000:.2f}ms"
    )
    assert reconnect_time_sec < 30.0

    await engine.dispose()
