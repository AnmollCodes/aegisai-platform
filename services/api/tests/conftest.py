"""
AegisAI Test Suite — conftest.py

Provides shared fixtures for all tests:
- settings_override: Pydantic settings with test values
- test_app: FastAPI application configured for testing
- client: httpx AsyncClient pointed at the test app
- env vars set before any import that reads them

Design:
- Tests do NOT require a live database or Redis by default (unit tests)
- Integration tests marked with @pytest.mark.integration require live deps
- The test app uses the same create_app() factory as production
"""

from __future__ import annotations

import os
from collections.abc import AsyncGenerator
from typing import Any
from unittest.mock import AsyncMock, patch

import pytest
import pytest_asyncio
from httpx import ASGITransport, AsyncClient

# ─── Set test environment BEFORE importing app modules ───────────────────────
# This ensures config is loaded with test values, not prod values.
TEST_ENV_VARS: dict[str, str] = {
    "APP_ENV": "development",
    "LOG_LEVEL": "DEBUG",
    "OPENROUTER_API_KEY": "test-key-not-real",
    "DATABASE_URL": "postgresql+asyncpg://aegisai:aegisai_dev@localhost:5432/aegisai_test",
    "REDIS_URL": "redis://localhost:6379/1",  # DB 1 = test DB (different from dev DB 0)
    "SECRET_KEY": "test-secret-key-for-testing-only-not-for-production",
    "ALLOWED_ORIGINS": "http://localhost:3000",
    "PRIMARY_MODEL": "meta-llama/llama-3.1-8b-instruct:free",
    "FALLBACK_MODEL": "mistralai/mistral-7b-instruct:free",
    # Explicitly configure offline-safe AI providers for unit tests.
    # Tests that require real models must be gated behind AEGIS_MODEL_SMOKE_TEST=1.
    "RAG_RERANKER_PROVIDER": "heuristic",
    "RAG_RERANKER_ALLOW_HEURISTIC_FALLBACK": "true",
    "RAG_EMBEDDING_PROVIDER": "test",
    "RAG_VECTOR_STORE": "memory",
    # Enforce strict E:\AegisAI cache routing
    "HF_HOME": r"E:\AegisAI\.cache\huggingface",
    "SENTENCE_TRANSFORMERS_HOME": r"E:\AegisAI\.cache\huggingface",
    "TRANSFORMERS_CACHE": r"E:\AegisAI\.cache\huggingface",
    "TORCH_HOME": r"E:\AegisAI\.cache\torch",
    "TMP": r"E:\AegisAI\.cache\tmp",
    "TEMP": r"E:\AegisAI\.cache\tmp",
}


for key, value in TEST_ENV_VARS.items():
    os.environ[key] = value


# ─── Fixtures ─────────────────────────────────────────────────────────────────


@pytest.fixture(autouse=True)
def clear_settings_cache() -> Any:
    """Clear the settings LRU cache and restore test env before each test."""
    for key, value in TEST_ENV_VARS.items():
        os.environ[key] = value
    from aegisai.config import get_settings

    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


@pytest.fixture()
def anyio_backend() -> str:
    """Use asyncio backend for anyio."""
    return "asyncio"


@pytest_asyncio.fixture()
async def test_app_no_deps() -> AsyncGenerator[Any, None]:
    """FastAPI app with database and Redis mocked out.

    Use this for unit tests that don't need real infrastructure.
    """
    from contextlib import asynccontextmanager
    from unittest.mock import patch

    from aegisai.config import validate_settings_or_exit
    from aegisai.main import create_app
    from aegisai.rag.factory import create_rag_pipeline

    async def mock_lifespan(app: Any) -> AsyncGenerator[None, None]:
        yield

    with patch("aegisai.main.lifespan", asynccontextmanager(mock_lifespan)):
        app = create_app()
        settings = validate_settings_or_exit()
        app.state.rag_pipeline = create_rag_pipeline(settings)
        try:
            yield app
        finally:
            if getattr(app.state, "rag_pipeline", None) is not None:
                await app.state.rag_pipeline.close()
                app.state.rag_pipeline = None


@pytest_asyncio.fixture()
async def client_no_deps(test_app_no_deps: Any) -> AsyncGenerator[AsyncClient, None]:
    """httpx AsyncClient for the app with mocked dependencies."""
    async with AsyncClient(
        transport=ASGITransport(app=test_app_no_deps),
        base_url="http://testserver",
    ) as ac:
        yield ac


@pytest_asyncio.fixture()
async def client_with_healthy_deps() -> AsyncGenerator[AsyncClient, None]:
    """httpx AsyncClient where DB and Redis health checks return 'ok'.

    Use this to test the /ready endpoint without real infrastructure.
    """
    with (
        patch(
            "aegisai.routers.health.check_database_health",
            new_callable=AsyncMock,
            return_value={"status": "ok"},
        ),
        patch(
            "aegisai.routers.health.check_redis_health",
            new_callable=AsyncMock,
            return_value={"status": "ok"},
        ),
    ):
        from contextlib import asynccontextmanager

        from aegisai.config import validate_settings_or_exit
        from aegisai.main import create_app
        from aegisai.rag.factory import create_rag_pipeline

        async def mock_lifespan(app: Any) -> AsyncGenerator[None, None]:
            yield

        with patch("aegisai.main.lifespan", asynccontextmanager(mock_lifespan)):
            app = create_app()
            settings = validate_settings_or_exit()
            app.state.rag_pipeline = create_rag_pipeline(settings)
            try:
                async with AsyncClient(
                    transport=ASGITransport(app=app),
                    base_url="http://testserver",
                ) as ac:
                    yield ac
            finally:
                if getattr(app.state, "rag_pipeline", None) is not None:
                    await app.state.rag_pipeline.close()
                    app.state.rag_pipeline = None


@pytest_asyncio.fixture()
async def client_with_degraded_db() -> AsyncGenerator[AsyncClient, None]:
    """httpx AsyncClient where DB health check returns error (Redis OK)."""
    with (
        patch(
            "aegisai.routers.health.check_database_health",
            new_callable=AsyncMock,
            return_value={"status": "error", "detail": "Connection refused"},
        ),
        patch(
            "aegisai.routers.health.check_redis_health",
            new_callable=AsyncMock,
            return_value={"status": "ok"},
        ),
    ):
        from contextlib import asynccontextmanager

        from aegisai.config import validate_settings_or_exit
        from aegisai.main import create_app
        from aegisai.rag.factory import create_rag_pipeline

        async def mock_lifespan(app: Any) -> AsyncGenerator[None, None]:
            yield

        with patch("aegisai.main.lifespan", asynccontextmanager(mock_lifespan)):
            app = create_app()
            settings = validate_settings_or_exit()
            app.state.rag_pipeline = create_rag_pipeline(settings)
            try:
                async with AsyncClient(
                    transport=ASGITransport(app=app),
                    base_url="http://testserver",
                ) as ac:
                    yield ac
            finally:
                if getattr(app.state, "rag_pipeline", None) is not None:
                    await app.state.rag_pipeline.close()
                    app.state.rag_pipeline = None
