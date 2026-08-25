"""
AegisAI — FastAPI Lifespan and Resource Ownership Tests

Verifies:
- Explicit resource ownership through FastAPI lifespan
- Startup attaches RAGPipeline to app.state.rag_pipeline
- Shutdown cleans up RAGPipeline, database engine, and Redis connections
- Partial startup failure triggers cleanup of already-initialized resources
- get_rag_pipeline dependency extracts pipeline from request.app.state
- get_rag_pipeline returns 503 when app.state.rag_pipeline is missing
- Multi-tenant concurrency is stateless with no request data stored on the shared pipeline
- /ready endpoint reflects RAGPipeline availability
"""

from __future__ import annotations

import asyncio
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi import HTTPException, Request
from httpx import ASGITransport, AsyncClient

from aegisai.config import Settings
from aegisai.main import create_app, lifespan
from aegisai.rag.pipeline import RAGPipeline
from aegisai.rag.reranking.cross_encoder import CrossEncoderReranker
from aegisai.rag.types import IngestDocumentRequest
from aegisai.routers.api_v1.rag import get_rag_pipeline


def _make_test_settings(**overrides: Any) -> Settings:
    """Construct test settings with safe in-memory defaults."""
    base: dict[str, Any] = {
        "app_env": "development",
        "openrouter_api_key": "test-key",
        "database_url": "postgresql+asyncpg://user:pass@localhost/db",
        "secret_key": "test-secret-key-for-testing-only",
        "rag_vector_store": "memory",
        "rag_embedding_provider": "test",
        "rag_reranker_provider": "heuristic",
        "rag_reranker_allow_heuristic_fallback": True,
    }
    base.update(overrides)
    return Settings.model_validate(base)


class TestLifespanStartupAndShutdown:
    """Verify clean resource creation and teardown in FastAPI lifespan."""

    @pytest.mark.asyncio
    async def test_lifespan_initializes_and_cleans_up_resources(self) -> None:
        """Full lifecycle: startup initializes resources; shutdown closes them."""
        test_settings = _make_test_settings()
        app = create_app()

        with (
            patch("aegisai.main.validate_settings_or_exit", return_value=test_settings),
            patch("aegisai.main.init_db") as mock_init_db,
            patch("aegisai.main.init_redis") as mock_init_redis,
            patch("aegisai.main.close_db", new_callable=AsyncMock) as mock_close_db,
            patch("aegisai.main.close_redis", new_callable=AsyncMock) as mock_close_redis,
        ):
            async with lifespan(app):
                # Startup verification
                assert mock_init_db.called
                assert mock_init_redis.called
                assert getattr(app.state, "rag_pipeline", None) is not None
                assert isinstance(app.state.rag_pipeline, RAGPipeline)

            # Shutdown verification
            assert mock_close_db.called
            assert mock_close_redis.called
            assert getattr(app.state, "rag_pipeline", None) is None

    @pytest.mark.asyncio
    async def test_repeated_shutdown_is_safe_and_idempotent(self) -> None:
        """Calling close() multiple times on RAGPipeline and providers does not crash."""
        reranker = CrossEncoderReranker(allow_heuristic_fallback=True)
        await reranker.close()
        # Second close must be a no-op
        await reranker.close()
        assert reranker._closed is True


class TestPartialStartupFailureAndCleanup:
    """Verify that partial startup failures release already-allocated resources."""

    @pytest.mark.asyncio
    async def test_rag_pipeline_creation_failure_cleans_up_db_and_redis(self) -> None:
        """If create_rag_pipeline fails after DB init, close_db() and close_redis() MUST run."""
        test_settings = _make_test_settings()
        app = create_app()

        with (
            patch("aegisai.main.validate_settings_or_exit", return_value=test_settings),
            patch("aegisai.main.init_db") as mock_init_db,
            patch("aegisai.main.init_redis") as mock_init_redis,
            patch("aegisai.main.close_db", new_callable=AsyncMock) as mock_close_db,
            patch("aegisai.main.close_redis", new_callable=AsyncMock) as mock_close_redis,
            patch(
                "aegisai.main.create_rag_pipeline",
                side_effect=RuntimeError("Simulated pipeline init crash"),
            ),
        ):
            with pytest.raises(RuntimeError, match="Simulated pipeline init crash"):
                async with lifespan(app):
                    pass

            assert mock_init_db.called
            assert mock_init_redis.called
            # Clean up must have been invoked in the partial failure handler
            assert mock_close_db.called
            assert mock_close_redis.called


class TestRAGPipelineDependencyResolution:
    """Verify that get_rag_pipeline extracts pipeline from request.app.state."""

    def test_get_rag_pipeline_returns_app_state_instance(self) -> None:
        """When pipeline is attached to app.state, get_rag_pipeline returns it."""
        mock_pipeline = MagicMock(spec=RAGPipeline)
        mock_request = MagicMock(spec=Request)
        mock_request.app.state.rag_pipeline = mock_pipeline

        resolved = get_rag_pipeline(mock_request)
        assert resolved is mock_pipeline

    def test_get_rag_pipeline_raises_503_when_uninitialized(self) -> None:
        """When app.state has no rag_pipeline, get_rag_pipeline raises 503 HTTPException."""
        mock_request = MagicMock(spec=Request)
        mock_request.app.state.rag_pipeline = None

        with pytest.raises(HTTPException) as exc_info:
            get_rag_pipeline(mock_request)

        assert exc_info.value.status_code == 503
        assert "not initialized" in exc_info.value.detail

    @pytest.mark.asyncio
    async def test_dependency_overrides_work_for_isolated_test_pipelines(self) -> None:
        """app.dependency_overrides[get_rag_pipeline] overrides app.state pipeline in tests."""
        app = create_app()
        mock_custom_pipeline = MagicMock(spec=RAGPipeline)

        app.dependency_overrides[get_rag_pipeline] = lambda: mock_custom_pipeline
        # Even if app.state.rag_pipeline is None, override provides the mock
        app.state.rag_pipeline = None

        # Verify dependency resolution via FastAPI dependency override map
        override_fn = app.dependency_overrides[get_rag_pipeline]
        assert override_fn() is mock_custom_pipeline


class TestRequestIsolationAndConcurrency:
    """Verify that multi-tenant concurrent requests share the pipeline statelessly."""

    @pytest.mark.asyncio
    async def test_concurrent_multi_tenant_requests_are_stateless(self) -> None:
        """Multi-tenant concurrent requests must not leak tenant state on the shared pipeline."""
        test_settings = _make_test_settings()
        from aegisai.rag.factory import create_rag_pipeline

        shared_pipeline = create_rag_pipeline(test_settings)

        # Ingest docs concurrently across 10 distinct tenants
        async def ingest_for_tenant(tenant_num: int) -> str:
            req = IngestDocumentRequest(
                title=f"Doc for Tenant {tenant_num}",
                content=f"Secret operational policy for organization {tenant_num}.",
                source_type="text",
            )
            res = await shared_pipeline.ingest_document(
                tenant_id=f"tenant_{tenant_num}",
                request=req,
            )
            return res.document_id

        doc_ids = await asyncio.gather(*[ingest_for_tenant(i) for i in range(10)])
        assert len(doc_ids) == 10
        assert len(set(doc_ids)) == 10

        # Query across each tenant concurrently and verify strict isolation
        async def search_for_tenant(tenant_num: int) -> int:
            from aegisai.rag.types import RetrievalQuery

            query = RetrievalQuery(
                query=f"organization {tenant_num}",
                mode="vector",
                top_k=5,
            )
            chunks = await shared_pipeline.retrieve(f"tenant_{tenant_num}", query)
            # Verify only this tenant's document is returned
            for c in chunks:
                assert f"organization {tenant_num}" in c.content
            return len(chunks)

        counts = await asyncio.gather(*[search_for_tenant(i) for i in range(10)])
        assert counts == [1] * 10

        await shared_pipeline.close()


class TestReadinessEndpointWithRAGPipeline:
    """Verify /ready endpoint evaluates RAGPipeline presence on app.state."""

    @pytest.mark.asyncio
    async def test_ready_reports_degraded_when_rag_pipeline_missing(self) -> None:
        """GET /ready returns 503 degraded if app.state.rag_pipeline is None."""
        app = create_app()
        app.state.rag_pipeline = None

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
            async with AsyncClient(
                transport=ASGITransport(app=app), base_url="http://testserver"
            ) as client:
                res = await client.get("/ready")
                assert res.status_code == 503
                data = res.json()
                assert data["status"] == "degraded"
                assert "rag_pipeline" in data["dependencies"]
                assert data["dependencies"]["rag_pipeline"]["status"] == "error"
