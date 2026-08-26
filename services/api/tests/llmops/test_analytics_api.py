"""
AegisAI — LLMOps Phase 7.5 Operational Read API Integration Test Suite

Tests all authenticated read endpoints across security, validation, scoping, and data integrity:
- Endpoint availability: health, summary, cost, latency, reliability, providers, models, tools, RAG
- Authentication enforcement (missing token -> 401)
- Authorization and role gating (tenant user requesting global scope -> 403)
- Tenant spoofing protection (Tenant A user attempting to query Tenant B -> 403)
- Query validation (start_time >= end_time -> 400)
- Max window protection (>90 days -> 400)
- No-data window semantics (sample_count = 0, is_percentile_sample_valid = false)
- Platform admin global querying
- Secret audit on serialized responses
"""

from __future__ import annotations

import os
import uuid
from collections.abc import AsyncGenerator
from datetime import UTC, datetime, timedelta

import pytest
import pytest_asyncio
import sqlalchemy as sa
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from aegisai.auth.dependencies import get_current_identity
from aegisai.auth.identity import AuthenticatedIdentity
from aegisai.config import get_settings
from aegisai.database.connection import get_db
from aegisai.database.models import (
    Base,
    LLMOpsSpanModel,
    Tenant,
)
from aegisai.llmops.analytics.service import LLMOpsAnalyticsService
from aegisai.main import create_app


@pytest.mark.integration
class TestLLMOpsAnalyticsAPIIntegration:
    """Integration test suite for Phase 7.5 LLMOps Read APIs."""

    @pytest_asyncio.fixture
    async def db_session_factory(self) -> async_sessionmaker[AsyncSession]:
        if os.environ.get("AEGIS_INTEGRATION_TESTS") != "1":
            pytest.skip("AEGIS_INTEGRATION_TESTS=1 not set. Skipping live DB tests.")

        test_db_url = "postgresql+asyncpg://aegisai:aegisai_dev@localhost:5432/aegisai_test"
        engine = create_async_engine(test_db_url, echo=False)
        session_factory = async_sessionmaker(bind=engine, expire_on_commit=False)

        async with engine.begin() as conn:
            await conn.execute(sa.text("CREATE SCHEMA IF NOT EXISTS llmops;"))
            await conn.execute(sa.text("DROP TABLE IF EXISTS llmops.rollups CASCADE;"))
            await conn.run_sync(Base.metadata.create_all)

        yield session_factory
        await engine.dispose()

    @pytest_asyncio.fixture
    async def populated_data(
        self,
        db_session_factory: async_sessionmaker[AsyncSession],
    ) -> dict[str, str]:
        """Populate test spans and rollups for Tenant A and Tenant B."""
        base_time = datetime(2026, 8, 27, 8, 0, 0, tzinfo=UTC)
        window_end = base_time + timedelta(hours=2)

        t_a = str(uuid.uuid4())
        t_b = str(uuid.uuid4())

        service = LLMOpsAnalyticsService()

        async with db_session_factory() as session, session.begin():
            await session.execute(
                sa.delete(LLMOpsSpanModel).where(
                    LLMOpsSpanModel.start_time >= base_time,
                    LLMOpsSpanModel.start_time < window_end + timedelta(hours=1),
                )
            )
            session.add(
                Tenant(
                    id=uuid.UUID(t_a),
                    name="Tenant Alpha",
                    slug=f"alpha-{uuid.uuid4().hex[:4]}",
                )
            )
            session.add(
                Tenant(
                    id=uuid.UUID(t_b),
                    name="Tenant Beta",
                    slug=f"beta-{uuid.uuid4().hex[:4]}",
                )
            )
            await session.flush()

            # 35 spans for Tenant A (sufficient for N >= 30 percentiles)
            spans_a: list[LLMOpsSpanModel] = [
                LLMOpsSpanModel(
                    span_id=uuid.uuid4(),
                    trace_id=f"ta_tr_{i}",
                    request_id=f"ta_req_{i}",
                    start_time=base_time + timedelta(minutes=i * 2),
                    end_time=base_time + timedelta(minutes=i * 2, milliseconds=100 + i),
                    duration_ms=100 + i,
                    span_name="gen_span",
                    span_type="llm_generation" if (i % 2 == 0) else "tool_execution",
                    tenant_id=uuid.UUID(t_a),
                    status="ok" if (i % 10 != 0) else "error",
                    error_code="PROVIDER_429_RATE_LIMIT" if (i % 10 == 0) else None,
                    provider="openrouter",
                    requested_model="nvidia/nemotron-3.5-lightning:free",
                    actual_model="nvidia/nemotron-3.5-lightning",
                    fallback_used=(i % 15 == 0),
                    prompt_tokens=100,
                    completion_tokens=50,
                    total_tokens=150,
                    cost_usd=0.002,
                    attributes={"tool_name": "search_docs" if (i % 2 != 0) else None},
                )
                for i in range(35)
            ]

            # 10 spans for Tenant B ($5.00 total, N < 30)
            spans_b: list[LLMOpsSpanModel] = [
                LLMOpsSpanModel(
                    span_id=uuid.uuid4(),
                    trace_id=f"tb_tr_{i}",
                    request_id=f"tb_req_{i}",
                    start_time=base_time + timedelta(minutes=i * 3),
                    end_time=base_time + timedelta(minutes=i * 3, milliseconds=200),
                    duration_ms=200,
                    span_name="gen_span_b",
                    span_type="llm_generation",
                    tenant_id=uuid.UUID(t_b),
                    status="ok",
                    provider="azure",
                    requested_model="gpt-4o",
                    actual_model=None,
                    prompt_tokens=200,
                    completion_tokens=100,
                    total_tokens=300,
                    cost_usd=0.50,
                )
                for i in range(10)
            ]

            session.add_all(spans_a + spans_b)

        # Compute rollups for Tenant A and Tenant B
        async with db_session_factory() as session, session.begin():
            await service.compute_and_store_rollups(
                session=session,
                window_start=base_time,
                window_end=base_time + timedelta(hours=1),
                tenant_id=t_a,
            )
            await service.compute_and_store_rollups(
                session=session,
                window_start=base_time + timedelta(hours=1),
                window_end=window_end,
                tenant_id=t_a,
            )
            await service.compute_and_store_rollups(
                session=session,
                window_start=base_time,
                window_end=window_end,
                tenant_id=t_b,
            )
            # Compute global system-wide rollups (hourly)
            await service.compute_and_store_rollups(
                session=session,
                window_start=base_time,
                window_end=base_time + timedelta(hours=1),
                tenant_id=None,
            )
            await service.compute_and_store_rollups(
                session=session,
                window_start=base_time + timedelta(hours=1),
                window_end=window_end,
                tenant_id=None,
            )

        return {
            "tenant_a": t_a,
            "tenant_b": t_b,
            "start_time": base_time.isoformat(),
            "end_time": window_end.isoformat(),
        }

    def _create_mock_identity(
        self,
        tenant_id: str,
        role: str = "member",
        user_id: str = "user-123",
    ) -> AuthenticatedIdentity:
        return AuthenticatedIdentity(
            tenant_id=tenant_id,
            user_id=user_id,
            roles=[role],
            issuer="https://auth.aegisai.internal",
            subject=user_id,
            claims={"role": role},
        )

    def _create_test_app(
        self,
        db_session_factory: async_sessionmaker[AsyncSession],
    ) -> FastAPI:
        """Create FastAPI test app with overridden db dependency."""
        app = create_app()

        async def _override_get_db() -> AsyncGenerator[AsyncSession, None]:
            async with db_session_factory() as session:
                yield session

        app.dependency_overrides[get_db] = _override_get_db
        return app

    @pytest.mark.asyncio
    async def test_health_endpoint(
        self,
        db_session_factory: async_sessionmaker[AsyncSession],
    ) -> None:
        """GET /api/v1/llmops/health returns 200 OK without authentication."""
        app = self._create_test_app(db_session_factory)
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            resp = await client.get("/api/v1/llmops/health")
            assert resp.status_code == 200
            data = resp.json()
            assert data["status"] == "healthy"
            assert data["service"] == "llmops_analytics"
            assert "timestamp" in data

    @pytest.mark.asyncio
    async def test_unauthenticated_request_rejected(
        self,
        db_session_factory: async_sessionmaker[AsyncSession],
        populated_data: dict[str, str],
    ) -> None:
        """Requests without Authorization headers are rejected with 401 in production mode."""
        app = self._create_test_app(db_session_factory)

        prod_settings = get_settings().model_copy(
            update={"app_env": "production", "auth_allow_dev_headers": False}
        )
        app.dependency_overrides[get_settings] = lambda: prod_settings

        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            st = populated_data["start_time"]
            et = populated_data["end_time"]
            resp = await client.get(
                "/api/v1/llmops/cost",
                params={"start_time": st, "end_time": et},
            )
            assert resp.status_code == 401

    @pytest.mark.asyncio
    async def test_cost_summary_tenant_isolation(
        self,
        db_session_factory: async_sessionmaker[AsyncSession],
        populated_data: dict[str, str],
    ) -> None:
        """GET /api/v1/llmops/cost returns strictly tenant-scoped metrics."""
        app = self._create_test_app(db_session_factory)
        t_a = populated_data["tenant_a"]
        t_b = populated_data["tenant_b"]
        st = populated_data["start_time"]
        et = populated_data["end_time"]

        identity_a = self._create_mock_identity(tenant_id=t_a, role="member")
        identity_b = self._create_mock_identity(tenant_id=t_b, role="member")

        # Query as Tenant A
        app.dependency_overrides[get_current_identity] = lambda: identity_a
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            resp_a = await client.get(
                "/api/v1/llmops/cost",
                params={"start_time": st, "end_time": et},
            )
            assert resp_a.status_code == 200
            data_a = resp_a.json()
            assert data_a["tenant_id"] == t_a
            assert data_a["sample_count"] == 35
            assert pytest.approx(data_a["known_cost_usd"], 0.001) == 35 * 0.002
            assert data_a["total_tokens"] == 35 * 150

        # Query as Tenant B
        app.dependency_overrides[get_current_identity] = lambda: identity_b
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            resp_b = await client.get(
                "/api/v1/llmops/cost",
                params={"start_time": st, "end_time": et},
            )
            assert resp_b.status_code == 200
            data_b = resp_b.json()
            assert data_b["tenant_id"] == t_b
            assert data_b["sample_count"] == 10
            assert pytest.approx(data_b["known_cost_usd"], 0.001) == 5.00
            assert data_b["total_tokens"] == 10 * 300

    @pytest.mark.asyncio
    async def test_tenant_spoofing_forbidden(
        self,
        db_session_factory: async_sessionmaker[AsyncSession],
        populated_data: dict[str, str],
    ) -> None:
        """Tenant A member attempting to query Tenant B receives 403 Forbidden."""
        app = self._create_test_app(db_session_factory)
        t_a = populated_data["tenant_a"]
        t_b = populated_data["tenant_b"]
        st = populated_data["start_time"]
        et = populated_data["end_time"]

        identity_a = self._create_mock_identity(tenant_id=t_a, role="member")
        app.dependency_overrides[get_current_identity] = lambda: identity_a

        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            resp = await client.get(
                "/api/v1/llmops/cost",
                params={"start_time": st, "end_time": et, "tenant_id": t_b},
            )
            assert resp.status_code == 403

    @pytest.mark.asyncio
    async def test_member_requesting_global_scope_forbidden(
        self,
        db_session_factory: async_sessionmaker[AsyncSession],
        populated_data: dict[str, str],
    ) -> None:
        """Tenant member attempting scope=global receives 403 Forbidden."""
        app = self._create_test_app(db_session_factory)
        t_a = populated_data["tenant_a"]
        st = populated_data["start_time"]
        et = populated_data["end_time"]

        identity_a = self._create_mock_identity(tenant_id=t_a, role="member")
        app.dependency_overrides[get_current_identity] = lambda: identity_a

        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            resp = await client.get(
                "/api/v1/llmops/cost",
                params={"start_time": st, "end_time": et, "scope": "global"},
            )
            assert resp.status_code == 403

    @pytest.mark.asyncio
    async def test_latency_summary_and_percentile_guard(
        self,
        db_session_factory: async_sessionmaker[AsyncSession],
        populated_data: dict[str, str],
    ) -> None:
        """GET /api/v1/llmops/latency honors N >= 30 sample size discipline."""
        app = self._create_test_app(db_session_factory)
        t_a = populated_data["tenant_a"]
        t_b = populated_data["tenant_b"]
        st = populated_data["start_time"]
        et = populated_data["end_time"]

        # Tenant A has N=35 >= 30 -> percentiles valid
        identity_a = self._create_mock_identity(tenant_id=t_a, role="member")
        app.dependency_overrides[get_current_identity] = lambda: identity_a

        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            resp_a = await client.get(
                "/api/v1/llmops/latency",
                params={"start_time": st, "end_time": et},
            )
            assert resp_a.status_code == 200
            data_a = resp_a.json()
            assert data_a["sample_count"] == 35
            assert data_a["is_percentile_sample_valid"] is True
            assert data_a["p50_ms"] is not None
            assert data_a["p95_ms"] is not None

        # Tenant B has N=10 < 30 -> percentiles None
        identity_b = self._create_mock_identity(tenant_id=t_b, role="member")
        app.dependency_overrides[get_current_identity] = lambda: identity_b

        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            resp_b = await client.get(
                "/api/v1/llmops/latency",
                params={"start_time": st, "end_time": et},
            )
            assert resp_b.status_code == 200
            data_b = resp_b.json()
            assert data_b["sample_count"] == 10
            assert data_b["is_percentile_sample_valid"] is False
            assert data_b["p50_ms"] is None
            assert data_b["p95_ms"] is None

    @pytest.mark.asyncio
    async def test_reliability_summary(
        self,
        db_session_factory: async_sessionmaker[AsyncSession],
        populated_data: dict[str, str],
    ) -> None:
        """GET /api/v1/llmops/reliability returns error counts, rate limits, and fallback rates."""
        app = self._create_test_app(db_session_factory)
        t_a = populated_data["tenant_a"]
        st = populated_data["start_time"]
        et = populated_data["end_time"]

        identity_a = self._create_mock_identity(tenant_id=t_a, role="member")
        app.dependency_overrides[get_current_identity] = lambda: identity_a

        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            resp = await client.get(
                "/api/v1/llmops/reliability",
                params={"start_time": st, "end_time": et},
            )
            assert resp.status_code == 200
            data = resp.json()
            assert data["sample_count"] == 35
            assert data["rate_limit_count"] > 0
            assert data["fallback_count"] > 0
            assert data["success_rate"] is not None

    @pytest.mark.asyncio
    async def test_providers_and_models_endpoints(
        self,
        db_session_factory: async_sessionmaker[AsyncSession],
        populated_data: dict[str, str],
    ) -> None:
        """GET /providers and /models return paginated results with model preservation."""
        app = self._create_test_app(db_session_factory)
        t_a = populated_data["tenant_a"]
        st = populated_data["start_time"]
        et = populated_data["end_time"]

        identity_a = self._create_mock_identity(tenant_id=t_a, role="member")
        app.dependency_overrides[get_current_identity] = lambda: identity_a

        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            # Providers
            resp_p = await client.get(
                "/api/v1/llmops/providers",
                params={"start_time": st, "end_time": et},
            )
            assert resp_p.status_code == 200
            prov_data = resp_p.json()
            assert prov_data["total"] > 0
            assert prov_data["items"][0]["provider"] == "openrouter"

            # Models
            resp_m = await client.get(
                "/api/v1/llmops/models",
                params={"start_time": st, "end_time": et},
            )
            assert resp_m.status_code == 200
            mod_data = resp_m.json()
            assert mod_data["total"] > 0
            assert mod_data["items"][0]["requested_model"] == "nvidia/nemotron-3.5-lightning:free"
            assert mod_data["items"][0]["actual_model"] == "nvidia/nemotron-3.5-lightning"

    @pytest.mark.asyncio
    async def test_tools_rag_and_summary_endpoints(
        self,
        db_session_factory: async_sessionmaker[AsyncSession],
        populated_data: dict[str, str],
    ) -> None:
        """GET /api/v1/llmops/tools, /rag, and /summary return typed structures."""
        app = self._create_test_app(db_session_factory)
        t_a = populated_data["tenant_a"]
        st = populated_data["start_time"]
        et = populated_data["end_time"]

        identity_a = self._create_mock_identity(tenant_id=t_a, role="member")
        app.dependency_overrides[get_current_identity] = lambda: identity_a

        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            # Tools
            resp_t = await client.get(
                "/api/v1/llmops/tools",
                params={"start_time": st, "end_time": et},
            )
            assert resp_t.status_code == 200
            assert resp_t.json()["total"] > 0

            # RAG
            resp_rag = await client.get(
                "/api/v1/llmops/rag",
                params={"start_time": st, "end_time": et},
            )
            assert resp_rag.status_code == 200

            # Summary
            resp_sum = await client.get(
                "/api/v1/llmops/summary",
                params={"start_time": st, "end_time": et},
            )
            assert resp_sum.status_code == 200
            sum_data = resp_sum.json()
            assert "cost" in sum_data
            assert "latency" in sum_data
            assert "reliability" in sum_data

    @pytest.mark.asyncio
    async def test_invalid_time_range_validation(
        self,
        db_session_factory: async_sessionmaker[AsyncSession],
        populated_data: dict[str, str],
    ) -> None:
        """start_time >= end_time returns 400 Bad Request."""
        app = self._create_test_app(db_session_factory)
        t_a = populated_data["tenant_a"]
        identity_a = self._create_mock_identity(tenant_id=t_a, role="member")
        app.dependency_overrides[get_current_identity] = lambda: identity_a

        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            st = datetime(2026, 8, 26, 12, 0, 0, tzinfo=UTC).isoformat()
            et = datetime(2026, 8, 26, 10, 0, 0, tzinfo=UTC).isoformat()  # Earlier than start

            resp = await client.get(
                "/api/v1/llmops/cost",
                params={"start_time": st, "end_time": et},
            )
            assert resp.status_code == 400

    @pytest.mark.asyncio
    async def test_exceeding_max_query_window(
        self,
        db_session_factory: async_sessionmaker[AsyncSession],
        populated_data: dict[str, str],
    ) -> None:
        """Time range exceeding 90 days returns 400 Bad Request."""
        app = self._create_test_app(db_session_factory)
        t_a = populated_data["tenant_a"]
        identity_a = self._create_mock_identity(tenant_id=t_a, role="member")
        app.dependency_overrides[get_current_identity] = lambda: identity_a

        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            st = datetime(2026, 1, 1, 0, 0, 0, tzinfo=UTC).isoformat()
            et = datetime(2026, 6, 1, 0, 0, 0, tzinfo=UTC).isoformat()  # ~151 days

            resp = await client.get(
                "/api/v1/llmops/cost",
                params={"start_time": st, "end_time": et},
            )
            assert resp.status_code == 400
            err_data = resp.json()
            err_msg = err_data.get("error", {}).get("message", "") or err_data.get(
                "detail", {}
            ).get("message", "")
            assert "exceeds maximum" in err_msg

    @pytest.mark.asyncio
    async def test_platform_admin_global_access(
        self,
        db_session_factory: async_sessionmaker[AsyncSession],
        populated_data: dict[str, str],
    ) -> None:
        """Platform Admin with role=admin can query scope=global across all tenants."""
        app = self._create_test_app(db_session_factory)
        t_a = populated_data["tenant_a"]
        st = populated_data["start_time"]
        et = populated_data["end_time"]

        admin_identity = self._create_mock_identity(tenant_id=t_a, role="admin")
        app.dependency_overrides[get_current_identity] = lambda: admin_identity

        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            resp = await client.get(
                "/api/v1/llmops/cost",
                params={"start_time": st, "end_time": et, "scope": "global"},
            )
            assert resp.status_code == 200
            data = resp.json()
            assert data["tenant_id"] is None
            # Total across Tenant A (35) + Tenant B (10) = 45 spans
            assert data["sample_count"] == 45
            assert pytest.approx(data["known_cost_usd"], 0.001) == (35 * 0.002) + 5.00

    @pytest.mark.asyncio
    async def test_empty_no_data_window(
        self,
        db_session_factory: async_sessionmaker[AsyncSession],
        populated_data: dict[str, str],
    ) -> None:
        """Querying an empty window returns zero counts and is_percentile_sample_valid=False."""
        app = self._create_test_app(db_session_factory)
        t_a = populated_data["tenant_a"]
        identity_a = self._create_mock_identity(tenant_id=t_a, role="member")
        app.dependency_overrides[get_current_identity] = lambda: identity_a

        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            st = datetime(2025, 1, 1, 0, 0, 0, tzinfo=UTC).isoformat()
            et = datetime(2025, 1, 1, 2, 0, 0, tzinfo=UTC).isoformat()

            resp = await client.get(
                "/api/v1/llmops/latency",
                params={"start_time": st, "end_time": et},
            )
            assert resp.status_code == 200
            data = resp.json()
            assert data["sample_count"] == 0
            assert data["is_percentile_sample_valid"] is False
            assert data["p50_ms"] is None

    @pytest.mark.asyncio
    async def test_pagination_parameters(
        self,
        db_session_factory: async_sessionmaker[AsyncSession],
        populated_data: dict[str, str],
    ) -> None:
        """Pagination returns expected page slice and total metadata."""
        app = self._create_test_app(db_session_factory)
        t_a = populated_data["tenant_a"]
        st = populated_data["start_time"]
        et = populated_data["end_time"]

        identity_a = self._create_mock_identity(tenant_id=t_a, role="member")
        app.dependency_overrides[get_current_identity] = lambda: identity_a

        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            resp = await client.get(
                "/api/v1/llmops/providers",
                params={"start_time": st, "end_time": et, "page": 1, "page_size": 1},
            )
            assert resp.status_code == 200
            data = resp.json()
            assert data["page"] == 1
            assert data["page_size"] == 1
            assert len(data["items"]) <= 1

    @pytest.mark.asyncio
    async def test_secret_audit_on_responses(
        self,
        db_session_factory: async_sessionmaker[AsyncSession],
        populated_data: dict[str, str],
    ) -> None:
        """API responses are audited to ensure zero API keys, JWTs, or secrets are exposed."""
        app = self._create_test_app(db_session_factory)
        t_a = populated_data["tenant_a"]
        st = populated_data["start_time"]
        et = populated_data["end_time"]

        identity_a = self._create_mock_identity(tenant_id=t_a, role="member")
        app.dependency_overrides[get_current_identity] = lambda: identity_a

        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            for ep in [
                "/cost",
                "/latency",
                "/reliability",
                "/providers",
                "/models",
                "/tools",
                "/summary",
            ]:
                resp = await client.get(
                    f"/api/v1/llmops{ep}",
                    params={"start_time": st, "end_time": et},
                )
                assert resp.status_code == 200
                text = resp.text

                forbidden = ["Bearer ", "sk-ant-", "sk-or-v1", "eyJh", "BEGIN PRIVATE KEY"]
                for p in forbidden:
                    assert p not in text, f"Forbidden secret pattern '{p}' leaked in {ep}"
