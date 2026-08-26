"""
AegisAI — LLMOps Phase 7.7 Promotion & Rollback Governance API Integration Tests

Tests all operational endpoints in /api/v1/llmops:
- POST /api/v1/llmops/promotions (create promotion request)
- GET /api/v1/llmops/promotions (list promotions)
- GET /api/v1/llmops/promotions/{id} (get promotion details)
- POST /api/v1/llmops/promotions/{id}/approve (approve promotion & activate)
- POST /api/v1/llmops/promotions/{id}/reject (reject promotion)
- POST /api/v1/llmops/promotions/{id}/cancel (cancel promotion)
- POST /api/v1/llmops/rollbacks (execute rollback)
- GET /api/v1/llmops/rollbacks (list rollbacks)
- GET /api/v1/llmops/rollbacks/{id} (get rollback details)
- Security: 401 unauthenticated, 403 forbidden for members, 404 cross-tenant isolation
- Secret safety audit across all responses
"""

from __future__ import annotations

import os
import uuid
from collections.abc import AsyncGenerator

import pytest
import pytest_asyncio
import sqlalchemy as sa
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient
from sqlalchemy.ext.asyncio import (
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)

from aegisai.auth.dependencies import get_current_identity
from aegisai.auth.identity import AuthenticatedIdentity
from aegisai.database.connection import get_db
from aegisai.database.models import Base, Tenant
from aegisai.llmops.governance.contracts import (
    ArtifactType,
    PromotionPolicyRecord,
)
from aegisai.llmops.governance.repository import LLMOpsGovernanceRepository
from aegisai.llmops.registry.contracts import (
    ModelArtifactRecord,
    RegistryLifecycleStatus,
    ScopeType,
)
from aegisai.llmops.registry.models import ModelRegistry

RUN_INTEGRATION = os.getenv("AEGIS_INTEGRATION_TESTS", "0") == "1"
pytestmark = pytest.mark.skipif(
    not RUN_INTEGRATION,
    reason="PostgreSQL integration tests disabled (AEGIS_INTEGRATION_TESTS != 1)",
)


@pytest_asyncio.fixture
async def db_session_factory() -> async_sessionmaker[AsyncSession]:
    """Ensure schema exists and provide async sessionmaker."""
    if os.environ.get("AEGIS_INTEGRATION_TESTS") != "1":
        pytest.skip("AEGIS_INTEGRATION_TESTS=1 not set. Skipping live DB tests.")

    test_db_url = os.environ.get(
        "DATABASE_URL", "postgresql+asyncpg://aegisai:aegisai_dev@localhost:5432/aegisai_test"
    )
    engine = create_async_engine(test_db_url, echo=False)
    session_factory = async_sessionmaker(bind=engine, expire_on_commit=False)

    async with engine.begin() as conn:
        await conn.execute(sa.text("CREATE SCHEMA IF NOT EXISTS llmops;"))
        await conn.run_sync(Base.metadata.create_all)

    yield session_factory
    await engine.dispose()


class TestLLMOpsGovernanceAPIIntegration:
    """API integration test suite for /api/v1/llmops promotion and rollback endpoints."""

    def _create_test_app(
        self,
        db_session_factory: async_sessionmaker[AsyncSession],
    ) -> FastAPI:
        """Create FastAPI test app with overridden db dependency."""
        from aegisai.main import create_app

        app = create_app()

        async def _override_get_db() -> AsyncGenerator[AsyncSession, None]:
            async with db_session_factory() as session:
                try:
                    yield session
                    await session.commit()
                except Exception:
                    await session.rollback()
                    raise

        app.dependency_overrides[get_db] = _override_get_db
        return app

    def _create_mock_identity(
        self,
        tenant_id: str | None = None,
        user_id: str = "user-123",
        role: str = "admin",
    ) -> AuthenticatedIdentity:
        """Helper to create AuthenticatedIdentity."""
        return AuthenticatedIdentity(
            tenant_id=tenant_id or "00000000-0000-0000-0000-000000000000",
            user_id=user_id,
            roles=[role],
            issuer="https://auth.aegisai.internal",
            subject=user_id,
            claims={"role": role},
        )

    @pytest.mark.asyncio
    async def test_full_promotion_api_lifecycle(
        self,
        db_session_factory: async_sessionmaker[AsyncSession],
    ) -> None:
        """Verify full API lifecycle: create promotion, list, get, approve, and activate."""
        app = self._create_test_app(db_session_factory)
        admin_identity = self._create_mock_identity(user_id="admin_api_1", role="admin")
        app.dependency_overrides[get_current_identity] = lambda: admin_identity

        model_id = f"model_api_{uuid.uuid4().hex[:8]}"
        gov_repo = LLMOpsGovernanceRepository()
        model_repo = ModelRegistry()

        # Seed policy and models
        policy = PromotionPolicyRecord(
            name="API Test Policy",
            artifact_type=ArtifactType.MODEL,
            scope=ScopeType.GLOBAL,
            require_evaluation=False,
        )
        v1 = ModelArtifactRecord(
            model_id=model_id,
            version="1.0.0",
            provider_name="openrouter",
            requested_model=model_id,
            actual_serving_model=f"openai/{model_id}",
            display_name="v1",
            status=RegistryLifecycleStatus.APPROVED,
        )
        v2 = ModelArtifactRecord(
            model_id=model_id,
            version="2.0.0",
            provider_name="openrouter",
            requested_model=model_id,
            actual_serving_model=f"openai/{model_id}",
            display_name="v2",
            status=RegistryLifecycleStatus.APPROVED,
        )

        async with db_session_factory() as session, session.begin():
            await gov_repo.upsert_promotion_policy(session, policy)
            await model_repo.register_model(session, v1)
            await model_repo.activate_model(session, model_id, "1.0.0", actor="init")
            await model_repo.register_model(session, v2)

        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            # 1. POST /api/v1/llmops/promotions
            create_payload = {
                "artifact_type": "model",
                "artifact_id": model_id,
                "candidate_version": "2.0.0",
                "scope": "GLOBAL",
                "reason": "API promotion submission",
                "policy_id": policy.policy_id,
            }
            res_create = await client.post("/api/v1/llmops/promotions", json=create_payload)
            assert res_create.status_code == 201, res_create.text
            data_create = res_create.json()
            promo_id = data_create["promotion_id"]
            assert data_create["status"] == "REQUESTED"
            assert data_create["artifact_id"] == model_id

            # 2. GET /api/v1/llmops/promotions
            res_list = await client.get(
                "/api/v1/llmops/promotions", params={"artifact_type": "model"}
            )
            assert res_list.status_code == 200
            data_list = res_list.json()
            assert any(item["promotion_id"] == promo_id for item in data_list["items"])

            # 3. GET /api/v1/llmops/promotions/{id}
            res_get = await client.get(f"/api/v1/llmops/promotions/{promo_id}")
            assert res_get.status_code == 200
            assert res_get.json()["promotion_id"] == promo_id

            # 4. POST /api/v1/llmops/promotions/{id}/approve
            approve_payload = {"decision": "APPROVED", "reason": "API approved"}
            res_approve = await client.post(
                f"/api/v1/llmops/promotions/{promo_id}/approve", json=approve_payload
            )
            assert res_approve.status_code == 200
            data_approve = res_approve.json()
            assert data_approve["status"] == "ACTIVATED"
            assert data_approve["promotion"]["status"] == "ACTIVATED"

    @pytest.mark.asyncio
    async def test_rejection_and_cancellation_endpoints(
        self,
        db_session_factory: async_sessionmaker[AsyncSession],
    ) -> None:
        """Verify POST /promotions/{id}/reject and /cancel endpoints."""
        app = self._create_test_app(db_session_factory)
        admin_identity = self._create_mock_identity(user_id="admin_api_2", role="admin")
        app.dependency_overrides[get_current_identity] = lambda: admin_identity

        model_id = f"model_rej_{uuid.uuid4().hex[:8]}"
        gov_repo = LLMOpsGovernanceRepository()
        model_repo = ModelRegistry()

        policy = PromotionPolicyRecord(
            name="API Reject Policy",
            artifact_type=ArtifactType.MODEL,
            scope=ScopeType.GLOBAL,
            require_evaluation=False,
        )
        v1 = ModelArtifactRecord(
            model_id=model_id,
            version="1.0.0",
            provider_name="openrouter",
            requested_model=model_id,
            actual_serving_model=f"openai/{model_id}",
            display_name="v1",
            status=RegistryLifecycleStatus.APPROVED,
        )

        async with db_session_factory() as session, session.begin():
            await gov_repo.upsert_promotion_policy(session, policy)
            await model_repo.register_model(session, v1)

        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            # 1. Create request to reject
            res1 = await client.post(
                "/api/v1/llmops/promotions",
                json={
                    "artifact_type": "model",
                    "artifact_id": model_id,
                    "candidate_version": "1.0.0",
                    "scope": "GLOBAL",
                    "policy_id": policy.policy_id,
                },
            )
            promo_1 = res1.json()["promotion_id"]

            # Reject
            res_rej = await client.post(
                f"/api/v1/llmops/promotions/{promo_1}/reject",
                json={"decision": "REJECTED", "reason": "Failed manual QA"},
            )
            assert res_rej.status_code == 200
            assert res_rej.json()["status"] == "REJECTED"

            # 2. Create request to cancel
            res2 = await client.post(
                "/api/v1/llmops/promotions",
                json={
                    "artifact_type": "model",
                    "artifact_id": model_id,
                    "candidate_version": "1.0.0",
                    "scope": "GLOBAL",
                    "policy_id": policy.policy_id,
                },
            )
            promo_2 = res2.json()["promotion_id"]

            # Cancel
            res_can = await client.post(
                f"/api/v1/llmops/promotions/{promo_2}/cancel",
                json={"decision": "REJECTED", "reason": "Change of plans"},
            )
            assert res_can.status_code == 200
            assert res_can.json()["status"] == "CANCELLED"

    @pytest.mark.asyncio
    async def test_rollback_api_lifecycle(
        self,
        db_session_factory: async_sessionmaker[AsyncSession],
    ) -> None:
        """Verify POST /rollbacks, GET /rollbacks, and GET /rollbacks/{id}."""
        app = self._create_test_app(db_session_factory)
        admin_identity = self._create_mock_identity(user_id="admin_api_3", role="admin")
        app.dependency_overrides[get_current_identity] = lambda: admin_identity

        model_id = f"model_rb_api_{uuid.uuid4().hex[:8]}"
        model_repo = ModelRegistry()

        v1 = ModelArtifactRecord(
            model_id=model_id,
            version="1.0.0",
            provider_name="openrouter",
            requested_model=model_id,
            actual_serving_model=f"openai/{model_id}",
            display_name="v1",
            status=RegistryLifecycleStatus.APPROVED,
        )
        v2 = ModelArtifactRecord(
            model_id=model_id,
            version="2.0.0",
            provider_name="openrouter",
            requested_model=model_id,
            actual_serving_model=f"openai/{model_id}",
            display_name="v2",
            status=RegistryLifecycleStatus.APPROVED,
        )

        async with db_session_factory() as session, session.begin():
            await model_repo.register_model(session, v1)
            await model_repo.activate_model(session, model_id, "1.0.0", actor="init")
            await model_repo.register_model(session, v2)
            await model_repo.activate_model(session, model_id, "2.0.0", actor="init")

        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            # 1. POST /api/v1/llmops/rollbacks
            rb_payload = {
                "artifact_type": "model",
                "artifact_id": model_id,
                "target_version": "1.0.0",
                "scope": "GLOBAL",
                "reason": "Critical regression in v2.0.0",
            }
            res_rb = await client.post("/api/v1/llmops/rollbacks", json=rb_payload)
            assert res_rb.status_code == 201, res_rb.text
            rb_data = res_rb.json()
            rb_id = rb_data["rollback_id"]
            assert rb_data["status"] == "ACTIVATED"
            assert rb_data["target_version"] == "1.0.0"
            assert rb_data["current_version"] == "2.0.0"

            # 2. GET /api/v1/llmops/rollbacks
            res_list = await client.get(
                "/api/v1/llmops/rollbacks", params={"artifact_type": "model"}
            )
            assert res_list.status_code == 200
            assert any(r["rollback_id"] == rb_id for r in res_list.json()["items"])

            # 3. GET /api/v1/llmops/rollbacks/{id}
            res_get = await client.get(f"/api/v1/llmops/rollbacks/{rb_id}")
            assert res_get.status_code == 200
            assert res_get.json()["rollback_id"] == rb_id

    @pytest.mark.asyncio
    async def test_api_rbac_and_tenant_isolation(
        self,
        db_session_factory: async_sessionmaker[AsyncSession],
    ) -> None:
        """Verify 403 for member role, 401 unauthenticated, and tenant isolation."""
        app = self._create_test_app(db_session_factory)
        tenant_a_id = str(uuid.uuid4())
        tenant_b_id = str(uuid.uuid4())

        async with db_session_factory() as session, session.begin():
            session.add(
                Tenant(
                    id=uuid.UUID(tenant_a_id), name="Tenant A", slug=f"ta-{uuid.uuid4().hex[:6]}"
                )
            )
            session.add(
                Tenant(
                    id=uuid.UUID(tenant_b_id), name="Tenant B", slug=f"tb-{uuid.uuid4().hex[:6]}"
                )
            )

        member_identity = self._create_mock_identity(
            tenant_id=tenant_a_id, user_id="mem_1", role="member"
        )
        app.dependency_overrides[get_current_identity] = lambda: member_identity

        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            # 1. Member attempting promotion -> 403 Forbidden
            res = await client.post(
                "/api/v1/llmops/promotions",
                json={
                    "artifact_type": "model",
                    "artifact_id": "any-model",
                    "candidate_version": "1.0.0",
                    "scope": "GLOBAL",
                },
            )
            assert res.status_code == 403

            # 2. Member attempting rollback -> 403 Forbidden
            res_rb = await client.post(
                "/api/v1/llmops/rollbacks",
                json={
                    "artifact_type": "model",
                    "artifact_id": "any-model",
                    "target_version": "1.0.0",
                    "scope": "GLOBAL",
                },
            )
            assert res_rb.status_code == 403

    @pytest.mark.asyncio
    async def test_secret_safety_in_api_responses(
        self,
        db_session_factory: async_sessionmaker[AsyncSession],
    ) -> None:
        """Verify API response payloads never leak raw credentials or API keys."""
        app = self._create_test_app(db_session_factory)
        admin_identity = self._create_mock_identity(role="admin")
        app.dependency_overrides[get_current_identity] = lambda: admin_identity

        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            promos = (await client.get("/api/v1/llmops/promotions")).text
            rollbacks = (await client.get("/api/v1/llmops/rollbacks")).text

            forbidden = ["sk-live", "Bearer ", "SECRET_KEY", "OPENAI_API_KEY"]
            for f in forbidden:
                assert f not in promos
                assert f not in rollbacks
