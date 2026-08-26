"""
AegisAI — LLMOps Phase 7.6 Alerting & SLO Operational API Integration Tests

Tests all alert and SLO operational endpoints:
- GET /api/v1/llmops/alerts
- GET /api/v1/llmops/alerts/{id}
- POST /api/v1/llmops/alerts/{id}/acknowledge
- POST /api/v1/llmops/alerts/{id}/resolve
- GET /api/v1/llmops/slos
- Authentication enforcement (401 on missing token)
- Tenant isolation and cross-tenant access rejection (403/404)
- Secret safety audit on responses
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
from sqlalchemy.ext.asyncio import (
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)

from aegisai.auth.dependencies import get_current_identity
from aegisai.auth.identity import AuthenticatedIdentity
from aegisai.database.connection import get_db
from aegisai.database.models import Base, Tenant
from aegisai.llmops.alerting.contracts import (
    AlertCondition,
    AlertRecord,
    AlertRuleRecord,
    AlertSeverity,
    AlertType,
    SLODefinitionRecord,
    SLODirection,
)
from aegisai.llmops.alerting.repository import LLMOpsAlertRepository, compute_dedup_key
from aegisai.llmops.registry.contracts import ScopeType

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


class TestLLMOpsAlertingAPIIntegration:
    """Test suite for Alerting and SLO endpoints in /api/v1/llmops."""

    def _create_test_app(
        self,
        db_session_factory: async_sessionmaker[AsyncSession],
    ) -> FastAPI:
        """Create FastAPI test app with overridden db dependency."""
        from aegisai.main import create_app

        app = create_app()

        async def _override_get_db() -> AsyncGenerator[AsyncSession, None]:
            async with db_session_factory() as session:
                yield session

        app.dependency_overrides[get_db] = _override_get_db
        return app

    def _create_mock_identity(
        self,
        tenant_id: str = "00000000-0000-0000-0000-000000000001",
        user_id: str = "user-123",
        role: str = "member",
    ) -> AuthenticatedIdentity:
        """Helper to create AuthenticatedIdentity."""
        return AuthenticatedIdentity(
            tenant_id=tenant_id,
            user_id=user_id,
            roles=[role],
            issuer="https://auth.aegisai.internal",
            subject=user_id,
            claims={"role": role},
        )

    @pytest_asyncio.fixture
    async def seeded_alert_data(
        self,
        db_session_factory: async_sessionmaker[AsyncSession],
    ) -> dict[str, str]:
        """Seed tenant alert records and SLO definitions."""
        t_a = str(uuid.uuid4())
        t_b = str(uuid.uuid4())
        rule_a_id = str(uuid.uuid4())
        rule_b_id = str(uuid.uuid4())
        slo_id = str(uuid.uuid4())

        repo = LLMOpsAlertRepository()
        now = datetime.now(UTC)

        async with db_session_factory() as session, session.begin():
            session.add(
                Tenant(id=uuid.UUID(t_a), name="Tenant Alpha", slug=f"a-{uuid.uuid4().hex[:4]}")
            )
            session.add(
                Tenant(id=uuid.UUID(t_b), name="Tenant Beta", slug=f"b-{uuid.uuid4().hex[:4]}")
            )

            # Alert Rule for Tenant A
            rule_a = AlertRuleRecord(
                rule_id=rule_a_id,
                name="Tenant A Rate Limit Rule",
                alert_type=AlertType.RATE_LIMIT_SPIKE,
                severity=AlertSeverity.HIGH,
                scope=ScopeType.TENANT,
                tenant_id=t_a,
                metric="rate_limit_count",
                condition=AlertCondition.GT,
                threshold=5.0,
            )
            await repo.upsert_alert_rule(session, rule_a)

            # Alert Instance for Tenant A
            alert_a = await repo.upsert_alert(
                session,
                AlertRecord(
                    alert_id=str(uuid.uuid4()),
                    rule_id=rule_a_id,
                    dedup_key=compute_dedup_key(rule_a_id, "TENANT", "win_a", tenant_id=t_a),
                    alert_type=AlertType.RATE_LIMIT_SPIKE,
                    severity=AlertSeverity.HIGH,
                    scope=ScopeType.TENANT,
                    tenant_id=t_a,
                    provider="openrouter",
                    model="gpt-4o",
                    window_id="win_a",
                    current_value=12.0,
                    threshold=5.0,
                    first_seen=now,
                    last_seen=now,
                    cooldown_until=now + timedelta(seconds=3600),
                ),
            )

            # Alert Rule & Instance for Tenant B
            rule_b = AlertRuleRecord(
                rule_id=rule_b_id,
                name="Tenant B Outage Rule",
                alert_type=AlertType.PROVIDER_OUTAGE,
                severity=AlertSeverity.CRITICAL,
                scope=ScopeType.TENANT,
                tenant_id=t_b,
                metric="failure_rate",
                condition=AlertCondition.GT,
                threshold=0.5,
            )
            await repo.upsert_alert_rule(session, rule_b)

            alert_b = await repo.upsert_alert(
                session,
                AlertRecord(
                    alert_id=str(uuid.uuid4()),
                    rule_id=rule_b_id,
                    dedup_key=compute_dedup_key(rule_b_id, "TENANT", "win_b", tenant_id=t_b),
                    alert_type=AlertType.PROVIDER_OUTAGE,
                    severity=AlertSeverity.CRITICAL,
                    scope=ScopeType.TENANT,
                    tenant_id=t_b,
                    window_id="win_b",
                    current_value=0.9,
                    threshold=0.5,
                    first_seen=now,
                    last_seen=now,
                    cooldown_until=now + timedelta(seconds=3600),
                ),
            )

            # Global SLO Definition
            slo = SLODefinitionRecord(
                slo_id=slo_id,
                name="API Success Rate SLO",
                metric="success_rate",
                target=0.99,
                window="1h",
                measurement_direction=SLODirection.HIGHER_IS_BETTER,
                minimum_sample_count=30,
            )
            await repo.upsert_slo_definition(session, slo)

        return {
            "tenant_a": t_a,
            "tenant_b": t_b,
            "alert_a_id": alert_a.alert_id,
            "alert_b_id": alert_b.alert_id,
            "slo_id": slo_id,
        }

    @pytest.mark.asyncio
    async def test_unauthenticated_request_rejected(
        self,
        db_session_factory: async_sessionmaker[AsyncSession],
    ) -> None:
        """Unauthenticated requests to /alerts return 401 Unauthorized in production mode."""
        from aegisai.config import get_settings

        app = self._create_test_app(db_session_factory)
        prod_settings = get_settings().model_copy(
            update={"app_env": "production", "auth_allow_dev_headers": False}
        )
        app.dependency_overrides[get_settings] = lambda: prod_settings

        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            resp = await client.get("/api/v1/llmops/alerts")
            assert resp.status_code == 401

    @pytest.mark.asyncio
    async def test_list_alerts_tenant_isolation(
        self,
        db_session_factory: async_sessionmaker[AsyncSession],
        seeded_alert_data: dict[str, str],
    ) -> None:
        """Tenant user only sees their own alerts."""
        app = self._create_test_app(db_session_factory)
        t_a = seeded_alert_data["tenant_a"]

        identity_a = self._create_mock_identity(tenant_id=t_a, role="member")
        app.dependency_overrides[get_current_identity] = lambda: identity_a

        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            resp_a = await client.get("/api/v1/llmops/alerts")
            assert resp_a.status_code == 200
            data_a = resp_a.json()
            assert len(data_a["items"]) >= 1
            assert all(item["tenant_id"] == t_a for item in data_a["items"])
            assert seeded_alert_data["alert_a_id"] in [item["alert_id"] for item in data_a["items"]]
            assert seeded_alert_data["alert_b_id"] not in [
                item["alert_id"] for item in data_a["items"]
            ]

    @pytest.mark.asyncio
    async def test_get_alert_and_lifecycle_actions(
        self,
        db_session_factory: async_sessionmaker[AsyncSession],
        seeded_alert_data: dict[str, str],
    ) -> None:
        """Verify get single alert, acknowledge alert, and resolve alert workflows."""
        app = self._create_test_app(db_session_factory)
        t_a = seeded_alert_data["tenant_a"]
        alert_a_id = seeded_alert_data["alert_a_id"]

        identity_a = self._create_mock_identity(tenant_id=t_a, role="admin")
        app.dependency_overrides[get_current_identity] = lambda: identity_a

        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            # 1. Get alert
            resp_get = await client.get(f"/api/v1/llmops/alerts/{alert_a_id}")
            assert resp_get.status_code == 200
            data_get = resp_get.json()
            assert data_get["alert_id"] == alert_a_id
            assert data_get["status"] == "OPEN"

            # 2. Acknowledge alert
            resp_ack = await client.post(f"/api/v1/llmops/alerts/{alert_a_id}/acknowledge")
            assert resp_ack.status_code == 200
            data_ack = resp_ack.json()
            assert data_ack["status"] == "acknowledged"
            assert data_ack["alert"]["status"] == "ACKNOWLEDGED"
            assert data_ack["alert"]["acknowledged_by"] == "user-123"

            # 3. Resolve alert
            resp_res = await client.post(f"/api/v1/llmops/alerts/{alert_a_id}/resolve")
            assert resp_res.status_code == 200
            data_res = resp_res.json()
            assert data_res["status"] == "resolved"
            assert data_res["alert"]["status"] == "RESOLVED"
            assert data_res["alert"]["resolved_by"] == "user-123"

    @pytest.mark.asyncio
    async def test_cross_tenant_mutation_rejected(
        self,
        db_session_factory: async_sessionmaker[AsyncSession],
        seeded_alert_data: dict[str, str],
    ) -> None:
        """Tenant A user cannot acknowledge or resolve Tenant B's alert."""
        app = self._create_test_app(db_session_factory)
        t_a = seeded_alert_data["tenant_a"]
        alert_b_id = seeded_alert_data["alert_b_id"]

        identity_a = self._create_mock_identity(tenant_id=t_a, role="member")
        app.dependency_overrides[get_current_identity] = lambda: identity_a

        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            resp = await client.post(f"/api/v1/llmops/alerts/{alert_b_id}/acknowledge")
            assert resp.status_code == 404

    @pytest.mark.asyncio
    async def test_slos_endpoint(
        self,
        db_session_factory: async_sessionmaker[AsyncSession],
        seeded_alert_data: dict[str, str],
    ) -> None:
        """GET /api/v1/llmops/slos returns evaluated SLO statuses."""
        app = self._create_test_app(db_session_factory)
        t_a = seeded_alert_data["tenant_a"]

        identity_a = self._create_mock_identity(tenant_id=t_a, role="member")
        app.dependency_overrides[get_current_identity] = lambda: identity_a

        now = datetime.now(UTC)
        st = (now - timedelta(hours=1)).isoformat()
        et = now.isoformat()

        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            resp = await client.get(
                "/api/v1/llmops/slos", params={"start_time": st, "end_time": et}
            )
            assert resp.status_code == 200
            data = resp.json()
            assert "items" in data
            assert len(data["items"]) >= 1
            slo_item = data["items"][0]
            assert "status" in slo_item
            assert "consumed_error_budget" in slo_item

    @pytest.mark.asyncio
    async def test_secret_audit_on_alert_responses(
        self,
        db_session_factory: async_sessionmaker[AsyncSession],
        seeded_alert_data: dict[str, str],
    ) -> None:
        """Inspect JSON responses for credentials, tokens, or private secrets."""
        app = self._create_test_app(db_session_factory)
        t_a = seeded_alert_data["tenant_a"]
        identity_a = self._create_mock_identity(tenant_id=t_a, role="admin")
        app.dependency_overrides[get_current_identity] = lambda: identity_a

        forbidden_patterns = ["Bearer ", "eyJ", "sk-ant-", "sk-or-", "password", "SECRET_KEY"]

        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            for ep in [
                "/api/v1/llmops/alerts",
                f"/api/v1/llmops/alerts/{seeded_alert_data['alert_a_id']}",
            ]:
                resp = await client.get(ep)
                assert resp.status_code == 200
                text = resp.text
                for pattern in forbidden_patterns:
                    assert pattern not in text, f"Secret pattern '{pattern}' found in {ep}"
