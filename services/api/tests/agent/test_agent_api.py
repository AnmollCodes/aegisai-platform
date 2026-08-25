"""
AegisAI — Agent FastAPI Router & Integration Tests (Phase 4.5)

Tests:
1. POST /api/v1/agents/runs (successful execution & persistence)
2. POST /api/v1/agents/runs with calculate tool
3. POST /api/v1/agents/runs idempotency (same key returns cached response)
4. POST /api/v1/agents/runs idempotency conflict (same key, different payload -> 409)
5. GET /api/v1/agents/runs/{run_id} (returns status & metrics)
6. GET /api/v1/agents/runs/{run_id}/steps (returns sanitized step trajectory)
7. Cross-tenant isolation (Tenant B querying Tenant A run -> 404)
8. Empty task validation (HTTP 422)
9. End-to-end real PostgreSQL agent API integration
"""

from __future__ import annotations

import os
import uuid
from collections.abc import Generator

import pytest
import sqlalchemy as sa
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from aegisai.agent.authorization import DefaultToolAuthorizer
from aegisai.agent.engine import AgentExecutionEngine
from aegisai.agent.executor import ToolExecutor
from aegisai.agent.registry import ToolRegistry
from aegisai.agent.service import AgentService
from aegisai.agent.tools.calculator import CalculateTool
from aegisai.main import create_app
from aegisai.models.gateway import ModelGateway
from aegisai.models.providers.test_provider import TestProvider
from aegisai.models.types import FinishReason, LLMResponse


@pytest.fixture()
def db_session_factory() -> Generator[async_sessionmaker[AsyncSession], None, None]:
    if os.environ.get("AEGIS_INTEGRATION_TESTS") != "1":
        pytest.skip("AEGIS_INTEGRATION_TESTS=1 not set. Skipping real DB tests.")

    test_db_url = "postgresql+asyncpg://aegisai:aegisai_dev@localhost:5432/aegisai_test"
    engine = create_async_engine(test_db_url, echo=False)
    session_factory = async_sessionmaker(bind=engine, expire_on_commit=False)
    yield session_factory


@pytest.fixture()
async def test_tenants(
    db_session_factory: async_sessionmaker[AsyncSession],
) -> tuple[str, str]:
    tenant_a = str(uuid.uuid4())
    tenant_b = str(uuid.uuid4())
    async with db_session_factory() as session, session.begin():
        await session.execute(
            sa.text("""
            INSERT INTO tenants (id, slug, name)
            VALUES (:id_a, :slug_a, 'API Tenant Alpha'),
                   (:id_b, :slug_b, 'API Tenant Beta')
            ON CONFLICT (id) DO NOTHING;
        """),
            {
                "id_a": tenant_a,
                "slug_a": f"api-a-{tenant_a[:8]}",
                "id_b": tenant_b,
                "slug_b": f"api-b-{tenant_b[:8]}",
            },
        )
    return tenant_a, tenant_b


@pytest.fixture()
def app_with_agent_service(
    db_session_factory: async_sessionmaker[AsyncSession],
) -> FastAPI:
    app = create_app()

    # Configure deterministic TestProvider
    provider = TestProvider(default_response="API Test Response from Model.")
    gateway = ModelGateway(provider=provider)
    registry = ToolRegistry()
    registry.register(CalculateTool())
    authorizer = DefaultToolAuthorizer()
    executor = ToolExecutor(registry=registry, authorizer=authorizer)
    engine = AgentExecutionEngine(
        model_gateway=gateway,
        registry=registry,
        authorizer=authorizer,
        executor=executor,
    )
    service = AgentService(
        engine=engine,
        session_factory=db_session_factory,
    )
    app.state.agent_service = service
    app.state.test_provider = provider
    return app


class TestAgentAPIIntegration:
    """Validate Agent FastAPI endpoints and PostgreSQL persistence."""

    @pytest.mark.integration
    @pytest.mark.asyncio
    async def test_post_run_and_get_run_lifecycle(
        self,
        app_with_agent_service: FastAPI,
        test_tenants: tuple[str, str],
    ) -> None:
        tenant_a, tenant_b = test_tenants
        headers_a = {
            "X-Tenant-ID": tenant_a,
            "X-User-ID": "user-001",
            "X-User-Role": "admin",
            "X-Request-ID": "req-api-001",
        }

        async with AsyncClient(
            transport=ASGITransport(app=app_with_agent_service), base_url="http://test"
        ) as client:
            # 1. Launch Run
            resp = await client.post(
                "/api/v1/agents/runs",
                json={"task": "Provide market risk analysis."},
                headers=headers_a,
            )
            assert resp.status_code == 200
            data = resp.json()
            assert data["status"] == "completed"
            assert data["final_answer"] == "API Test Response from Model."
            assert data["tenant_id"] == tenant_a
            run_id = data["run_id"]

            # 2. Get Run Status
            status_resp = await client.get(
                f"/api/v1/agents/runs/{run_id}",
                headers=headers_a,
            )
            assert status_resp.status_code == 200
            status_data = status_resp.json()
            assert status_data["run_id"] == run_id
            assert status_data["task"] == "Provide market risk analysis."
            assert status_data["status"] == "completed"

            # 3. Get Run Steps
            steps_resp = await client.get(
                f"/api/v1/agents/runs/{run_id}/steps",
                headers=headers_a,
            )
            assert steps_resp.status_code == 200
            steps_data = steps_resp.json()
            assert len(steps_data) >= 1

            # 4. Cross-Tenant Isolation: Tenant B attempts to read Tenant A's run -> 404
            headers_b = {"X-Tenant-ID": tenant_b}
            cross_resp = await client.get(
                f"/api/v1/agents/runs/{run_id}",
                headers=headers_b,
            )
            assert cross_resp.status_code == 404

            cross_steps_resp = await client.get(
                f"/api/v1/agents/runs/{run_id}/steps",
                headers=headers_b,
            )
            assert cross_steps_resp.status_code == 404

    @pytest.mark.integration
    @pytest.mark.asyncio
    async def test_post_run_with_tool_execution(
        self,
        app_with_agent_service: FastAPI,
        test_tenants: tuple[str, str],
    ) -> None:
        tenant_a, _ = test_tenants
        headers = {"X-Tenant-ID": tenant_a, "X-Request-ID": "req-calc-api"}

        # Queue tool call + final answer in test_provider
        provider: TestProvider = app_with_agent_service.state.test_provider
        resp1 = LLMResponse(
            content="",
            model="test-model",
            actual_model="test-model",
            finish_reason=FinishReason.TOOL_CALLS,
            tool_calls=[
                {
                    "id": "call-calc-api",
                    "type": "function",
                    "function": {
                        "name": "calculate",
                        "arguments": {"operation": "add", "a": 100, "b": 250},
                    },
                }
            ],
        )
        resp2 = LLMResponse(
            content="100 + 250 = 350",
            model="test-model",
            actual_model="test-model",
            finish_reason=FinishReason.STOP,
        )
        provider.enqueue(resp1)
        provider.enqueue(resp2)

        async with AsyncClient(
            transport=ASGITransport(app=app_with_agent_service), base_url="http://test"
        ) as client:
            resp = await client.post(
                "/api/v1/agents/runs",
                json={"task": "Calculate 100 + 250"},
                headers=headers,
            )
            assert resp.status_code == 200
            data = resp.json()
            assert data["total_tool_calls"] == 1
            assert data["total_iterations"] == 2
            assert "350" in data["final_answer"]

    @pytest.mark.integration
    @pytest.mark.asyncio
    async def test_idempotency_and_conflict_handling(
        self,
        app_with_agent_service: FastAPI,
        test_tenants: tuple[str, str],
    ) -> None:
        tenant_a, _ = test_tenants
        idempotency_key = f"idem-api-{uuid.uuid4()}"
        headers = {
            "X-Tenant-ID": tenant_a,
            "Idempotency-Key": idempotency_key,
        }

        async with AsyncClient(
            transport=ASGITransport(app=app_with_agent_service), base_url="http://test"
        ) as client:
            # 1. First invocation
            resp1 = await client.post(
                "/api/v1/agents/runs",
                json={"task": "Idempotent task statement."},
                headers=headers,
            )
            assert resp1.status_code == 200
            data1 = resp1.json()
            run_id = data1["run_id"]

            # 2. Exact retry with same task -> returns existing run_id
            resp2 = await client.post(
                "/api/v1/agents/runs",
                json={"task": "Idempotent task statement."},
                headers=headers,
            )
            assert resp2.status_code == 200
            data2 = resp2.json()
            assert data2["run_id"] == run_id

            # 3. Retry with same key but DIFFERENT task -> HTTP 409 Conflict
            resp3 = await client.post(
                "/api/v1/agents/runs",
                json={"task": "Conflicting different task statement."},
                headers=headers,
            )
            assert resp3.status_code == 409

    @pytest.mark.asyncio
    async def test_empty_task_validation_error(
        self,
        app_with_agent_service: FastAPI,
    ) -> None:
        async with AsyncClient(
            transport=ASGITransport(app=app_with_agent_service), base_url="http://test"
        ) as client:
            resp = await client.post(
                "/api/v1/agents/runs",
                json={"task": ""},  # empty string
            )
            assert resp.status_code == 422
