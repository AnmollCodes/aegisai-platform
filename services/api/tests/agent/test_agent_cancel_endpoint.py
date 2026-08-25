"""AegisAI -- Cancel Endpoint Unit Tests (Beta Closure 5.4B)."""

from __future__ import annotations

import datetime
import uuid
from unittest.mock import AsyncMock, MagicMock

import pytest
from httpx import ASGITransport, AsyncClient

from aegisai.agent.authorization import DefaultToolAuthorizer
from aegisai.agent.engine import AgentExecutionEngine
from aegisai.agent.executor import ToolExecutor
from aegisai.agent.registry import ToolRegistry
from aegisai.agent.service import AgentRunDTO, AgentService
from aegisai.agent.tools.calculator import CalculateTool
from aegisai.main import create_app
from aegisai.models.gateway import ModelGateway
from aegisai.models.providers.test_provider import TestProvider
from aegisai.routers.api_v1.agents import get_agent_service

TENANT_A = str(uuid.uuid4())
TENANT_B = str(uuid.uuid4())
DEV_A = {"X-Tenant-ID": TENANT_A, "X-User-ID": "u", "X-User-Role": "admin"}
DEV_B = {"X-Tenant-ID": TENANT_B, "X-User-ID": "u", "X-User-Role": "admin"}


def _svc() -> AgentService:
    p = TestProvider(default_response="ok")
    r = ToolRegistry()
    r.register(CalculateTool())
    a = DefaultToolAuthorizer()
    e = ToolExecutor(registry=r, authorizer=a)
    eng = AgentExecutionEngine(
        model_gateway=ModelGateway(provider=p),
        registry=r,
        authorizer=a,
        executor=e,
    )
    return AgentService(engine=eng)


class TestCancelIdempotent:
    @pytest.mark.asyncio
    async def test_cancel_completed_noop(self) -> None:
        svc = _svc()
        rid = str(uuid.uuid4())
        svc.get_run = AsyncMock(
            return_value=AgentRunDTO(
                run_id=rid,
                tenant_id=TENANT_A,
                request_id="r",
                task="t",
                status="completed",
                created_at=datetime.datetime.utcnow(),
            )
        )
        app = create_app()
        app.dependency_overrides[get_agent_service] = lambda: svc
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as c:
            rid_str = rid
            resp = await c.post(f"/api/v1/agents/runs/{rid_str}/cancel", headers=DEV_A)
        assert resp.status_code == 200
        assert resp.json()["cancelled"] is False
        assert "terminal" in resp.json()["message"].lower()


class TestCancelActiveRun:
    @pytest.mark.asyncio
    async def test_cancel_running_sends_signal(self) -> None:
        svc = _svc()
        rid = str(uuid.uuid4())
        svc.get_run = AsyncMock(
            return_value=AgentRunDTO(
                run_id=rid,
                tenant_id=TENANT_A,
                request_id="r",
                task="t",
                status="running",
                created_at=datetime.datetime.utcnow(),
            )
        )
        svc.engine.cancel_run = MagicMock()
        app = create_app()
        app.dependency_overrides[get_agent_service] = lambda: svc
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as c:
            rid_str = rid
            resp = await c.post(f"/api/v1/agents/runs/{rid_str}/cancel", headers=DEV_A)
        assert resp.status_code == 200
        assert resp.json()["cancelled"] is True
        assert "signal" in resp.json()["message"].lower()
        svc.engine.cancel_run.assert_called_once_with(rid)


class TestCancelNotFound:
    @pytest.mark.asyncio
    async def test_cancel_unknown_run_404(self) -> None:
        svc = _svc()
        svc.get_run = AsyncMock(side_effect=Exception("not found"))
        app = create_app()
        app.dependency_overrides[get_agent_service] = lambda: svc
        random_id = str(uuid.uuid4())
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as c:
            resp = await c.post(f"/api/v1/agents/runs/{random_id}/cancel", headers=DEV_A)
        assert resp.status_code == 404


class TestCancelTenantIsolation:
    @pytest.mark.asyncio
    async def test_cancel_cross_tenant_404(self) -> None:
        svc = _svc()
        svc.get_run = AsyncMock(side_effect=Exception("not found"))
        app = create_app()
        app.dependency_overrides[get_agent_service] = lambda: svc
        random_id = str(uuid.uuid4())
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as c:
            resp = await c.post(f"/api/v1/agents/runs/{random_id}/cancel", headers=DEV_B)
        assert resp.status_code == 404
