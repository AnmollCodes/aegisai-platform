"""Tests for GET /ready (readiness) endpoint."""

from __future__ import annotations

import pytest
from httpx import AsyncClient


class TestReadinessHealthyDeps:
    """Tests for /ready when all dependencies are healthy."""

    @pytest.mark.asyncio
    async def test_ready_returns_200_when_healthy(
        self, client_with_healthy_deps: AsyncClient
    ) -> None:
        """GET /ready returns 200 when postgres and redis are healthy."""
        response = await client_with_healthy_deps.get("/ready")
        assert response.status_code == 200

    @pytest.mark.asyncio
    async def test_ready_returns_ok_status(self, client_with_healthy_deps: AsyncClient) -> None:
        """GET /ready body has status='ok' when dependencies are healthy."""
        response = await client_with_healthy_deps.get("/ready")
        data = response.json()
        assert data["status"] == "ok"

    @pytest.mark.asyncio
    async def test_ready_includes_postgres_status(
        self, client_with_healthy_deps: AsyncClient
    ) -> None:
        """GET /ready body includes postgres dependency status."""
        response = await client_with_healthy_deps.get("/ready")
        data = response.json()
        assert "dependencies" in data
        assert "postgres" in data["dependencies"]
        assert data["dependencies"]["postgres"]["status"] == "ok"

    @pytest.mark.asyncio
    async def test_ready_includes_redis_status(self, client_with_healthy_deps: AsyncClient) -> None:
        """GET /ready body includes redis dependency status."""
        response = await client_with_healthy_deps.get("/ready")
        data = response.json()
        assert "redis" in data["dependencies"]
        assert data["dependencies"]["redis"]["status"] == "ok"

    @pytest.mark.asyncio
    async def test_ready_includes_request_id(self, client_with_healthy_deps: AsyncClient) -> None:
        """GET /ready body includes request_id."""
        response = await client_with_healthy_deps.get("/ready")
        data = response.json()
        assert "request_id" in data
        assert data["request_id"] != ""

    @pytest.mark.asyncio
    async def test_ready_includes_timestamp(self, client_with_healthy_deps: AsyncClient) -> None:
        """GET /ready body includes a timestamp."""
        response = await client_with_healthy_deps.get("/ready")
        data = response.json()
        assert "timestamp" in data


class TestReadinessDegradedDeps:
    """Tests for /ready when a dependency is unhealthy."""

    @pytest.mark.asyncio
    async def test_ready_returns_503_when_db_down(
        self, client_with_degraded_db: AsyncClient
    ) -> None:
        """GET /ready returns 503 when postgres is unavailable."""
        response = await client_with_degraded_db.get("/ready")
        assert response.status_code == 503

    @pytest.mark.asyncio
    async def test_ready_returns_degraded_status_when_db_down(
        self, client_with_degraded_db: AsyncClient
    ) -> None:
        """GET /ready body has status='degraded' when a dependency fails."""
        response = await client_with_degraded_db.get("/ready")
        data = response.json()
        assert data["status"] == "degraded"

    @pytest.mark.asyncio
    async def test_ready_reports_postgres_error_detail(
        self, client_with_degraded_db: AsyncClient
    ) -> None:
        """GET /ready reports the postgres error status in dependencies."""
        response = await client_with_degraded_db.get("/ready")
        data = response.json()
        assert data["dependencies"]["postgres"]["status"] == "error"

    @pytest.mark.asyncio
    async def test_ready_still_reports_redis_healthy_when_db_down(
        self, client_with_degraded_db: AsyncClient
    ) -> None:
        """Even when DB is down, redis status is still reported correctly."""
        response = await client_with_degraded_db.get("/ready")
        data = response.json()
        assert data["dependencies"]["redis"]["status"] == "ok"


class TestReadinessVersioned:
    """Tests for the versioned /api/v1/ready endpoint."""

    @pytest.mark.asyncio
    async def test_versioned_ready_returns_200(self, client_with_healthy_deps: AsyncClient) -> None:
        """GET /api/v1/ready returns 200 when healthy."""
        response = await client_with_healthy_deps.get("/api/v1/ready")
        assert response.status_code == 200
