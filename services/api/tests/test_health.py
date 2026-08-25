"""Tests for GET /health (liveness) endpoint."""

from __future__ import annotations

import pytest
from httpx import AsyncClient


class TestHealthLiveness:
    """Tests for the /health liveness endpoint."""

    @pytest.mark.asyncio
    async def test_health_returns_200(self, client_no_deps: AsyncClient) -> None:
        """GET /health returns HTTP 200."""
        response = await client_no_deps.get("/health")
        assert response.status_code == 200

    @pytest.mark.asyncio
    async def test_health_returns_ok_status(self, client_no_deps: AsyncClient) -> None:
        """GET /health body has status='ok'."""
        response = await client_no_deps.get("/health")
        data = response.json()
        assert data["status"] == "ok"

    @pytest.mark.asyncio
    async def test_health_includes_service_name(self, client_no_deps: AsyncClient) -> None:
        """GET /health body includes service name."""
        response = await client_no_deps.get("/health")
        data = response.json()
        assert data["service"] == "aegisai-api"

    @pytest.mark.asyncio
    async def test_health_includes_timestamp(self, client_no_deps: AsyncClient) -> None:
        """GET /health body includes a timestamp."""
        response = await client_no_deps.get("/health")
        data = response.json()
        assert "timestamp" in data
        assert data["timestamp"] is not None

    @pytest.mark.asyncio
    async def test_health_includes_environment(self, client_no_deps: AsyncClient) -> None:
        """GET /health body includes the application environment."""
        response = await client_no_deps.get("/health")
        data = response.json()
        assert "environment" in data
        assert data["environment"] in ("development", "staging", "production")

    @pytest.mark.asyncio
    async def test_health_content_type_is_json(self, client_no_deps: AsyncClient) -> None:
        """GET /health returns Content-Type: application/json."""
        response = await client_no_deps.get("/health")
        assert "application/json" in response.headers["content-type"]

    @pytest.mark.asyncio
    async def test_versioned_health_returns_200(self, client_no_deps: AsyncClient) -> None:
        """GET /api/v1/health also returns HTTP 200."""
        response = await client_no_deps.get("/api/v1/health")
        assert response.status_code == 200

    @pytest.mark.asyncio
    async def test_versioned_health_returns_ok_status(self, client_no_deps: AsyncClient) -> None:
        """GET /api/v1/health body has status='ok'."""
        response = await client_no_deps.get("/api/v1/health")
        data = response.json()
        assert data["status"] == "ok"


class TestHealthRequestId:
    """Tests for request ID propagation in health endpoint."""

    @pytest.mark.asyncio
    async def test_health_response_includes_request_id_header(
        self, client_no_deps: AsyncClient
    ) -> None:
        """Response includes X-Request-ID header."""
        response = await client_no_deps.get("/health")
        assert "x-request-id" in response.headers

    @pytest.mark.asyncio
    async def test_health_echoes_provided_request_id(self, client_no_deps: AsyncClient) -> None:
        """If client sends X-Request-ID, response echoes it back."""
        custom_id = "test-correlation-id-12345"
        response = await client_no_deps.get(
            "/health",
            headers={"X-Request-ID": custom_id},
        )
        assert response.headers.get("x-request-id") == custom_id

    @pytest.mark.asyncio
    async def test_health_generates_request_id_if_absent(self, client_no_deps: AsyncClient) -> None:
        """If client doesn't send X-Request-ID, server generates one."""
        response = await client_no_deps.get("/health")
        request_id = response.headers.get("x-request-id", "")
        assert request_id != ""
        assert len(request_id) > 10  # Should be a UUID-length string
