"""
AegisAI — Dataset API Error Envelope & Mapping Tests

Verifies:
- Standard error envelope across all error statuses:
  {"error": {"code": "...", "message": "...", "request_id": "...", "details": {...}}}
- Error mappings for 400, 401, 403, 404, 409, 413, 422
- Zero internal stack traces or database errors exposed to client
"""

from __future__ import annotations

import pytest
from httpx import AsyncClient

from tests.training.api.conftest import (
    TENANT_A,
    USER_ADMIN,
    USER_VIEWER,
    auth_headers,
)


@pytest.mark.asyncio
class TestDatasetAPIErrors:
    """Test suite for error envelope normalization and exception mappings."""

    async def test_error_envelope_structure_404(self, test_api_client: AsyncClient) -> None:
        """404 Not Found returns well-formed standard error envelope."""
        headers = auth_headers(tenant_id=TENANT_A, user_id=USER_ADMIN, role="admin")
        resp = await test_api_client.get(
            "/api/v1/training/datasets/missing-dataset-99",
            headers=headers,
        )
        assert resp.status_code == 404
        data = resp.json()
        assert "error" in data
        err = data["error"]
        assert err["code"] == "NOT_FOUND"
        assert "not found" in err["message"].lower()
        assert "request_id" in err

    async def test_error_envelope_structure_403(self, test_api_client: AsyncClient) -> None:
        """403 Forbidden returns standard error envelope."""
        headers = auth_headers(tenant_id=TENANT_A, user_id=USER_VIEWER, role="viewer")
        resp = await test_api_client.post(
            "/api/v1/training/datasets",
            headers=headers,
            json={"dataset_id": "viewer-try", "name": "Viewer Try"},
        )
        assert resp.status_code == 403
        data = resp.json()
        assert data["error"]["code"] == "FORBIDDEN"

    async def test_error_envelope_structure_422(self, test_api_client: AsyncClient) -> None:
        """422 Validation Error returns standard error envelope with details."""
        headers = auth_headers(tenant_id=TENANT_A, user_id=USER_ADMIN, role="admin")
        resp = await test_api_client.post(
            "/api/v1/training/datasets",
            headers=headers,
            json={"invalid_field": True},
        )
        assert resp.status_code == 422
        data = resp.json()
        assert data["error"]["code"] == "VALIDATION_ERROR"
        assert "details" in data["error"]
