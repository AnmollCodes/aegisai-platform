"""
AegisAI — Dataset Creation API Tests

Verifies:
- POST /api/v1/training/datasets creates a parent dataset record (201 Created)
- 409 Conflict when creating a dataset with duplicate dataset_id
- 422 Unprocessable when dataset_id or name violates validation constraints
"""

from __future__ import annotations

import pytest
from httpx import AsyncClient

from tests.training.api.conftest import TENANT_A, USER_ADMIN, auth_headers


@pytest.mark.asyncio
class TestDatasetAPICreate:
    """Test suite for parent dataset creation."""

    async def test_create_dataset_success(self, test_api_client: AsyncClient) -> None:
        """Creating a new dataset returns 201 Created with valid representation."""
        headers = auth_headers(tenant_id=TENANT_A, user_id=USER_ADMIN, role="admin")
        resp = await test_api_client.post(
            "/api/v1/training/datasets",
            headers=headers,
            json={
                "dataset_id": "alpaca-instructions-v1",
                "name": "Alpaca Cleaned Instructions",
                "description": "52k instruction following demonstrations",
            },
        )
        assert resp.status_code == 201
        data = resp.json()
        assert data["dataset_id"] == "alpaca-instructions-v1"
        assert data["tenant_id"] == TENANT_A
        assert data["name"] == "Alpaca Cleaned Instructions"
        assert data["created_by"] == USER_ADMIN
        assert "created_at" in data

    async def test_create_duplicate_dataset_conflict(self, test_api_client: AsyncClient) -> None:
        """Duplicate dataset creation within the same tenant returns 409 Conflict."""
        headers = auth_headers(tenant_id=TENANT_A, user_id=USER_ADMIN, role="admin")
        payload = {
            "dataset_id": "unique-dataset-01",
            "name": "Unique Dataset",
            "description": "Initial creation",
        }
        # First creation succeeds
        resp1 = await test_api_client.post(
            "/api/v1/training/datasets",
            headers=headers,
            json=payload,
        )
        assert resp1.status_code == 201

        # Second creation fails with 409 Conflict
        resp2 = await test_api_client.post(
            "/api/v1/training/datasets",
            headers=headers,
            json=payload,
        )
        assert resp2.status_code == 409
        err = resp2.json()["error"]
        assert err["code"] == "CONFLICT"
        assert "already exists" in err["message"]

    async def test_create_dataset_invalid_payload(self, test_api_client: AsyncClient) -> None:
        """Invalid fields return 422 Unprocessable Entity."""
        headers = auth_headers(tenant_id=TENANT_A, user_id=USER_ADMIN, role="admin")

        # Missing name
        resp1 = await test_api_client.post(
            "/api/v1/training/datasets",
            headers=headers,
            json={"dataset_id": "valid-id-02"},
        )
        assert resp1.status_code == 422

        # Invalid dataset_id characters
        resp2 = await test_api_client.post(
            "/api/v1/training/datasets",
            headers=headers,
            json={"dataset_id": "INVALID/ID", "name": "Test"},
        )
        assert resp2.status_code == 422
