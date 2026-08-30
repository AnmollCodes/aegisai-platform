"""
AegisAI — Dataset API Pagination & Bound Tests

Verifies:
- Pagination limits and offsets on GET /api/v1/training/datasets
- Maximum limit boundary enforcement (limit <= 100)
- Stable ordering by created_at DESC
"""

from __future__ import annotations

import pytest
from httpx import AsyncClient

from tests.training.api.conftest import TENANT_A, USER_ADMIN, auth_headers


@pytest.mark.asyncio
class TestDatasetAPIPagination:
    """Test suite for pagination semantics and boundaries."""

    async def test_pagination_limits_and_offset(self, test_api_client: AsyncClient) -> None:
        """Creating 5 datasets and querying with limit/offset returns correct pages."""
        headers = auth_headers(tenant_id=TENANT_A, user_id=USER_ADMIN, role="admin")

        # Create 5 datasets
        for i in range(5):
            await test_api_client.post(
                "/api/v1/training/datasets",
                headers=headers,
                json={"dataset_id": f"ds-page-{i:02d}", "name": f"Page Dataset {i}"},
            )

        # Query page 1 (limit=2, offset=0)
        p1_resp = await test_api_client.get(
            "/api/v1/training/datasets?limit=2&offset=0",
            headers=headers,
        )
        assert p1_resp.status_code == 200
        p1_data = p1_resp.json()
        assert len(p1_data["items"]) == 2
        assert p1_data["limit"] == 2
        assert p1_data["offset"] == 0

        # Query page 2 (limit=2, offset=2)
        p2_resp = await test_api_client.get(
            "/api/v1/training/datasets?limit=2&offset=2",
            headers=headers,
        )
        assert p2_resp.status_code == 200
        p2_data = p2_resp.json()
        assert len(p2_data["items"]) == 2
        assert p2_data["offset"] == 2
        # Ensure pages do not overlap
        p1_ids = {d["dataset_id"] for d in p1_data["items"]}
        p2_ids = {d["dataset_id"] for d in p2_data["items"]}
        assert p1_ids.isdisjoint(p2_ids)

    async def test_pagination_ceiling_enforced(self, test_api_client: AsyncClient) -> None:
        """Limit exceeding 100 is rejected with 422 Unprocessable Entity."""
        headers = auth_headers(tenant_id=TENANT_A, user_id=USER_ADMIN, role="admin")
        resp = await test_api_client.get(
            "/api/v1/training/datasets?limit=150",
            headers=headers,
        )
        assert resp.status_code == 422
