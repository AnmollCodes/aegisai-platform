"""
AegisAI — Multi-Tenant Isolation Tests for Dataset APIs

Verifies:
- Strict cross-tenant isolation on all dataset queries and mutations
- Foreign dataset and version accesses return 404 Not Found (zero existence leakage)
- Tenant B cannot view, upload, list, or approve Tenant A's dataset versions
"""

from __future__ import annotations

import io

import pytest
from httpx import AsyncClient

from tests.training.api.conftest import (
    TENANT_A,
    TENANT_B,
    USER_ADMIN,
    auth_headers,
    sample_valid_jsonl,
)


@pytest.mark.asyncio
class TestDatasetAPITenantIsolation:
    """Test suite for strict multi-tenant data isolation."""

    async def test_cross_tenant_isolation_full_flow(self, test_api_client: AsyncClient) -> None:
        """Tenant B must be completely isolated from Tenant A's datasets and versions."""
        hdrs_a = auth_headers(tenant_id=TENANT_A, user_id=USER_ADMIN, role="admin")
        hdrs_b = auth_headers(tenant_id=TENANT_B, user_id=USER_ADMIN, role="admin")

        # 1. Tenant A creates dataset and uploads version
        ds_id = "tenant-a-dataset"
        c_resp = await test_api_client.post(
            "/api/v1/training/datasets",
            headers=hdrs_a,
            json={"dataset_id": ds_id, "name": "Tenant A Secret Data"},
        )
        assert c_resp.status_code == 201

        files = {
            "file": ("dataset.jsonl", io.BytesIO(sample_valid_jsonl()), "application/jsonlines")
        }
        u_resp = await test_api_client.post(
            f"/api/v1/training/datasets/{ds_id}/versions?version=1.0.0",
            headers=hdrs_a,
            files=files,
        )
        assert u_resp.status_code == 201

        # 2. Tenant B attempts to retrieve Tenant A's dataset -> 404 Not Found
        get_resp = await test_api_client.get(
            f"/api/v1/training/datasets/{ds_id}",
            headers=hdrs_b,
        )
        assert get_resp.status_code == 404
        assert get_resp.json()["error"]["code"] == "NOT_FOUND"

        # 3. Tenant B attempts to upload version to Tenant A's dataset -> 404 Not Found
        files_b = {
            "file": ("dataset.jsonl", io.BytesIO(sample_valid_jsonl()), "application/jsonlines")
        }
        up_b_resp = await test_api_client.post(
            f"/api/v1/training/datasets/{ds_id}/versions?version=2.0.0",
            headers=hdrs_b,
            files=files_b,
        )
        assert up_b_resp.status_code == 404
        assert up_b_resp.json()["error"]["code"] == "NOT_FOUND"

        # 4. Tenant B attempts to list versions of Tenant A's dataset -> 404 Not Found
        lv_b_resp = await test_api_client.get(
            f"/api/v1/training/datasets/{ds_id}/versions",
            headers=hdrs_b,
        )
        assert lv_b_resp.status_code == 404

        # 5. Tenant B attempts to get details of Tenant A's version -> 404 Not Found
        gv_b_resp = await test_api_client.get(
            f"/api/v1/training/datasets/{ds_id}/versions/1.0.0",
            headers=hdrs_b,
        )
        assert gv_b_resp.status_code == 404

        # 6. Tenant B attempts to approve Tenant A's version -> 404 Not Found
        appr_b_resp = await test_api_client.post(
            f"/api/v1/training/datasets/{ds_id}/versions/1.0.0/approve",
            headers=hdrs_b,
        )
        assert appr_b_resp.status_code == 404

        # 7. Tenant B lists all datasets -> Empty list (does not see Tenant A)
        list_b_resp = await test_api_client.get(
            "/api/v1/training/datasets",
            headers=hdrs_b,
        )
        assert list_b_resp.status_code == 200
        items_b = list_b_resp.json()["items"]
        assert len(items_b) == 0
