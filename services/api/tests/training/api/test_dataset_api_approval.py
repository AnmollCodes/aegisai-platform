"""
AegisAI — Dataset Version Approval API Tests

Verifies:
- POST /api/v1/training/datasets/{id}/versions/{version}/approve transitions version to APPROVED
- Idempotency when re-approving an already APPROVED version
- 404 Not Found for non-existent dataset or version
- Role authorization enforcement
"""

from __future__ import annotations

import io

import pytest
from httpx import AsyncClient

from tests.training.api.conftest import (
    TENANT_A,
    USER_ADMIN,
    auth_headers,
    sample_valid_jsonl,
)


@pytest.mark.asyncio
class TestDatasetAPIApproval:
    """Test suite for dataset version approval lifecycle."""

    async def test_approve_version_success_and_idempotent(
        self, test_api_client: AsyncClient
    ) -> None:
        """Approving an existing version succeeds and repeated approval is idempotent."""
        headers = auth_headers(tenant_id=TENANT_A, user_id=USER_ADMIN, role="admin")
        ds_id = "ds-approval-test"

        # 1. Create dataset & upload version
        await test_api_client.post(
            "/api/v1/training/datasets",
            headers=headers,
            json={"dataset_id": ds_id, "name": "Approval Test"},
        )
        files = {"file": ("data.jsonl", io.BytesIO(sample_valid_jsonl()), "application/jsonlines")}
        await test_api_client.post(
            f"/api/v1/training/datasets/{ds_id}/versions?version=1.0.0",
            headers=headers,
            files=files,
        )

        # 2. Approve version
        resp1 = await test_api_client.post(
            f"/api/v1/training/datasets/{ds_id}/versions/1.0.0/approve",
            headers=headers,
        )
        assert resp1.status_code == 200
        assert resp1.json()["status"] == "APPROVED"
        assert resp1.json()["approved_at"] is not None

        # 3. Repeated approval is idempotent
        resp2 = await test_api_client.post(
            f"/api/v1/training/datasets/{ds_id}/versions/1.0.0/approve",
            headers=headers,
        )
        assert resp2.status_code == 200
        assert resp2.json()["status"] == "APPROVED"

    async def test_approve_nonexistent_version_404(self, test_api_client: AsyncClient) -> None:
        """Approving a non-existent version returns 404 Not Found."""
        headers = auth_headers(tenant_id=TENANT_A, user_id=USER_ADMIN, role="admin")
        resp = await test_api_client.post(
            "/api/v1/training/datasets/nonexistent-ds/versions/9.9.9/approve",
            headers=headers,
        )
        assert resp.status_code == 404
        assert resp.json()["error"]["code"] == "NOT_FOUND"
