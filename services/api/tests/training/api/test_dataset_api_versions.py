"""
AegisAI — Dataset Versions Listing & Detail API Tests

Verifies:
- GET /api/v1/training/datasets/{id}/versions lists versions
- GET /api/v1/training/datasets/{id}/versions/{version} returns detailed metadata
- Zero raw server disk paths exposed in storage_uri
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
class TestDatasetAPIVersions:
    """Test suite for version listing and detailed metadata retrieval."""

    async def test_get_version_detail_sanitizes_storage_uri(
        self, test_api_client: AsyncClient
    ) -> None:
        """Detailed version retrieval must return sanitized storage URI."""
        headers = auth_headers(tenant_id=TENANT_A, user_id=USER_ADMIN, role="admin")
        ds_id = "ds-version-detail"

        # 1. Create dataset & upload version
        await test_api_client.post(
            "/api/v1/training/datasets",
            headers=headers,
            json={"dataset_id": ds_id, "name": "Version Detail Test"},
        )
        files = {"file": ("data.jsonl", io.BytesIO(sample_valid_jsonl()), "application/jsonlines")}
        await test_api_client.post(
            f"/api/v1/training/datasets/{ds_id}/versions?version=1.0.0",
            headers=headers,
            files=files,
        )

        # 2. Retrieve version detail
        resp = await test_api_client.get(
            f"/api/v1/training/datasets/{ds_id}/versions/1.0.0",
            headers=headers,
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["dataset_id"] == ds_id
        assert data["version"] == "1.0.0"
        assert data["status"] == "APPROVED"
        assert "storage_uri" in data
        # Ensure no raw Windows/Unix host paths leaked
        assert "E:\\" not in data["storage_uri"]
        assert "/tmp/" not in data["storage_uri"]
        assert "aegis_ds_upload" not in data["storage_uri"]
        assert data["storage_uri"] == f"datasets/{ds_id}/1.0.0.jsonl"
        assert "validation_summary" in data

    async def test_list_versions_success(self, test_api_client: AsyncClient) -> None:
        """Listing versions returns paginated list ordered by creation."""
        headers = auth_headers(tenant_id=TENANT_A, user_id=USER_ADMIN, role="admin")
        ds_id = "ds-list-versions"

        await test_api_client.post(
            "/api/v1/training/datasets",
            headers=headers,
            json={"dataset_id": ds_id, "name": "List Versions Test"},
        )
        # Upload v1.0.0
        files1 = {"file": ("data.jsonl", io.BytesIO(sample_valid_jsonl()), "application/jsonlines")}
        await test_api_client.post(
            f"/api/v1/training/datasets/{ds_id}/versions?version=1.0.0",
            headers=headers,
            files=files1,
        )
        # Upload v2.0.0
        files2 = {"file": ("data.jsonl", io.BytesIO(sample_valid_jsonl()), "application/jsonlines")}
        await test_api_client.post(
            f"/api/v1/training/datasets/{ds_id}/versions?version=2.0.0",
            headers=headers,
            files=files2,
        )

        resp = await test_api_client.get(
            f"/api/v1/training/datasets/{ds_id}/versions",
            headers=headers,
        )
        assert resp.status_code == 200
        items = resp.json()["items"]
        assert len(items) == 2
        versions = [v["version"] for v in items]
        assert "1.0.0" in versions
        assert "2.0.0" in versions
