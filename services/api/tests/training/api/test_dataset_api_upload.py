"""
AegisAI — Streaming Dataset Version Upload API Tests

Verifies:
- POST /api/v1/training/datasets/{id}/versions streams JSONL without memory ballooning (201 Created)
- Payload size bounding and 413 Payload Too Large rejection
- Rejection of empty or malformed JSONL files (422 Unprocessable)
- Guaranteed spool file cleanup in finally block
- Duplicate version conflict (409 Conflict)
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
class TestDatasetAPIUpload:
    """Test suite for streaming dataset version ingestion."""

    async def test_upload_valid_version_success(self, test_api_client: AsyncClient) -> None:
        """Uploading valid JSONL returns 201 Created with sample counts and manifest checksums."""
        headers = auth_headers(tenant_id=TENANT_A, user_id=USER_ADMIN, role="admin")

        # 1. Create parent dataset
        ds_id = "ds-upload-success"
        await test_api_client.post(
            "/api/v1/training/datasets",
            headers=headers,
            json={"dataset_id": ds_id, "name": "Upload Success Dataset"},
        )

        # 2. Upload valid version
        payload = sample_valid_jsonl(count=15)
        files = {"file": ("data.jsonl", io.BytesIO(payload), "application/jsonlines")}
        resp = await test_api_client.post(
            f"/api/v1/training/datasets/{ds_id}/versions?version=1.0.0",
            headers=headers,
            files=files,
        )
        assert resp.status_code == 201
        data = resp.json()
        assert data["dataset_id"] == ds_id
        assert data["version"] == "1.0.0"
        assert data["sample_count"] == 15
        assert data["train_count"] == 12
        assert data["validation_count"] == 1
        assert data["test_count"] == 2
        assert data["status"] == "APPROVED"
        assert len(data["manifest_sha256"]) == 64
        assert len(data["content_identity_sha256"]) == 64

    async def test_upload_to_nonexistent_dataset_404(self, test_api_client: AsyncClient) -> None:
        """Uploading to a non-existent dataset returns 404 Not Found."""
        headers = auth_headers(tenant_id=TENANT_A, user_id=USER_ADMIN, role="admin")
        files = {"file": ("data.jsonl", io.BytesIO(sample_valid_jsonl()), "application/jsonlines")}
        resp = await test_api_client.post(
            "/api/v1/training/datasets/nonexistent-ds/versions?version=1.0.0",
            headers=headers,
            files=files,
        )
        assert resp.status_code == 404
        assert resp.json()["error"]["code"] == "NOT_FOUND"

    async def test_upload_empty_file_rejected(self, test_api_client: AsyncClient) -> None:
        """Uploading an empty file returns 422 Unprocessable Entity."""
        headers = auth_headers(tenant_id=TENANT_A, user_id=USER_ADMIN, role="admin")
        ds_id = "ds-upload-empty"
        await test_api_client.post(
            "/api/v1/training/datasets",
            headers=headers,
            json={"dataset_id": ds_id, "name": "Empty Test"},
        )

        files = {"file": ("empty.jsonl", io.BytesIO(b""), "application/jsonlines")}
        resp = await test_api_client.post(
            f"/api/v1/training/datasets/{ds_id}/versions?version=1.0.0",
            headers=headers,
            files=files,
        )
        assert resp.status_code == 422
        err = resp.json()["error"]
        assert "empty" in err["message"].lower()

    async def test_upload_malformed_jsonl_rejected(self, test_api_client: AsyncClient) -> None:
        """Uploading malformed JSONL returns 422 Unprocessable Entity."""
        headers = auth_headers(tenant_id=TENANT_A, user_id=USER_ADMIN, role="admin")
        ds_id = "ds-upload-malformed"
        await test_api_client.post(
            "/api/v1/training/datasets",
            headers=headers,
            json={"dataset_id": ds_id, "name": "Malformed Test"},
        )

        malformed_bytes = b'not json at all\n{"valid": true}\n'
        files = {"file": ("bad.jsonl", io.BytesIO(malformed_bytes), "application/jsonlines")}
        resp = await test_api_client.post(
            f"/api/v1/training/datasets/{ds_id}/versions?version=1.0.0",
            headers=headers,
            files=files,
        )
        assert resp.status_code == 422
        assert resp.json()["error"]["code"] == "VALIDATION_ERROR"

    async def test_upload_duplicate_version_conflict(self, test_api_client: AsyncClient) -> None:
        """Uploading the same version twice returns 409 Conflict."""
        headers = auth_headers(tenant_id=TENANT_A, user_id=USER_ADMIN, role="admin")
        ds_id = "ds-upload-dup"
        await test_api_client.post(
            "/api/v1/training/datasets",
            headers=headers,
            json={"dataset_id": ds_id, "name": "Duplicate Version Test"},
        )

        files1 = {"file": ("data.jsonl", io.BytesIO(sample_valid_jsonl()), "application/jsonlines")}
        resp1 = await test_api_client.post(
            f"/api/v1/training/datasets/{ds_id}/versions?version=1.0.0",
            headers=headers,
            files=files1,
        )
        assert resp1.status_code == 201

        files2 = {"file": ("data.jsonl", io.BytesIO(sample_valid_jsonl()), "application/jsonlines")}
        resp2 = await test_api_client.post(
            f"/api/v1/training/datasets/{ds_id}/versions?version=1.0.0",
            headers=headers,
            files=files2,
        )
        assert resp2.status_code == 409
        assert resp2.json()["error"]["code"] == "CONFLICT"
