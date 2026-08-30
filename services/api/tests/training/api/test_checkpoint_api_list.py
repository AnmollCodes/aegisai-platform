"""
AegisAI — Phase 8.7.3 Checkpoint List API Test Suite

Tests GET /api/v1/training/jobs/{job_id}/checkpoints:
- Pagination (limit, offset)
- Tenant isolation & cross-tenant access prevention
- RBAC permissions (viewer, member, operator, admin)
- Response sanitization (no internal storage paths or worker secrets)
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
from httpx import AsyncClient

from tests.training.api.conftest import (
    TENANT_A,
    TENANT_B,
    USER_ADMIN,
    USER_VIEWER,
    auth_headers,
)

if TYPE_CHECKING:
    from tests.training.api.conftest import InMemoryArtifactStore


@pytest.mark.asyncio
class TestCheckpointAPIList:
    """Test suite for GET /api/v1/training/jobs/{job_id}/checkpoints."""

    async def _setup_job_and_checkpoints(
        self,
        client: AsyncClient,
        artifact_store: InMemoryArtifactStore,
        job_id: str = "job_list_01",
        tenant_id: str = TENANT_A,
        count: int = 3,
    ) -> list[str]:
        # 1. Create parent dataset and version
        ds_id = f"ds_{job_id}"
        headers_admin = auth_headers(tenant_id=tenant_id, user_id=USER_ADMIN, role="admin")
        await client.post(
            "/api/v1/training/datasets",
            headers=headers_admin,
            json={"dataset_id": ds_id, "name": "Dataset"},
        )
        from tests.training.api.conftest import sample_valid_jsonl

        await client.post(
            f"/api/v1/training/datasets/{ds_id}/versions",
            headers=headers_admin,
            params={"version": "1.0.0"},
            files={"file": ("train.jsonl", sample_valid_jsonl(), "application/jsonl")},
        )
        await client.post(
            f"/api/v1/training/datasets/{ds_id}/versions/1.0.0/approve",
            headers=headers_admin,
        )

        # 2. Submit training job
        await client.post(
            "/api/v1/training/jobs",
            headers=headers_admin,
            json={
                "job_id": job_id,
                "dataset_id": ds_id,
                "dataset_version": "1.0.0",
                "base_model_id": "base-model",
                "target_model_name": "target",
            },
        )

        # 3. Create checkpoints in store
        checkpoint_ids = []
        for i in range(1, count + 1):
            cid = f"chk_{job_id}_{i:03d}"
            checkpoint_ids.append(cid)
            await artifact_store.create_checkpoint(
                None,
                checkpoint_id=cid,
                job_id=job_id,
                tenant_id=tenant_id,
                step=i * 100,
                epoch=float(i),
                storage_uri=f"E:\\AegisAI\\artifacts\\{tenant_id}\\{job_id}\\{cid}",
                manifest_sha256=f"manifest_sha_{i:04d}",
                overall_sha256=f"overall_sha_{i:04d}",
                is_final=(i == count),
                status="REGISTERED",
                training_loss=0.5 / i,
                validation_loss=0.6 / i,
            )
        return checkpoint_ids

    async def test_list_checkpoints_for_job_success(
        self, test_api_client: AsyncClient, artifact_store: InMemoryArtifactStore
    ) -> None:
        """Lists checkpoints for a job with correct step ordering and sanitization."""
        job_id = "job_list_success"
        cids = await self._setup_job_and_checkpoints(
            test_api_client, artifact_store, job_id=job_id, count=3
        )

        headers = auth_headers(tenant_id=TENANT_A, user_id=USER_ADMIN, role="admin")
        resp = await test_api_client.get(
            f"/api/v1/training/jobs/{job_id}/checkpoints", headers=headers
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["total"] == 3
        assert len(data["items"]) == 3
        assert [item["checkpoint_id"] for item in data["items"]] == cids
        assert data["items"][0]["step"] == 100
        assert data["items"][1]["step"] == 200
        assert data["items"][2]["step"] == 300
        assert data["items"][2]["is_final"] is True

        # Verify response privacy: storage_uri is NOT present
        for item in data["items"]:
            assert "storage_uri" not in item
            assert "worker_id" not in item
            assert "lease_token" not in item

    async def test_list_checkpoints_pagination(
        self, test_api_client: AsyncClient, artifact_store: InMemoryArtifactStore
    ) -> None:
        """Pagination limit and offset correctly partition the checkpoint items."""
        job_id = "job_list_pagination"
        await self._setup_job_and_checkpoints(
            test_api_client, artifact_store, job_id=job_id, count=5
        )

        headers = auth_headers(tenant_id=TENANT_A, user_id=USER_ADMIN, role="admin")
        # Page 1: limit 2, offset 0
        resp1 = await test_api_client.get(
            f"/api/v1/training/jobs/{job_id}/checkpoints?limit=2&offset=0", headers=headers
        )
        assert resp1.status_code == 200
        data1 = resp1.json()
        assert data1["total"] == 5
        assert len(data1["items"]) == 2
        assert data1["items"][0]["step"] == 100
        assert data1["items"][1]["step"] == 200

        # Page 2: limit 2, offset 2
        resp2 = await test_api_client.get(
            f"/api/v1/training/jobs/{job_id}/checkpoints?limit=2&offset=2", headers=headers
        )
        assert resp2.status_code == 200
        data2 = resp2.json()
        assert data2["total"] == 5
        assert len(data2["items"]) == 2
        assert data2["items"][0]["step"] == 300
        assert data2["items"][1]["step"] == 400

    async def test_list_checkpoints_foreign_job_returns_404(
        self, test_api_client: AsyncClient, artifact_store: InMemoryArtifactStore
    ) -> None:
        """Tenant B listing checkpoints for Tenant A's job returns 404."""
        job_id = "job_list_foreign"
        await self._setup_job_and_checkpoints(
            test_api_client, artifact_store, job_id=job_id, tenant_id=TENANT_A, count=2
        )

        headers_b = auth_headers(tenant_id=TENANT_B, user_id=USER_ADMIN, role="admin")
        resp = await test_api_client.get(
            f"/api/v1/training/jobs/{job_id}/checkpoints", headers=headers_b
        )
        assert resp.status_code == 404

    async def test_list_checkpoints_nonexistent_job_returns_404(
        self, test_api_client: AsyncClient
    ) -> None:
        """Listing checkpoints for a non-existent job_id returns 404."""
        headers = auth_headers(tenant_id=TENANT_A, user_id=USER_ADMIN, role="admin")
        resp = await test_api_client.get(
            "/api/v1/training/jobs/nonexistent_job/checkpoints", headers=headers
        )
        assert resp.status_code == 404

    async def test_list_checkpoints_viewer_role_allowed(
        self, test_api_client: AsyncClient, artifact_store: InMemoryArtifactStore
    ) -> None:
        """Viewer role is authorized to list checkpoints."""
        job_id = "job_list_viewer"
        await self._setup_job_and_checkpoints(
            test_api_client, artifact_store, job_id=job_id, count=1
        )

        headers_viewer = auth_headers(tenant_id=TENANT_A, user_id=USER_VIEWER, role="viewer")
        resp = await test_api_client.get(
            f"/api/v1/training/jobs/{job_id}/checkpoints", headers=headers_viewer
        )
        assert resp.status_code == 200
        assert len(resp.json()["items"]) == 1

    async def test_list_checkpoints_unauthenticated_returns_401(
        self, test_api_client: AsyncClient
    ) -> None:
        """Unauthenticated request to list checkpoints returns 401."""
        resp = await test_api_client.get(
            "/api/v1/training/jobs/job_any/checkpoints",
            headers={"Authorization": "Bearer invalid"},
        )
        assert resp.status_code == 401
