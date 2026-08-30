"""
AegisAI — Phase 8.7.3 Checkpoint Detail API Test Suite

Tests GET /api/v1/training/checkpoints/{checkpoint_id}:
- Retrieval of checkpoint metadata and per-file manifest summaries
- Multi-tenant isolation (foreign tenant returns 404)
- RBAC permissions (viewer, member, operator, admin)
- Absolute path scrubbing & zero secret leakage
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
class TestCheckpointAPIDetail:
    """Test suite for GET /api/v1/training/checkpoints/{checkpoint_id}."""

    async def _setup_checkpoint_with_files(
        self,
        artifact_store: InMemoryArtifactStore,
        checkpoint_id: str = "chk_detail_01",
        job_id: str = "job_detail_01",
        tenant_id: str = TENANT_A,
    ) -> None:
        await artifact_store.create_checkpoint(
            None,
            checkpoint_id=checkpoint_id,
            job_id=job_id,
            tenant_id=tenant_id,
            step=500,
            epoch=5.0,
            storage_uri=f"E:\\AegisAI\\cas\\{tenant_id}\\{job_id}\\{checkpoint_id}",
            manifest_sha256="abc123manifestsha",
            overall_sha256="def456overallsha",
            is_final=True,
            status="REGISTERED",
            training_loss=0.125,
            validation_loss=0.150,
        )
        await artifact_store.persist_file_metadata(
            None,
            checkpoint_id=checkpoint_id,
            relative_path="adapter_config.json",
            sha256="config_sha_123",
            size_bytes=450,
            is_safetensors=False,
        )
        await artifact_store.persist_file_metadata(
            None,
            checkpoint_id=checkpoint_id,
            relative_path="adapter_model.safetensors",
            sha256="weights_sha_456",
            size_bytes=1048576,
            is_safetensors=True,
        )

    async def test_get_checkpoint_detail_success(
        self, test_api_client: AsyncClient, artifact_store: InMemoryArtifactStore
    ) -> None:
        """Retrieves checkpoint detail and public file manifest."""
        cid = "chk_detail_success"
        await self._setup_checkpoint_with_files(artifact_store, checkpoint_id=cid)

        headers = auth_headers(tenant_id=TENANT_A, user_id=USER_ADMIN, role="admin")
        resp = await test_api_client.get(f"/api/v1/training/checkpoints/{cid}", headers=headers)
        assert resp.status_code == 200
        data = resp.json()

        assert data["checkpoint_id"] == cid
        assert data["job_id"] == "job_detail_01"
        assert data["tenant_id"] == TENANT_A
        assert data["step"] == 500
        assert data["epoch"] == 5.0
        assert data["status"] == "REGISTERED"
        assert data["is_final"] is True
        assert data["training_loss"] == 0.125
        assert data["validation_loss"] == 0.150

        # Verify files list
        assert len(data["files"]) == 2
        file_map = {f["relative_path"]: f for f in data["files"]}
        assert "adapter_config.json" in file_map
        assert "adapter_model.safetensors" in file_map
        assert file_map["adapter_model.safetensors"]["is_safetensors"] is True
        assert file_map["adapter_model.safetensors"]["size_bytes"] == 1048576

    async def test_get_checkpoint_detail_foreign_tenant_returns_404(
        self, test_api_client: AsyncClient, artifact_store: InMemoryArtifactStore
    ) -> None:
        """Tenant B attempting to access Tenant A's checkpoint receives 404."""
        cid = "chk_detail_foreign"
        await self._setup_checkpoint_with_files(
            artifact_store, checkpoint_id=cid, tenant_id=TENANT_A
        )

        headers_b = auth_headers(tenant_id=TENANT_B, user_id=USER_ADMIN, role="admin")
        resp = await test_api_client.get(f"/api/v1/training/checkpoints/{cid}", headers=headers_b)
        assert resp.status_code == 404

    async def test_get_checkpoint_detail_nonexistent_returns_404(
        self, test_api_client: AsyncClient
    ) -> None:
        """Querying a nonexistent checkpoint_id returns 404."""
        headers = auth_headers(tenant_id=TENANT_A, user_id=USER_ADMIN, role="admin")
        resp = await test_api_client.get(
            "/api/v1/training/checkpoints/chk_nonexistent_999", headers=headers
        )
        assert resp.status_code == 404

    async def test_get_checkpoint_detail_viewer_role_allowed(
        self, test_api_client: AsyncClient, artifact_store: InMemoryArtifactStore
    ) -> None:
        """Viewer role is authorized to view checkpoint details."""
        cid = "chk_detail_viewer"
        await self._setup_checkpoint_with_files(artifact_store, checkpoint_id=cid)

        headers_viewer = auth_headers(tenant_id=TENANT_A, user_id=USER_VIEWER, role="viewer")
        resp = await test_api_client.get(
            f"/api/v1/training/checkpoints/{cid}", headers=headers_viewer
        )
        assert resp.status_code == 200
        assert resp.json()["checkpoint_id"] == cid

    async def test_get_checkpoint_detail_sanitizes_paths_and_secrets(
        self, test_api_client: AsyncClient, artifact_store: InMemoryArtifactStore
    ) -> None:
        """Detail response never exposes raw file system paths or worker secrets."""
        cid = "chk_detail_privacy"
        await self._setup_checkpoint_with_files(artifact_store, checkpoint_id=cid)

        headers = auth_headers(tenant_id=TENANT_A, user_id=USER_ADMIN, role="admin")
        resp = await test_api_client.get(f"/api/v1/training/checkpoints/{cid}", headers=headers)
        assert resp.status_code == 200
        data = resp.json()

        assert "storage_uri" not in data
        assert "worker_id" not in data
        assert "worker_pid" not in data
        assert "lease_token" not in data
        for f in data["files"]:
            assert "absolute_path" not in f
            assert "storage_uri" not in f
            assert "disk_path" not in f
