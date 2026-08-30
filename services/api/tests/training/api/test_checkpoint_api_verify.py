"""
AegisAI — Phase 8.7.3 Checkpoint Verify API Test Suite

Tests POST /api/v1/training/checkpoints/{checkpoint_id}/verify:
- Cryptographic SHA-256 CAS verification delegation to ArtifactStore
- RBAC permissions (admin & operator allowed, viewer & member rejected with 403)
- Verification failure handling (corrupted file, altered manifest, missing file -> 409 Conflict)
- State preservation (no silent corruption of historical database records)
- Idempotent repeated verification
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING
from unittest.mock import patch

import pytest
from httpx import AsyncClient

from tests.training.api.conftest import (
    TENANT_A,
    TENANT_B,
    USER_ADMIN,
    USER_MEMBER,
    USER_VIEWER,
    auth_headers,
    create_mock_checkpoint_artifact,
)

if TYPE_CHECKING:
    from tests.training.api.conftest import InMemoryArtifactStore


@pytest.mark.asyncio
class TestCheckpointAPIVerify:
    """Test suite for POST /api/v1/training/checkpoints/{checkpoint_id}/verify."""

    @pytest.fixture()
    def artifact_env(self, tmp_path: Path) -> tuple[Path, str, str, str]:
        """Creates a real temporary artifact root and physical checkpoint directory."""
        root = tmp_path.resolve()
        job_id = "job_verify_01"
        cid = "chk_verify_01"
        chk_dir = root / TENANT_A.replace("-", "_") / job_id / cid

        manifest_sha, overall_sha = create_mock_checkpoint_artifact(
            chk_dir, artifact_id=cid, job_id=job_id, tenant_id=TENANT_A
        )
        return root, cid, manifest_sha, str(chk_dir)

    async def test_verify_checkpoint_success(
        self,
        test_api_client: AsyncClient,
        artifact_store: InMemoryArtifactStore,
        artifact_env: tuple[Path, str, str, str],
    ) -> None:
        """Physical SafeTensors checkpoint passes cryptographic verification."""
        root, cid, manifest_sha, chk_path = artifact_env

        await artifact_store.create_checkpoint(
            None,
            checkpoint_id=cid,
            job_id="job_verify_01",
            tenant_id=TENANT_A,
            step=100,
            epoch=1.0,
            storage_uri=chk_path,
            manifest_sha256=manifest_sha,
            overall_sha256="overall_sha",
            status="CREATED",
        )

        from aegisai.training.artifacts.store import LocalFilesystemArtifactStore

        real_store = LocalFilesystemArtifactStore(root=root)

        with patch.object(
            LocalFilesystemArtifactStore, "verify_artifact", real_store.verify_artifact
        ):
            headers = auth_headers(tenant_id=TENANT_A, user_id=USER_ADMIN, role="admin")
            resp = await test_api_client.post(
                f"/api/v1/training/checkpoints/{cid}/verify", headers=headers
            )
            assert resp.status_code == 200
            data = resp.json()
            assert data["checkpoint_id"] == cid
            assert data["verified"] is True
            assert data["status"] == "VERIFIED"
            assert data["manifest_sha256"] == manifest_sha
            assert data["verified_at"] is not None

    async def test_verify_checkpoint_rbac_permissions(
        self,
        test_api_client: AsyncClient,
        artifact_store: InMemoryArtifactStore,
        artifact_env: tuple[Path, str, str, str],
    ) -> None:
        """Viewer and Member roles are forbidden (403); Operator and Admin are allowed (200)."""
        root, cid, manifest_sha, chk_path = artifact_env

        await artifact_store.create_checkpoint(
            None,
            checkpoint_id=cid,
            job_id="job_verify_01",
            tenant_id=TENANT_A,
            step=100,
            epoch=1.0,
            storage_uri=chk_path,
            manifest_sha256=manifest_sha,
            overall_sha256="overall_sha",
            status="CREATED",
        )

        from aegisai.training.artifacts.store import LocalFilesystemArtifactStore

        real_store = LocalFilesystemArtifactStore(root=root)

        with patch.object(
            LocalFilesystemArtifactStore, "verify_artifact", real_store.verify_artifact
        ):
            # 1. Viewer -> 403
            headers_viewer = auth_headers(tenant_id=TENANT_A, user_id=USER_VIEWER, role="viewer")
            resp_v = await test_api_client.post(
                f"/api/v1/training/checkpoints/{cid}/verify", headers=headers_viewer
            )
            assert resp_v.status_code == 403

            # 2. Member -> 403
            headers_member = auth_headers(tenant_id=TENANT_A, user_id=USER_MEMBER, role="member")
            resp_m = await test_api_client.post(
                f"/api/v1/training/checkpoints/{cid}/verify", headers=headers_member
            )
            assert resp_m.status_code == 403

            # 3. Operator -> 200
            headers_operator = auth_headers(
                tenant_id=TENANT_A, user_id="operator-001", role="operator"
            )
            resp_o = await test_api_client.post(
                f"/api/v1/training/checkpoints/{cid}/verify", headers=headers_operator
            )
            assert resp_o.status_code == 200
            assert resp_o.json()["verified"] is True

    async def test_verify_checkpoint_corrupted_file_returns_409(
        self,
        test_api_client: AsyncClient,
        artifact_store: InMemoryArtifactStore,
        artifact_env: tuple[Path, str, str, str],
    ) -> None:
        """Tampered file on disk causes verification failure (409 Conflict)."""
        root, cid, manifest_sha, chk_path = artifact_env

        await artifact_store.create_checkpoint(
            None,
            checkpoint_id=cid,
            job_id="job_verify_01",
            tenant_id=TENANT_A,
            step=100,
            epoch=1.0,
            storage_uri=chk_path,
            manifest_sha256=manifest_sha,
            overall_sha256="overall_sha",
            status="REGISTERED",
        )

        # Tamper with file on disk
        target_file = Path(chk_path) / "adapter_config.json"
        target_file.write_bytes(b'{"tampered": true}')

        from aegisai.training.artifacts.store import LocalFilesystemArtifactStore

        real_store = LocalFilesystemArtifactStore(root=root)

        with patch.object(
            LocalFilesystemArtifactStore, "verify_artifact", real_store.verify_artifact
        ):
            headers = auth_headers(tenant_id=TENANT_A, user_id=USER_ADMIN, role="admin")
            resp = await test_api_client.post(
                f"/api/v1/training/checkpoints/{cid}/verify", headers=headers
            )
            assert resp.status_code == 409
            assert "Verification failed" in resp.json()["error"]["message"]

        # Historical state must NOT be silently mutated or corrupted
        chk = await artifact_store.get_checkpoint(None, tenant_id=TENANT_A, checkpoint_id=cid)
        assert chk is not None
        assert chk.status == "REGISTERED"

    async def test_verify_checkpoint_missing_manifest_returns_404(
        self,
        test_api_client: AsyncClient,
        artifact_store: InMemoryArtifactStore,
        artifact_env: tuple[Path, str, str, str],
    ) -> None:
        """Missing manifest.json triggers artifact not found (404 Not Found)."""
        root, cid, manifest_sha, chk_path = artifact_env

        await artifact_store.create_checkpoint(
            None,
            checkpoint_id=cid,
            job_id="job_verify_01",
            tenant_id=TENANT_A,
            step=100,
            epoch=1.0,
            storage_uri=chk_path,
            manifest_sha256=manifest_sha,
            overall_sha256="overall_sha",
            status="CREATED",
        )

        # Remove manifest.json
        (Path(chk_path) / "manifest.json").unlink()

        from aegisai.training.artifacts.store import LocalFilesystemArtifactStore

        real_store = LocalFilesystemArtifactStore(root=root)

        with patch.object(
            LocalFilesystemArtifactStore, "verify_artifact", real_store.verify_artifact
        ):
            headers = auth_headers(tenant_id=TENANT_A, user_id=USER_ADMIN, role="admin")
            resp = await test_api_client.post(
                f"/api/v1/training/checkpoints/{cid}/verify", headers=headers
            )
            assert resp.status_code == 404

    async def test_verify_checkpoint_foreign_tenant_returns_404(
        self,
        test_api_client: AsyncClient,
        artifact_store: InMemoryArtifactStore,
        artifact_env: tuple[Path, str, str, str],
    ) -> None:
        """Tenant B cannot trigger verification on Tenant A's checkpoint (404)."""
        root, cid, manifest_sha, chk_path = artifact_env

        await artifact_store.create_checkpoint(
            None,
            checkpoint_id=cid,
            job_id="job_verify_01",
            tenant_id=TENANT_A,
            step=100,
            epoch=1.0,
            storage_uri=chk_path,
            manifest_sha256=manifest_sha,
            overall_sha256="overall_sha",
            status="CREATED",
        )

        headers_b = auth_headers(tenant_id=TENANT_B, user_id=USER_ADMIN, role="admin")
        resp = await test_api_client.post(
            f"/api/v1/training/checkpoints/{cid}/verify", headers=headers_b
        )
        assert resp.status_code == 404

    async def test_verify_checkpoint_idempotent(
        self,
        test_api_client: AsyncClient,
        artifact_store: InMemoryArtifactStore,
        artifact_env: tuple[Path, str, str, str],
    ) -> None:
        """Consecutive verify calls safely succeed and return status 200."""
        root, cid, manifest_sha, chk_path = artifact_env

        await artifact_store.create_checkpoint(
            None,
            checkpoint_id=cid,
            job_id="job_verify_01",
            tenant_id=TENANT_A,
            step=100,
            epoch=1.0,
            storage_uri=chk_path,
            manifest_sha256=manifest_sha,
            overall_sha256="overall_sha",
            status="CREATED",
        )

        from aegisai.training.artifacts.store import LocalFilesystemArtifactStore

        real_store = LocalFilesystemArtifactStore(root=root)

        with patch.object(
            LocalFilesystemArtifactStore, "verify_artifact", real_store.verify_artifact
        ):
            headers = auth_headers(tenant_id=TENANT_A, user_id=USER_ADMIN, role="admin")
            for _ in range(3):
                resp = await test_api_client.post(
                    f"/api/v1/training/checkpoints/{cid}/verify", headers=headers
                )
                assert resp.status_code == 200
                assert resp.json()["verified"] is True
