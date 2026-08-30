"""
AegisAI — Phase 8.7.3 Checkpoint Security & Boundary Test Suite

Tests security controls on Checkpoint and Artifact endpoints:
- Injection & Path Traversal (Windows backslashes, UNC paths, null bytes, traversal sequences)
- Authentication & JWT token security (missing, expired, alg=none, missing claims)
- Tenant authority & X-Tenant-ID header spoofing defense
- RBAC boundary enforcement
- Secret scrubbing and response privacy across all endpoints
"""

from __future__ import annotations

import base64
import json
import time
from typing import TYPE_CHECKING
from unittest.mock import patch

import pytest
from httpx import AsyncClient
from jose import jwt

from aegisai.config import get_settings
from aegisai.training.artifacts.store import LocalFilesystemArtifactStore
from tests.training.api.conftest import (
    TENANT_A,
    TENANT_B,
    USER_ADMIN,
    auth_headers,
)

if TYPE_CHECKING:
    from tests.training.api.conftest import InMemoryArtifactStore, InMemoryJobStore


@pytest.mark.asyncio
class TestCheckpointAPISecurity:
    """Security, penetration, and boundary attack tests for Checkpoint endpoints."""

    async def _setup_checkpoint(
        self,
        artifact_store: InMemoryArtifactStore,
        job_store: InMemoryJobStore,
        checkpoint_id: str = "chk_sec_01",
        job_id: str = "job_sec_01",
        tenant_id: str = TENANT_A,
    ) -> None:
        await job_store.create_job(
            None,
            job_id=job_id,
            tenant_id=tenant_id,
            job_idempotency_hash="hash_" + job_id,
            dataset_id="ds_sec",
            dataset_version="1.0.0",
            base_model_id="base",
            target_model_name="target",
            baseline_model_id=None,
            configuration_checksum="cfg_sec",
            hyperparameters={},
            priority=100,
            requested_runtime_profile="standard",
            created_by=USER_ADMIN,
        )
        await artifact_store.create_checkpoint(
            None,
            checkpoint_id=checkpoint_id,
            job_id=job_id,
            tenant_id=tenant_id,
            step=100,
            epoch=1.0,
            storage_uri=f"E:\\AegisAI\\cas\\{tenant_id}\\{job_id}\\{checkpoint_id}",
            manifest_sha256="manifest_sec_sha",
            overall_sha256="overall_sec_sha",
            status="REGISTERED",
        )
        await artifact_store.persist_file_metadata(
            None,
            checkpoint_id=checkpoint_id,
            relative_path="adapter_config.json",
            sha256="sha_cfg",
            size_bytes=100,
        )

    async def test_path_traversal_in_checkpoint_id_rejected(
        self, test_api_client: AsyncClient
    ) -> None:
        """Path traversal string in checkpoint_id path parameter returns 404."""
        headers = auth_headers(tenant_id=TENANT_A, user_id=USER_ADMIN, role="admin")
        resp = await test_api_client.get(
            "/api/v1/training/checkpoints/..%2F..%2Fetc%2Fpasswd", headers=headers
        )
        assert resp.status_code == 404

    async def test_windows_traversal_in_checkpoint_id_rejected(
        self, test_api_client: AsyncClient
    ) -> None:
        """Windows backslash traversal in checkpoint_id returns 404."""
        headers = auth_headers(tenant_id=TENANT_A, user_id=USER_ADMIN, role="admin")
        resp = await test_api_client.get(
            "/api/v1/training/checkpoints/..%5C..%5CWindows%5CSystem32", headers=headers
        )
        assert resp.status_code == 404

    async def test_null_byte_in_checkpoint_id_rejected(self, test_api_client: AsyncClient) -> None:
        """Null byte injection in checkpoint_id returns 404."""
        headers = auth_headers(tenant_id=TENANT_A, user_id=USER_ADMIN, role="admin")
        resp = await test_api_client.get(
            "/api/v1/training/checkpoints/chk_valid%00_inject", headers=headers
        )
        assert resp.status_code == 404

    async def test_sql_injection_in_checkpoint_id_rejected(
        self, test_api_client: AsyncClient
    ) -> None:
        """SQL injection attempt in checkpoint_id is safely blocked (404)."""
        headers = auth_headers(tenant_id=TENANT_A, user_id=USER_ADMIN, role="admin")
        resp = await test_api_client.get(
            "/api/v1/training/checkpoints/chk_01%27%3B%20DROP%20TABLE%20checkpoints%3B--",
            headers=headers,
        )
        assert resp.status_code == 404

    async def test_expired_jwt_token_returns_401(self, test_api_client: AsyncClient) -> None:
        """Expired JWT token returns 401 Unauthorized."""
        settings = get_settings()
        payload = {
            "sub": "user_expired",
            "tenant_id": TENANT_A,
            "role": "admin",
            "iss": settings.jwt_issuer if settings.jwt_issuer else None,
            "aud": settings.jwt_audience if settings.jwt_audience else None,
            "exp": int(time.time()) - 3600,
        }
        token = jwt.encode(payload, settings.secret_key.get_secret_value(), algorithm="HS256")
        headers = {"Authorization": f"Bearer {token}"}
        resp = await test_api_client.get("/api/v1/training/checkpoints/chk_any", headers=headers)
        assert resp.status_code == 401

    async def test_alg_none_token_rejected_401(self, test_api_client: AsyncClient) -> None:
        """Unsecured JWT with alg=none is rejected (401)."""
        settings = get_settings()
        payload = {
            "sub": "user_hacker",
            "tenant_id": TENANT_A,
            "role": "admin",
            "iss": settings.jwt_issuer if settings.jwt_issuer else None,
            "aud": settings.jwt_audience if settings.jwt_audience else None,
            "exp": int(time.time()) + 3600,
        }
        header = {"alg": "none", "typ": "JWT"}
        h_b64 = base64.urlsafe_b64encode(json.dumps(header).encode()).decode().rstrip("=")
        p_b64 = base64.urlsafe_b64encode(json.dumps(payload).encode()).decode().rstrip("=")
        token = f"{h_b64}.{p_b64}."
        headers = {"Authorization": f"Bearer {token}"}
        resp = await test_api_client.get("/api/v1/training/checkpoints/chk_any", headers=headers)
        assert resp.status_code == 401

    async def test_missing_tenant_in_jwt_claims_returns_401(
        self, test_api_client: AsyncClient
    ) -> None:
        """JWT missing tenant_id claim is rejected (401)."""
        settings = get_settings()
        payload = {
            "sub": "user_no_tenant",
            "role": "admin",
            "iss": settings.jwt_issuer if settings.jwt_issuer else None,
            "aud": settings.jwt_audience if settings.jwt_audience else None,
            "exp": int(time.time()) + 3600,
        }
        token = jwt.encode(payload, settings.secret_key.get_secret_value(), algorithm="HS256")
        headers = {"Authorization": f"Bearer {token}"}
        resp = await test_api_client.get("/api/v1/training/checkpoints/chk_any", headers=headers)
        assert resp.status_code == 401

    async def test_x_tenant_id_header_spoof_ignored(
        self,
        test_api_client: AsyncClient,
        artifact_store: InMemoryArtifactStore,
        job_store: InMemoryJobStore,
    ) -> None:
        """X-Tenant-ID header spoof is ignored in favor of verified JWT tenant."""
        cid = "chk_spoof_test"
        await self._setup_checkpoint(
            artifact_store, job_store, checkpoint_id=cid, tenant_id=TENANT_A
        )

        settings = get_settings()
        now_ts = int(time.time())
        jwt_payload = {
            "sub": USER_ADMIN,
            "tenant_id": TENANT_A,
            "role": "admin",
            "iss": settings.jwt_issuer if settings.jwt_issuer else None,
            "aud": settings.jwt_audience if settings.jwt_audience else None,
            "iat": now_ts,
            "exp": now_ts + 3600,
        }
        token = jwt.encode(jwt_payload, settings.secret_key.get_secret_value(), algorithm="HS256")
        headers = {
            "Authorization": f"Bearer {token}",
            "X-Tenant-ID": TENANT_B,  # Attacker attempts to spoof Tenant B
        }

        # Request succeeds under verified Tenant A context
        resp = await test_api_client.get(f"/api/v1/training/checkpoints/{cid}", headers=headers)
        assert resp.status_code == 200
        assert resp.json()["tenant_id"] == TENANT_A

    async def test_response_privacy_scrubs_all_internal_metadata(
        self,
        test_api_client: AsyncClient,
        artifact_store: InMemoryArtifactStore,
        job_store: InMemoryJobStore,
    ) -> None:
        """Public responses across all 3 endpoints scrub storage_uri, worker_id, and leases."""
        cid = "chk_privacy_audit"
        job_id = "job_privacy_audit"
        await self._setup_checkpoint(
            artifact_store, job_store, checkpoint_id=cid, job_id=job_id, tenant_id=TENANT_A
        )

        headers = auth_headers(tenant_id=TENANT_A, user_id=USER_ADMIN, role="admin")

        # 1. Detail endpoint
        resp_detail = await test_api_client.get(
            f"/api/v1/training/checkpoints/{cid}", headers=headers
        )
        assert resp_detail.status_code == 200
        detail_data = resp_detail.json()
        assert "storage_uri" not in detail_data
        assert "worker_id" not in detail_data
        assert "worker_pid" not in detail_data
        assert "lease_token" not in detail_data
        assert "lease_epoch" not in detail_data

        # 2. List endpoint
        resp_list = await test_api_client.get(
            f"/api/v1/training/jobs/{job_id}/checkpoints", headers=headers
        )
        assert resp_list.status_code == 200
        list_items = resp_list.json()["items"]
        for item in list_items:
            assert "storage_uri" not in item
            assert "worker_id" not in item
            assert "worker_pid" not in item
            assert "lease_token" not in item
            assert "lease_epoch" not in item

        # 3. Verify endpoint
        with patch.object(LocalFilesystemArtifactStore, "verify_artifact", return_value=True):
            resp_verify = await test_api_client.post(
                f"/api/v1/training/checkpoints/{cid}/verify", headers=headers
            )
            assert resp_verify.status_code == 200
            verify_data = resp_verify.json()
            assert "storage_uri" not in verify_data
            assert "worker_id" not in verify_data
            assert "worker_pid" not in verify_data
            assert "lease_token" not in verify_data
