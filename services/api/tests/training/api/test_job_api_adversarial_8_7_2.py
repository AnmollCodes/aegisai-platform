"""
AegisAI — Phase 8.7.2R Training Job API Principal Engineer Adversarial & Security Test Suite

Comprehensive 40-vector attack matrix testing:
- Category 1: Injection & Path Traversal (Vectors 01-05)
- Category 2: Mass Assignment & Server Authority Override (Vectors 06-10)
- Category 3: Authentication & Identity Security (Vectors 11-15)
- Category 4: Tenant Authority & Cross-Tenant Isolation (Vectors 16-20)
- Category 5: RBAC Authorization Boundaries (Vectors 21-24)
- Category 6: Dataset Precondition Enforcement (Vectors 25-28)
- Category 7: Hyperparameter & Configuration Abuse (Vectors 29-35)
- Category 8: Idempotency, Concurrency & Replay Attacks (Vectors 36-38)
- Category 9: State Machine Authority & Response Privacy (Vectors 39-40)
"""

from __future__ import annotations

import asyncio
import base64
import io
import json
import time
from datetime import UTC, datetime
from unittest.mock import AsyncMock, patch
from uuid import UUID

import pytest
from httpx import AsyncClient
from jose import jwt

from aegisai.config import get_settings
from aegisai.database.models import TrainingDatasetVersion
from tests.training.api.conftest import (
    TENANT_A,
    TENANT_B,
    USER_ADMIN,
    USER_VIEWER,
    auth_headers,
    sample_valid_jsonl,
)


@pytest.mark.asyncio
class TestJobAPIAdversarial:
    """40-vector adversarial penetration and boundary attack test suite."""

    async def _setup_approved_dataset(
        self, client: AsyncClient, ds_id: str, version: str = "1.0.0", tenant: str = TENANT_A
    ) -> None:
        headers = auth_headers(tenant_id=tenant, user_id=USER_ADMIN, role="admin")
        await client.post(
            "/api/v1/training/datasets",
            headers=headers,
            json={"dataset_id": ds_id, "name": f"Adversarial Dataset {ds_id}"},
        )
        files = {"file": ("data.jsonl", io.BytesIO(sample_valid_jsonl()), "application/jsonlines")}
        await client.post(
            f"/api/v1/training/datasets/{ds_id}/versions?version={version}",
            headers=headers,
            files=files,
        )
        await client.post(
            f"/api/v1/training/datasets/{ds_id}/versions/{version}/approve",
            headers=headers,
        )

    # ─── CATEGORY 1: INJECTION & PATH TRAVERSAL (VECTORS 01-05) ───────────────

    async def test_vec01_path_traversal_in_job_id_rejected(
        self, test_api_client: AsyncClient
    ) -> None:
        """Vector 01: Path traversal in job_id is rejected by regex validation."""
        headers = auth_headers(tenant_id=TENANT_A, user_id=USER_ADMIN, role="admin")
        resp = await test_api_client.post(
            "/api/v1/training/jobs",
            headers=headers,
            json={
                "job_id": "../../../etc/passwd",
                "dataset_id": "valid-ds",
                "dataset_version": "1.0.0",
                "base_model_id": "base-model",
                "target_model_name": "target",
            },
        )
        assert resp.status_code == 422

    async def test_vec02_sql_injection_in_job_id_rejected(
        self, test_api_client: AsyncClient
    ) -> None:
        """Vector 02: SQL injection payload in job_id is rejected."""
        headers = auth_headers(tenant_id=TENANT_A, user_id=USER_ADMIN, role="admin")
        resp = await test_api_client.post(
            "/api/v1/training/jobs",
            headers=headers,
            json={
                "job_id": "job_01'; DROP TABLE llmops.training_jobs;--",
                "dataset_id": "valid-ds",
                "dataset_version": "1.0.0",
                "base_model_id": "base-model",
                "target_model_name": "target",
            },
        )
        assert resp.status_code == 422

    async def test_vec03_null_byte_in_job_id_rejected(self, test_api_client: AsyncClient) -> None:
        """Vector 03: Null byte injection in job_id is rejected."""
        headers = auth_headers(tenant_id=TENANT_A, user_id=USER_ADMIN, role="admin")
        resp = await test_api_client.post(
            "/api/v1/training/jobs",
            headers=headers,
            json={
                "job_id": "job_valid\x00_inject",
                "dataset_id": "valid-ds",
                "dataset_version": "1.0.0",
                "base_model_id": "base-model",
                "target_model_name": "target",
            },
        )
        assert resp.status_code == 422

    async def test_vec04_path_traversal_in_query_job_id_404(
        self, test_api_client: AsyncClient
    ) -> None:
        """Vector 04: Path traversal in GET /jobs/{job_id} is rejected safely (404)."""
        headers = auth_headers(tenant_id=TENANT_A, user_id=USER_ADMIN, role="admin")
        resp = await test_api_client.get(
            "/api/v1/training/jobs/..%2F..%2Fetc%2Fshadow",
            headers=headers,
        )
        assert resp.status_code in (404, 422)

    async def test_vec05_oversized_model_name_rejected(self, test_api_client: AsyncClient) -> None:
        """Vector 05: Oversized target_model_name (> 128 chars) is rejected."""
        headers = auth_headers(tenant_id=TENANT_A, user_id=USER_ADMIN, role="admin")
        resp = await test_api_client.post(
            "/api/v1/training/jobs",
            headers=headers,
            json={
                "job_id": "job_oversize_01",
                "dataset_id": "valid-ds",
                "dataset_version": "1.0.0",
                "base_model_id": "base-model",
                "target_model_name": "a" * 129,
            },
        )
        assert resp.status_code == 422

    # ─── CATEGORY 2: MASS ASSIGNMENT & AUTHORITY OVERRIDES (VECTORS 06-10) ────

    async def test_vec06_mass_assignment_status_override_rejected(
        self, test_api_client: AsyncClient
    ) -> None:
        """Vector 06: Attempting to supply status='COMPLETED' is rejected (extra='forbid')."""
        headers = auth_headers(tenant_id=TENANT_A, user_id=USER_ADMIN, role="admin")
        resp = await test_api_client.post(
            "/api/v1/training/jobs",
            headers=headers,
            json={
                "job_id": "job_status_inject",
                "dataset_id": "valid-ds",
                "dataset_version": "1.0.0",
                "base_model_id": "base-model",
                "target_model_name": "target",
                "status": "COMPLETED",
            },
        )
        assert resp.status_code == 422

    async def test_vec07_mass_assignment_worker_id_override_rejected(
        self, test_api_client: AsyncClient
    ) -> None:
        """Vector 07: Attempting to supply worker_id is rejected."""
        headers = auth_headers(tenant_id=TENANT_A, user_id=USER_ADMIN, role="admin")
        resp = await test_api_client.post(
            "/api/v1/training/jobs",
            headers=headers,
            json={
                "job_id": "job_worker_inject",
                "dataset_id": "valid-ds",
                "dataset_version": "1.0.0",
                "base_model_id": "base-model",
                "target_model_name": "target",
                "worker_id": "evil-worker-node",
            },
        )
        assert resp.status_code == 422

    async def test_vec08_mass_assignment_lease_token_override_rejected(
        self, test_api_client: AsyncClient
    ) -> None:
        """Vector 08: Attempting to supply lease_token is rejected."""
        headers = auth_headers(tenant_id=TENANT_A, user_id=USER_ADMIN, role="admin")
        resp = await test_api_client.post(
            "/api/v1/training/jobs",
            headers=headers,
            json={
                "job_id": "job_lease_inject",
                "dataset_id": "valid-ds",
                "dataset_version": "1.0.0",
                "base_model_id": "base-model",
                "target_model_name": "target",
                "lease_token": "00000000-0000-0000-0000-000000000000",
            },
        )
        assert resp.status_code == 422

    async def test_vec09_mass_assignment_configuration_checksum_rejected(
        self, test_api_client: AsyncClient
    ) -> None:
        """Vector 09: Attempting to supply configuration_checksum is rejected."""
        headers = auth_headers(tenant_id=TENANT_A, user_id=USER_ADMIN, role="admin")
        resp = await test_api_client.post(
            "/api/v1/training/jobs",
            headers=headers,
            json={
                "job_id": "job_checksum_inject",
                "dataset_id": "valid-ds",
                "dataset_version": "1.0.0",
                "base_model_id": "base-model",
                "target_model_name": "target",
                "configuration_checksum": "a" * 64,
            },
        )
        assert resp.status_code == 422

    async def test_vec10_mass_assignment_created_at_override_rejected(
        self, test_api_client: AsyncClient
    ) -> None:
        """Vector 10: Attempting to supply created_at is rejected."""
        headers = auth_headers(tenant_id=TENANT_A, user_id=USER_ADMIN, role="admin")
        resp = await test_api_client.post(
            "/api/v1/training/jobs",
            headers=headers,
            json={
                "job_id": "job_created_inject",
                "dataset_id": "valid-ds",
                "dataset_version": "1.0.0",
                "base_model_id": "base-model",
                "target_model_name": "target",
                "created_at": "2020-01-01T00:00:00Z",
            },
        )
        assert resp.status_code == 422

    # ─── CATEGORY 3: AUTHENTICATION & IDENTITY SECURITY (VECTORS 11-15) ───────

    async def test_vec11_missing_auth_header_returns_401(
        self, test_api_client: AsyncClient
    ) -> None:
        """Vector 11: Missing/invalid Authorization header returns 401 Unauthorized."""
        headers = {"Authorization": "InvalidScheme 12345"}
        resp = await test_api_client.post(
            "/api/v1/training/jobs",
            headers=headers,
            json={
                "job_id": "job_unauth_01",
                "dataset_id": "valid-ds",
                "dataset_version": "1.0.0",
                "base_model_id": "base-model",
                "target_model_name": "target",
            },
        )
        assert resp.status_code == 401

    async def test_vec12_invalid_bearer_token_returns_401(
        self, test_api_client: AsyncClient
    ) -> None:
        """Vector 12: Invalid/malformed Bearer token returns 401 Unauthorized."""
        headers = {"Authorization": "Bearer not-a-valid-jwt-token"}
        resp = await test_api_client.post(
            "/api/v1/training/jobs",
            headers=headers,
            json={
                "job_id": "job_bad_jwt_01",
                "dataset_id": "valid-ds",
                "dataset_version": "1.0.0",
                "base_model_id": "base-model",
                "target_model_name": "target",
            },
        )
        assert resp.status_code == 401

    async def test_vec13_expired_jwt_token_returns_401(self, test_api_client: AsyncClient) -> None:
        """Vector 13: Expired JWT token returns 401 Unauthorized."""
        settings = get_settings()
        payload = {
            "sub": "user_expired",
            "tenant_id": TENANT_A,
            "role": "admin",
            "iss": settings.jwt_issuer if settings.jwt_issuer else None,
            "aud": settings.jwt_audience if settings.jwt_audience else None,
            "exp": int(time.time()) - 3600,  # Expired 1 hour ago
        }
        token = jwt.encode(payload, settings.secret_key.get_secret_value(), algorithm="HS256")
        headers = {"Authorization": f"Bearer {token}"}
        resp = await test_api_client.get("/api/v1/training/jobs", headers=headers)
        assert resp.status_code == 401

    async def test_vec14_alg_none_token_rejected_401(self, test_api_client: AsyncClient) -> None:
        """Vector 14: Unsecured JWT with alg=none is rejected (401)."""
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
        resp = await test_api_client.get("/api/v1/training/jobs", headers=headers)
        assert resp.status_code == 401

    async def test_vec15_missing_tenant_in_jwt_claims_returns_401(
        self, test_api_client: AsyncClient
    ) -> None:
        """Vector 15: JWT missing tenant_id claim is rejected."""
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
        resp = await test_api_client.get("/api/v1/training/jobs", headers=headers)
        assert resp.status_code == 401

    # ─── CATEGORY 4: TENANT AUTHORITY & CROSS-TENANT ISOLATION (VECTORS 16-20)

    async def test_vec16_x_tenant_id_header_spoof_ignored(
        self, test_api_client: AsyncClient
    ) -> None:
        """Vector 16: X-Tenant-ID header spoof is ignored in favor of verified JWT tenant."""
        ds_id = "ds-vec16-spoof"
        job_id = "job_vec16_spoof"
        await self._setup_approved_dataset(test_api_client, ds_id=ds_id, tenant=TENANT_A)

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

        resp = await test_api_client.post(
            "/api/v1/training/jobs",
            headers=headers,
            json={
                "job_id": job_id,
                "dataset_id": ds_id,
                "dataset_version": "1.0.0",
                "base_model_id": "base-model",
                "target_model_name": "target",
            },
        )
        assert resp.status_code == 201
        assert resp.json()["tenant_id"] == TENANT_A  # Authoritative JWT Tenant A must govern

    async def test_vec17_foreign_tenant_dataset_access_returns_404(
        self, test_api_client: AsyncClient
    ) -> None:
        """Vector 17: Tenant B cannot submit a job referencing Tenant A's dataset."""
        ds_id = "ds-tenant-a-private"
        await self._setup_approved_dataset(test_api_client, ds_id=ds_id, tenant=TENANT_A)

        headers_b = auth_headers(tenant_id=TENANT_B, user_id=USER_ADMIN, role="admin")
        resp = await test_api_client.post(
            "/api/v1/training/jobs",
            headers=headers_b,
            json={
                "job_id": "job_foreign_ds_attempt",
                "dataset_id": ds_id,
                "dataset_version": "1.0.0",
                "base_model_id": "base-model",
                "target_model_name": "target",
            },
        )
        assert resp.status_code == 404

    async def test_vec18_cross_tenant_get_job_detail_returns_404(
        self, test_api_client: AsyncClient
    ) -> None:
        """Vector 18: Tenant B cannot retrieve Tenant A's job details."""
        ds_id = "ds-vec18-detail"
        job_id = "job_vec18_detail"
        await self._setup_approved_dataset(test_api_client, ds_id=ds_id, tenant=TENANT_A)

        headers_a = auth_headers(tenant_id=TENANT_A, user_id=USER_ADMIN, role="admin")
        await test_api_client.post(
            "/api/v1/training/jobs",
            headers=headers_a,
            json={
                "job_id": job_id,
                "dataset_id": ds_id,
                "dataset_version": "1.0.0",
                "base_model_id": "base-model",
                "target_model_name": "target",
            },
        )

        headers_b = auth_headers(tenant_id=TENANT_B, user_id=USER_ADMIN, role="admin")
        resp = await test_api_client.get(f"/api/v1/training/jobs/{job_id}", headers=headers_b)
        assert resp.status_code == 404

    async def test_vec19_cross_tenant_cancel_job_returns_404(
        self, test_api_client: AsyncClient
    ) -> None:
        """Vector 19: Tenant B cannot cancel Tenant A's job."""
        ds_id = "ds-vec19-cancel"
        job_id = "job_vec19_cancel"
        await self._setup_approved_dataset(test_api_client, ds_id=ds_id, tenant=TENANT_A)

        headers_a = auth_headers(tenant_id=TENANT_A, user_id=USER_ADMIN, role="admin")
        await test_api_client.post(
            "/api/v1/training/jobs",
            headers=headers_a,
            json={
                "job_id": job_id,
                "dataset_id": ds_id,
                "dataset_version": "1.0.0",
                "base_model_id": "base-model",
                "target_model_name": "target",
            },
        )

        headers_b = auth_headers(tenant_id=TENANT_B, user_id=USER_ADMIN, role="admin")
        resp = await test_api_client.post(
            f"/api/v1/training/jobs/{job_id}/cancel", headers=headers_b
        )
        assert resp.status_code == 404

    async def test_vec20_cross_tenant_job_list_isolation(
        self, test_api_client: AsyncClient
    ) -> None:
        """Vector 20: Job listings return only jobs belonging to the authenticated tenant."""
        headers_b = auth_headers(tenant_id=TENANT_B, user_id=USER_ADMIN, role="admin")
        resp = await test_api_client.get("/api/v1/training/jobs", headers=headers_b)
        assert resp.status_code == 200
        # Must not contain any of Tenant A's jobs
        for job in resp.json()["items"]:
            assert job["tenant_id"] == TENANT_B

    # ─── CATEGORY 5: RBAC BOUNDARIES (VECTORS 21-24) ──────────────────────────

    async def test_vec21_viewer_cannot_submit_training_job(
        self, test_api_client: AsyncClient
    ) -> None:
        """Vector 21: Viewer role receives 403 Forbidden on POST /jobs."""
        headers = auth_headers(tenant_id=TENANT_A, user_id=USER_VIEWER, role="viewer")
        resp = await test_api_client.post(
            "/api/v1/training/jobs",
            headers=headers,
            json={
                "job_id": "job_viewer_create",
                "dataset_id": "valid-ds",
                "dataset_version": "1.0.0",
                "base_model_id": "base-model",
                "target_model_name": "target",
            },
        )
        assert resp.status_code == 403

    async def test_vec22_viewer_cannot_cancel_training_job(
        self, test_api_client: AsyncClient
    ) -> None:
        """Vector 22: Viewer role receives 403 Forbidden on POST /jobs/{job_id}/cancel."""
        headers = auth_headers(tenant_id=TENANT_A, user_id=USER_VIEWER, role="viewer")
        resp = await test_api_client.post(
            "/api/v1/training/jobs/job_some_active_01/cancel",
            headers=headers,
        )
        assert resp.status_code == 403

    async def test_vec23_operator_can_submit_training_job(
        self, test_api_client: AsyncClient
    ) -> None:
        """Vector 23: Operator role can successfully submit training jobs."""
        ds_id = "ds-vec23-op"
        await self._setup_approved_dataset(test_api_client, ds_id=ds_id)

        headers_op = auth_headers(tenant_id=TENANT_A, user_id="user_operator", role="operator")
        resp = await test_api_client.post(
            "/api/v1/training/jobs",
            headers=headers_op,
            json={
                "job_id": "job_vec23_op_01",
                "dataset_id": ds_id,
                "dataset_version": "1.0.0",
                "base_model_id": "base-model",
                "target_model_name": "target",
            },
        )
        assert resp.status_code == 201

    async def test_vec24_admin_can_submit_training_job(self, test_api_client: AsyncClient) -> None:
        """Vector 24: Admin role can successfully submit training jobs."""
        ds_id = "ds-vec24-admin"
        await self._setup_approved_dataset(test_api_client, ds_id=ds_id)

        headers_admin = auth_headers(tenant_id=TENANT_A, user_id=USER_ADMIN, role="admin")
        resp = await test_api_client.post(
            "/api/v1/training/jobs",
            headers=headers_admin,
            json={
                "job_id": "job_vec24_admin_01",
                "dataset_id": ds_id,
                "dataset_version": "1.0.0",
                "base_model_id": "base-model",
                "target_model_name": "target",
            },
        )
        assert resp.status_code == 201

    # ─── CATEGORY 6: DATASET PRECONDITIONS (VECTORS 25-28) ────────────────────

    async def test_vec25_draft_dataset_version_returns_409(
        self, test_api_client: AsyncClient
    ) -> None:
        """Vector 25: Submitting job against DRAFT dataset returns 409 Conflict."""
        headers = auth_headers(tenant_id=TENANT_A, user_id=USER_ADMIN, role="admin")
        draft_ver = TrainingDatasetVersion(
            dataset_id="ds_draft_test",
            version="1.0.0",
            tenant_id=UUID(TENANT_A),
            status="DRAFT",
            sample_count=100,
            train_count=80,
            validation_count=10,
            test_count=10,
            content_identity_sha256="a" * 64,
            materialization_sha256="b" * 64,
            manifest_sha256="c" * 64,
            storage_uri="mock://storage",
            created_at=datetime.now(UTC),
        )

        with patch(
            "aegisai.training.datasets.repository.TrainingDatasetRepository.get_version",
            new=AsyncMock(return_value=draft_ver),
        ):
            resp = await test_api_client.post(
                "/api/v1/training/jobs",
                headers=headers,
                json={
                    "job_id": "job_draft_attempt_01",
                    "dataset_id": "ds_draft_test",
                    "dataset_version": "1.0.0",
                    "base_model_id": "base-model",
                    "target_model_name": "target",
                },
            )
            assert resp.status_code == 409
            assert resp.json()["error"]["code"] == "CONFLICT"

    async def test_vec26_nonexistent_dataset_version_returns_404(
        self, test_api_client: AsyncClient
    ) -> None:
        """Vector 26: Submitting job against nonexistent dataset version returns 404."""
        headers = auth_headers(tenant_id=TENANT_A, user_id=USER_ADMIN, role="admin")
        resp = await test_api_client.post(
            "/api/v1/training/jobs",
            headers=headers,
            json={
                "job_id": "job_missing_ver_01",
                "dataset_id": "ds-nonexistent-dataset",
                "dataset_version": "9.9.9",
                "base_model_id": "base-model",
                "target_model_name": "target",
            },
        )
        assert resp.status_code == 404

    async def test_vec27_unapproved_dataset_bypass_prevented(
        self, test_api_client: AsyncClient
    ) -> None:
        """Vector 27: Unapproved dataset cannot be bypassed even with valid schema."""
        headers = auth_headers(tenant_id=TENANT_A, user_id=USER_ADMIN, role="admin")
        resp = await test_api_client.post(
            "/api/v1/training/jobs",
            headers=headers,
            json={
                "job_id": "job_bypass_attempt_02",
                "dataset_id": "unapproved-ds-999",
                "dataset_version": "1.0.0",
                "base_model_id": "base-model",
                "target_model_name": "target",
            },
        )
        assert resp.status_code == 404

    async def test_vec28_invalid_dataset_version_format_returns_422(
        self, test_api_client: AsyncClient
    ) -> None:
        """Vector 28: Invalid dataset version formatting (special chars) returns 422."""
        headers = auth_headers(tenant_id=TENANT_A, user_id=USER_ADMIN, role="admin")
        resp = await test_api_client.post(
            "/api/v1/training/jobs",
            headers=headers,
            json={
                "job_id": "job_bad_ver_fmt",
                "dataset_id": "valid-ds",
                "dataset_version": "1.0.0-beta!@#$",
                "base_model_id": "base-model",
                "target_model_name": "target",
            },
        )
        assert resp.status_code == 422

    # ─── CATEGORY 7: HYPERPARAMETER & CONFIGURATION ABUSE (VECTORS 29-35) ─────

    async def test_vec29_negative_learning_rate_rejected(
        self, test_api_client: AsyncClient
    ) -> None:
        """Vector 29: Negative learning rate is rejected."""
        headers = auth_headers(tenant_id=TENANT_A, user_id=USER_ADMIN, role="admin")
        resp = await test_api_client.post(
            "/api/v1/training/jobs",
            headers=headers,
            json={
                "job_id": "job_hp_lr_neg",
                "dataset_id": "valid-ds",
                "dataset_version": "1.0.0",
                "base_model_id": "base-model",
                "target_model_name": "target",
                "hyperparameters": {"learning_rate": -0.01},
            },
        )
        assert resp.status_code == 422

    async def test_vec30_zero_learning_rate_rejected(self, test_api_client: AsyncClient) -> None:
        """Vector 30: Zero learning rate is rejected (gt=0.0 required)."""
        headers = auth_headers(tenant_id=TENANT_A, user_id=USER_ADMIN, role="admin")
        resp = await test_api_client.post(
            "/api/v1/training/jobs",
            headers=headers,
            json={
                "job_id": "job_hp_lr_zero",
                "dataset_id": "valid-ds",
                "dataset_version": "1.0.0",
                "base_model_id": "base-model",
                "target_model_name": "target",
                "hyperparameters": {"learning_rate": 0.0},
            },
        )
        assert resp.status_code == 422

    async def test_vec31_excessive_learning_rate_rejected(
        self, test_api_client: AsyncClient
    ) -> None:
        """Vector 31: Huge learning rate (> 0.01) is rejected."""
        headers = auth_headers(tenant_id=TENANT_A, user_id=USER_ADMIN, role="admin")
        resp = await test_api_client.post(
            "/api/v1/training/jobs",
            headers=headers,
            json={
                "job_id": "job_hp_lr_huge",
                "dataset_id": "valid-ds",
                "dataset_version": "1.0.0",
                "base_model_id": "base-model",
                "target_model_name": "target",
                "hyperparameters": {"learning_rate": 0.5},
            },
        )
        assert resp.status_code == 422

    async def test_vec32_zero_lora_r_rejected(self, test_api_client: AsyncClient) -> None:
        """Vector 32: lora_r = 0 is rejected (ge=1 required)."""
        headers = auth_headers(tenant_id=TENANT_A, user_id=USER_ADMIN, role="admin")
        resp = await test_api_client.post(
            "/api/v1/training/jobs",
            headers=headers,
            json={
                "job_id": "job_hp_lora_r_zero",
                "dataset_id": "valid-ds",
                "dataset_version": "1.0.0",
                "base_model_id": "base-model",
                "target_model_name": "target",
                "hyperparameters": {"lora_r": 0},
            },
        )
        assert resp.status_code == 422

    async def test_vec33_excessive_lora_r_rejected(self, test_api_client: AsyncClient) -> None:
        """Vector 33: lora_r > 64 is rejected."""
        headers = auth_headers(tenant_id=TENANT_A, user_id=USER_ADMIN, role="admin")
        resp = await test_api_client.post(
            "/api/v1/training/jobs",
            headers=headers,
            json={
                "job_id": "job_hp_lora_r_huge",
                "dataset_id": "valid-ds",
                "dataset_version": "1.0.0",
                "base_model_id": "base-model",
                "target_model_name": "target",
                "hyperparameters": {"lora_r": 128},
            },
        )
        assert resp.status_code == 422

    async def test_vec34_invalid_optimizer_string_rejected(
        self, test_api_client: AsyncClient
    ) -> None:
        """Vector 34: Invalid optimizer algorithm is rejected."""
        headers = auth_headers(tenant_id=TENANT_A, user_id=USER_ADMIN, role="admin")
        resp = await test_api_client.post(
            "/api/v1/training/jobs",
            headers=headers,
            json={
                "job_id": "job_hp_opt_invalid",
                "dataset_id": "valid-ds",
                "dataset_version": "1.0.0",
                "base_model_id": "base-model",
                "target_model_name": "target",
                "hyperparameters": {"optimizer": "malicious_eval_optimizer"},
            },
        )
        assert resp.status_code == 422

    async def test_vec35_excessive_sequence_length_rejected(
        self, test_api_client: AsyncClient
    ) -> None:
        """Vector 35: sequence_length > 4096 is rejected."""
        headers = auth_headers(tenant_id=TENANT_A, user_id=USER_ADMIN, role="admin")
        resp = await test_api_client.post(
            "/api/v1/training/jobs",
            headers=headers,
            json={
                "job_id": "job_hp_seq_huge",
                "dataset_id": "valid-ds",
                "dataset_version": "1.0.0",
                "base_model_id": "base-model",
                "target_model_name": "target",
                "hyperparameters": {"sequence_length": 8192},
            },
        )
        assert resp.status_code == 422

    # ─── CATEGORY 8: IDEMPOTENCY & CONCURRENCY ATTACKS (VECTORS 36-38) ────────

    async def test_vec36_idempotent_replay_returns_existing_job(
        self, test_api_client: AsyncClient
    ) -> None:
        """Vector 36: Replay of identical job submission returns original job."""
        ds_id = "ds-vec36-replay"
        await self._setup_approved_dataset(test_api_client, ds_id=ds_id)

        headers = auth_headers(tenant_id=TENANT_A, user_id=USER_ADMIN, role="admin")
        payload = {
            "job_id": "job_vec36_orig",
            "dataset_id": ds_id,
            "dataset_version": "1.0.0",
            "base_model_id": "base-model",
            "target_model_name": "target",
            "idempotency_key": "idemp-key-vec36",
        }
        resp1 = await test_api_client.post("/api/v1/training/jobs", headers=headers, json=payload)
        assert resp1.status_code == 201
        data1 = resp1.json()

        # Replay with same key & identical configuration
        resp2 = await test_api_client.post("/api/v1/training/jobs", headers=headers, json=payload)
        assert resp2.status_code == 201
        data2 = resp2.json()
        assert data1["job_id"] == data2["job_id"]
        assert data1["configuration_checksum"] == data2["configuration_checksum"]

    async def test_vec37_conflicting_idempotency_payload_returns_409(
        self, test_api_client: AsyncClient
    ) -> None:
        """Vector 37: Conflicting config under same job_id/idempotency key returns 409."""
        ds_id = "ds-vec37-conflict"
        job_id = "job_vec37_conflict_01"
        await self._setup_approved_dataset(test_api_client, ds_id=ds_id)

        headers = auth_headers(tenant_id=TENANT_A, user_id=USER_ADMIN, role="admin")
        payload1 = {
            "job_id": job_id,
            "dataset_id": ds_id,
            "dataset_version": "1.0.0",
            "base_model_id": "base-model",
            "target_model_name": "target-1",
            "idempotency_key": "idemp-key-vec37-conflict",
            "hyperparameters": {"learning_rate": 1e-4},
        }
        resp1 = await test_api_client.post("/api/v1/training/jobs", headers=headers, json=payload1)
        assert resp1.status_code == 201

        payload2 = {
            "job_id": job_id,
            "dataset_id": ds_id,
            "dataset_version": "1.0.0",
            "base_model_id": "base-model",
            "target_model_name": "target-2",
            "idempotency_key": "idemp-key-vec37-conflict",
            "hyperparameters": {"learning_rate": 5e-4},
        }
        resp2 = await test_api_client.post("/api/v1/training/jobs", headers=headers, json=payload2)
        assert resp2.status_code == 409

    async def test_vec38_concurrent_identical_submissions_yield_single_job(
        self, test_api_client: AsyncClient
    ) -> None:
        """Vector 38: 10 concurrent identical submissions yield exactly 1 canonical active job."""
        ds_id = "ds-vec38-concurrent"
        await self._setup_approved_dataset(test_api_client, ds_id=ds_id)

        headers = auth_headers(tenant_id=TENANT_A, user_id=USER_ADMIN, role="admin")
        payload = {
            "job_id": "job_vec38_concurrent",
            "dataset_id": ds_id,
            "dataset_version": "1.0.0",
            "base_model_id": "base-model",
            "target_model_name": "target",
            "idempotency_key": "idemp-key-vec38-race",
        }

        tasks = [
            test_api_client.post("/api/v1/training/jobs", headers=headers, json=payload)
            for _ in range(10)
        ]
        responses = await asyncio.gather(*tasks)
        assert all(r.status_code == 201 for r in responses)
        job_ids = {r.json()["job_id"] for r in responses}
        assert len(job_ids) == 1

    # ─── CATEGORY 9: STATE MACHINE & RESPONSE PRIVACY (VECTORS 39-40) ─────────

    async def test_vec39_idempotent_consecutive_cancellations(
        self, test_api_client: AsyncClient
    ) -> None:
        """Vector 39: Multiple consecutive cancellation requests safely return CANCELLED status."""
        ds_id = "ds-vec39-cancel-seq"
        job_id = "job_vec39_cancel_seq"
        await self._setup_approved_dataset(test_api_client, ds_id=ds_id)

        headers = auth_headers(tenant_id=TENANT_A, user_id=USER_ADMIN, role="admin")
        await test_api_client.post(
            "/api/v1/training/jobs",
            headers=headers,
            json={
                "job_id": job_id,
                "dataset_id": ds_id,
                "dataset_version": "1.0.0",
                "base_model_id": "base-model",
                "target_model_name": "target",
            },
        )

        # 10 consecutive cancellations
        for _ in range(10):
            resp = await test_api_client.post(
                f"/api/v1/training/jobs/{job_id}/cancel",
                headers=headers,
                params={"reason": "Audit repeated cancel"},
            )
            assert resp.status_code == 200
            assert resp.json()["status"] == "CANCELLED"

    async def test_vec40_response_privacy_and_secret_sanitization(
        self, test_api_client: AsyncClient
    ) -> None:
        """Vector 40: Public JobResponse completely scrubs internal worker IDs and leases."""
        ds_id = "ds-vec40-privacy"
        job_id = "job_vec40_privacy"
        await self._setup_approved_dataset(test_api_client, ds_id=ds_id)

        headers = auth_headers(tenant_id=TENANT_A, user_id=USER_ADMIN, role="admin")
        resp = await test_api_client.post(
            "/api/v1/training/jobs",
            headers=headers,
            json={
                "job_id": job_id,
                "dataset_id": ds_id,
                "dataset_version": "1.0.0",
                "base_model_id": "base-model",
                "target_model_name": "target",
            },
        )
        assert resp.status_code == 201
        data = resp.json()

        # Verify internal worker and infrastructure secrets are NEVER leaked in public responses
        forbidden_fields = [
            "worker_id",
            "worker_pid",
            "lease_token",
            "lease_epoch",
            "lease_renewed_at",
            "storage_path",
            "artifact_path",
            "db_password",
            "command",
        ]
        for field in forbidden_fields:
            assert field not in data, f"Leaked internal field: {field}"
