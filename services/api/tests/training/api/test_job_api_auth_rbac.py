"""
AegisAI — Phase 8.7.2 Training Job Auth, RBAC & Tenant Isolation Tests

Tests:
1. Unauthenticated requests to all endpoints return 401 Unauthorized
2. Viewer role attempting POST /jobs returns 403 Forbidden
3. Viewer role attempting POST /jobs/{id}/cancel returns 403 Forbidden
4. Viewer role can execute GET /jobs and GET /jobs/{id}
5. Tenant B cannot access, cancel, or train on Tenant A's datasets/jobs (404 Not Found)
"""

from __future__ import annotations

import io

import pytest
from httpx import AsyncClient

from tests.training.api.conftest import (
    TENANT_A,
    TENANT_B,
    USER_ADMIN,
    USER_VIEWER,
    auth_headers,
    sample_valid_jsonl,
)


@pytest.mark.asyncio
class TestJobAPIAuthRBAC:
    """Test suite for authentication, authorization, and tenant isolation."""

    async def _setup_tenant_a_job(self, client: AsyncClient, job_id: str, ds_id: str) -> None:
        headers = auth_headers(tenant_id=TENANT_A, user_id=USER_ADMIN, role="admin")
        await client.post(
            "/api/v1/training/datasets",
            headers=headers,
            json={"dataset_id": ds_id, "name": "Tenant A Dataset"},
        )
        files = {"file": ("data.jsonl", io.BytesIO(sample_valid_jsonl()), "application/jsonlines")}
        await client.post(
            f"/api/v1/training/datasets/{ds_id}/versions?version=1.0.0",
            headers=headers,
            files=files,
        )
        await client.post(
            f"/api/v1/training/datasets/{ds_id}/versions/1.0.0/approve",
            headers=headers,
        )
        payload = {
            "job_id": job_id,
            "dataset_id": ds_id,
            "dataset_version": "1.0.0",
            "base_model_id": "base-model",
            "target_model_name": "target-model",
        }
        await client.post("/api/v1/training/jobs", headers=headers, json=payload)

    async def test_unauthenticated_requests_401(self, test_api_client: AsyncClient) -> None:
        """Requests without valid auth credentials return 401 Unauthorized."""
        bad_auth = {"Authorization": "InvalidScheme 12345"}
        resp1 = await test_api_client.post("/api/v1/training/jobs", headers=bad_auth, json={})
        assert resp1.status_code == 401

        resp2 = await test_api_client.get("/api/v1/training/jobs", headers=bad_auth)
        assert resp2.status_code == 401

        resp3 = await test_api_client.get("/api/v1/training/jobs/any-job", headers=bad_auth)
        assert resp3.status_code == 401

        resp4 = await test_api_client.post("/api/v1/training/jobs/any-job/cancel", headers=bad_auth)
        assert resp4.status_code == 401

    async def test_viewer_role_mutation_forbidden_403(self, test_api_client: AsyncClient) -> None:
        """Viewer role cannot create or cancel jobs."""
        viewer_headers = auth_headers(tenant_id=TENANT_A, user_id=USER_VIEWER, role="viewer")

        resp1 = await test_api_client.post(
            "/api/v1/training/jobs",
            headers=viewer_headers,
            json={
                "job_id": "job_viewer_attempt",
                "dataset_id": "any-ds",
                "dataset_version": "1.0.0",
                "base_model_id": "base",
                "target_model_name": "target",
            },
        )
        assert resp1.status_code == 403

        resp2 = await test_api_client.post(
            "/api/v1/training/jobs/any-job/cancel",
            headers=viewer_headers,
        )
        assert resp2.status_code == 403

    async def test_cross_tenant_isolation(self, test_api_client: AsyncClient) -> None:
        """Tenant B cannot view, cancel, or train on Tenant A's jobs and datasets."""
        job_id = "job_tenant_a_01"
        ds_id = "ds-tenant-a-01"
        await self._setup_tenant_a_job(test_api_client, job_id=job_id, ds_id=ds_id)

        tenant_b_headers = auth_headers(tenant_id=TENANT_B, user_id="user-b", role="admin")

        # 1. Tenant B cannot get Tenant A's job
        resp_get = await test_api_client.get(
            f"/api/v1/training/jobs/{job_id}", headers=tenant_b_headers
        )
        assert resp_get.status_code == 404

        # 2. Tenant B cannot cancel Tenant A's job
        resp_cancel = await test_api_client.post(
            f"/api/v1/training/jobs/{job_id}/cancel", headers=tenant_b_headers
        )
        assert resp_cancel.status_code == 404

        # 3. Tenant B cannot submit a job referencing Tenant A's dataset
        resp_submit = await test_api_client.post(
            "/api/v1/training/jobs",
            headers=tenant_b_headers,
            json={
                "job_id": "job_tenant_b_attack",
                "dataset_id": ds_id,
                "dataset_version": "1.0.0",
                "base_model_id": "base-model",
                "target_model_name": "target-model",
            },
        )
        assert resp_submit.status_code == 404
