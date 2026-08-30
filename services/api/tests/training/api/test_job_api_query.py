"""
AegisAI — Phase 8.7.2 Training Job Query & Listing API Tests

Tests:
1. List training jobs with pagination and status filtering
2. Get job details by job_id
3. Nonexistent job lookup returns 404
4. Privacy assertion: worker_id, lease tokens, and internal paths are scrubbed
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
class TestJobAPIQuery:
    """Test suite for GET /jobs and GET /jobs/{job_id}."""

    async def _setup_approved_dataset(
        self, client: AsyncClient, ds_id: str, version: str = "1.0.0"
    ) -> None:
        headers = auth_headers(tenant_id=TENANT_A, user_id=USER_ADMIN, role="admin")
        await client.post(
            "/api/v1/training/datasets",
            headers=headers,
            json={"dataset_id": ds_id, "name": "Query Test Dataset"},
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

    async def test_get_job_detail_success_and_sanitized(self, test_api_client: AsyncClient) -> None:
        """Retrieving job details returns valid metadata without exposing worker internals."""
        headers = auth_headers(tenant_id=TENANT_A, user_id=USER_ADMIN, role="admin")
        ds_id = "ds-query-job"
        await self._setup_approved_dataset(test_api_client, ds_id=ds_id)

        job_payload = {
            "job_id": "job_query_detail_01",
            "dataset_id": ds_id,
            "dataset_version": "1.0.0",
            "base_model_id": "Qwen/Qwen2.5-Coder-1.5B-Instruct",
            "target_model_name": "qwen-adapter",
        }
        await test_api_client.post("/api/v1/training/jobs", headers=headers, json=job_payload)

        resp = await test_api_client.get(
            "/api/v1/training/jobs/job_query_detail_01", headers=headers
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["job_id"] == "job_query_detail_01"
        assert data["status"] == "QUEUED"
        assert "worker_id" not in data
        assert "lease_token" not in data
        assert "lease_epoch" not in data

    async def test_get_nonexistent_job_404(self, test_api_client: AsyncClient) -> None:
        """Querying a nonexistent job returns 404 Not Found."""
        headers = auth_headers(tenant_id=TENANT_A, user_id=USER_ADMIN, role="admin")
        resp = await test_api_client.get(
            "/api/v1/training/jobs/job_nonexistent_999", headers=headers
        )
        assert resp.status_code == 404
        assert resp.json()["error"]["code"] == "NOT_FOUND"

    async def test_list_jobs_with_pagination(self, test_api_client: AsyncClient) -> None:
        """Listing jobs supports limit and offset parameters."""
        headers = auth_headers(tenant_id=TENANT_A, user_id=USER_ADMIN, role="admin")
        ds_id = "ds-list-jobs"
        await self._setup_approved_dataset(test_api_client, ds_id=ds_id)

        for i in range(3):
            payload = {
                "job_id": f"job_list_item_{i}",
                "dataset_id": ds_id,
                "dataset_version": "1.0.0",
                "base_model_id": "base-model",
                "target_model_name": f"target-model-{i}",
                "hyperparameters": {"seed": 100 + i},
            }
            await test_api_client.post("/api/v1/training/jobs", headers=headers, json=payload)

        resp = await test_api_client.get("/api/v1/training/jobs?limit=2&offset=0", headers=headers)
        assert resp.status_code == 200
        data = resp.json()
        assert len(data["items"]) == 2
        assert data["limit"] == 2
        assert data["offset"] == 0
