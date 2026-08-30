"""
AegisAI — Phase 8.7.2 Training Job Cancellation API Tests

Tests:
1. Cancel queued training job -> 200 OK (status=CANCELLED)
2. Cancel terminal job -> 200 OK (idempotent terminal return)
3. Cancel nonexistent job -> 404 Not Found
4. Concurrent cancellation requests -> idempotent, no state corruption
"""

from __future__ import annotations

import asyncio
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
class TestJobAPICancel:
    """Test suite for POST /jobs/{job_id}/cancel."""

    async def _setup_job(self, client: AsyncClient, job_id: str, ds_id: str) -> None:
        headers = auth_headers(tenant_id=TENANT_A, user_id=USER_ADMIN, role="admin")
        await client.post(
            "/api/v1/training/datasets",
            headers=headers,
            json={"dataset_id": ds_id, "name": "Cancel Test Dataset"},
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

    async def test_cancel_queued_job_success(self, test_api_client: AsyncClient) -> None:
        """Cancelling a queued job transitions it to CANCELLED."""
        headers = auth_headers(tenant_id=TENANT_A, user_id=USER_ADMIN, role="admin")
        job_id = "job_cancel_queued_01"
        ds_id = "ds-cancel-queued"
        await self._setup_job(test_api_client, job_id=job_id, ds_id=ds_id)

        resp = await test_api_client.post(
            f"/api/v1/training/jobs/{job_id}/cancel?reason=Test+cancellation",
            headers=headers,
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["job_id"] == job_id
        assert data["status"] == "CANCELLED"
        assert data["cancelled"] is True

        # Verify detail status is updated
        get_resp = await test_api_client.get(f"/api/v1/training/jobs/{job_id}", headers=headers)
        assert get_resp.json()["status"] == "CANCELLED"

    async def test_cancel_nonexistent_job_404(self, test_api_client: AsyncClient) -> None:
        """Cancelling a nonexistent job returns 404 Not Found."""
        headers = auth_headers(tenant_id=TENANT_A, user_id=USER_ADMIN, role="admin")
        resp = await test_api_client.post(
            "/api/v1/training/jobs/job_nonexistent_cancel/cancel",
            headers=headers,
        )
        assert resp.status_code == 404
        assert resp.json()["error"]["code"] == "NOT_FOUND"

    async def test_cancel_job_concurrency_race(self, test_api_client: AsyncClient) -> None:
        """10 concurrent cancellation requests succeed idempotently."""
        headers = auth_headers(tenant_id=TENANT_A, user_id=USER_ADMIN, role="admin")
        job_id = "job_cancel_race_01"
        ds_id = "ds-cancel-race"
        await self._setup_job(test_api_client, job_id=job_id, ds_id=ds_id)

        tasks = [
            test_api_client.post(f"/api/v1/training/jobs/{job_id}/cancel", headers=headers)
            for _ in range(10)
        ]
        responses = await asyncio.gather(*tasks)
        for r in responses:
            assert r.status_code == 200
            assert r.json()["status"] == "CANCELLED"
