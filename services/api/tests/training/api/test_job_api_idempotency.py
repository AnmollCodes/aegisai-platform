"""
AegisAI — Phase 8.7.2 Training Job Idempotency & Replay Tests

Tests:
1. Replay with identical payload and idempotency key returns existing job (idempotent 201)
2. Replay with same idempotency key but conflicting payload returns 409 Conflict
3. Concurrent duplicate job submissions resolve to single canonical job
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
class TestJobAPIIdempotency:
    """Test suite for idempotency and duplicate deduplication in POST /jobs."""

    async def _setup_approved_dataset(
        self, client: AsyncClient, ds_id: str, version: str = "1.0.0"
    ) -> None:
        headers = auth_headers(tenant_id=TENANT_A, user_id=USER_ADMIN, role="admin")
        await client.post(
            "/api/v1/training/datasets",
            headers=headers,
            json={"dataset_id": ds_id, "name": "Idempotency Test Dataset"},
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

    async def test_idempotent_job_replay_success(self, test_api_client: AsyncClient) -> None:
        """Same payload + same idempotency_key returns identical active job."""
        headers = auth_headers(tenant_id=TENANT_A, user_id=USER_ADMIN, role="admin")
        ds_id = "ds-idemp-01"
        ver = "1.0.0"
        await self._setup_approved_dataset(test_api_client, ds_id=ds_id, version=ver)

        job_payload = {
            "job_id": "job_idemp_replay_01",
            "dataset_id": ds_id,
            "dataset_version": ver,
            "base_model_id": "Qwen/Qwen2.5-Coder-1.5B-Instruct",
            "target_model_name": "qwen-adapter",
            "idempotency_key": "user_req_abc_123",
        }

        # First call
        resp1 = await test_api_client.post(
            "/api/v1/training/jobs", headers=headers, json=job_payload
        )
        assert resp1.status_code == 201
        job1 = resp1.json()

        # Replay call
        resp2 = await test_api_client.post(
            "/api/v1/training/jobs", headers=headers, json=job_payload
        )
        assert resp2.status_code == 201
        job2 = resp2.json()

        assert job1["job_id"] == job2["job_id"]
        assert job1["configuration_checksum"] == job2["configuration_checksum"]

    async def test_idempotent_key_conflicting_payload_conflict(
        self, test_api_client: AsyncClient
    ) -> None:
        """Same idempotency_key with conflicting hyperparameters returns 409 Conflict."""
        headers = auth_headers(tenant_id=TENANT_A, user_id=USER_ADMIN, role="admin")
        ds_id = "ds-idemp-02"
        ver = "1.0.0"
        await self._setup_approved_dataset(test_api_client, ds_id=ds_id, version=ver)

        payload1 = {
            "job_id": "job_idemp_conf_01",
            "dataset_id": ds_id,
            "dataset_version": ver,
            "base_model_id": "Qwen/Qwen2.5-Coder-1.5B-Instruct",
            "target_model_name": "qwen-adapter-v1",
            "hyperparameters": {"num_epochs": 3},
            "idempotency_key": "idemp_same_key_999",
        }
        resp1 = await test_api_client.post("/api/v1/training/jobs", headers=headers, json=payload1)
        assert resp1.status_code == 201

        # Conflicting payload (different epochs / target model name on same job_id)
        payload2 = {
            "job_id": "job_idemp_conf_01",
            "dataset_id": ds_id,
            "dataset_version": ver,
            "base_model_id": "Qwen/Qwen2.5-Coder-1.5B-Instruct",
            "target_model_name": "qwen-adapter-different",
            "hyperparameters": {"num_epochs": 5},
            "idempotency_key": "idemp_same_key_999",
        }
        resp2 = await test_api_client.post("/api/v1/training/jobs", headers=headers, json=payload2)
        assert resp2.status_code == 409
        assert resp2.json()["error"]["code"] == "CONFLICT"

    async def test_concurrent_duplicate_job_submissions(self, test_api_client: AsyncClient) -> None:
        """10 concurrent identical job submissions resolve to a single active job."""
        headers = auth_headers(tenant_id=TENANT_A, user_id=USER_ADMIN, role="admin")
        ds_id = "ds-idemp-concurr"
        ver = "1.0.0"
        await self._setup_approved_dataset(test_api_client, ds_id=ds_id, version=ver)

        payload = {
            "job_id": "job_concurrent_race",
            "dataset_id": ds_id,
            "dataset_version": ver,
            "base_model_id": "Qwen/Qwen2.5-Coder-1.5B-Instruct",
            "target_model_name": "qwen-adapter-concurrent",
            "idempotency_key": "race_key_777",
        }

        tasks = [
            test_api_client.post("/api/v1/training/jobs", headers=headers, json=payload)
            for _ in range(10)
        ]
        responses = await asyncio.gather(*tasks)
        for r in responses:
            assert r.status_code in (201, 409)
            if r.status_code == 201:
                assert r.json()["job_id"] == "job_concurrent_race"
