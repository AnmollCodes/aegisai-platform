"""
AegisAI — Phase 8.7.2 Training Job Creation API Tests

Tests:
1. Successful job submission against APPROVED dataset version -> 201 Created
2. Job submission against nonexistent dataset -> 404 Not Found
3. Job submission against unapproved (DRAFT) dataset version -> 409 Conflict
4. Server-controlled field derivation (QUEUED status, configuration checksum)
5. Asynchronous admission (non-blocking execution)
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
class TestJobAPICreate:
    """Test suite for POST /api/v1/training/jobs."""

    async def _setup_approved_dataset(
        self, client: AsyncClient, ds_id: str = "ds-job-create-01", version: str = "1.0.0"
    ) -> None:
        headers = auth_headers(tenant_id=TENANT_A, user_id=USER_ADMIN, role="admin")
        await client.post(
            "/api/v1/training/datasets",
            headers=headers,
            json={"dataset_id": ds_id, "name": "Approved Dataset for Jobs"},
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

    async def test_create_training_job_success(self, test_api_client: AsyncClient) -> None:
        """Submitting a training job against an APPROVED dataset version
        admits job into QUEUED state."""
        headers = auth_headers(tenant_id=TENANT_A, user_id=USER_ADMIN, role="admin")
        ds_id = "ds-job-create-success"
        ver = "1.0.0"
        await self._setup_approved_dataset(test_api_client, ds_id=ds_id, version=ver)

        job_payload = {
            "job_id": "job_create_test_01",
            "dataset_id": ds_id,
            "dataset_version": ver,
            "base_model_id": "Qwen/Qwen2.5-Coder-1.5B-Instruct",
            "target_model_name": "qwen-support-lora",
            "priority": 100,
            "requested_runtime_profile": "gpu_standard",
        }

        resp = await test_api_client.post(
            "/api/v1/training/jobs",
            headers=headers,
            json=job_payload,
        )

        assert resp.status_code == 201
        data = resp.json()
        assert data["job_id"] == "job_create_test_01"
        assert data["tenant_id"] == TENANT_A
        assert data["status"] == "QUEUED"
        assert len(data["configuration_checksum"]) == 64
        assert data["created_by"] == USER_ADMIN
        assert data["started_at"] is None
        assert data["completed_at"] is None

    async def test_create_training_job_nonexistent_dataset_404(
        self, test_api_client: AsyncClient
    ) -> None:
        """Referencing a nonexistent dataset returns 404 Not Found."""
        headers = auth_headers(tenant_id=TENANT_A, user_id=USER_ADMIN, role="admin")
        job_payload = {
            "job_id": "job_nonexistent_ds",
            "dataset_id": "nonexistent-dataset-id",
            "dataset_version": "1.0.0",
            "base_model_id": "base-model-id",
            "target_model_name": "target-model",
        }

        resp = await test_api_client.post(
            "/api/v1/training/jobs",
            headers=headers,
            json=job_payload,
        )
        assert resp.status_code == 404
        assert resp.json()["error"]["code"] == "NOT_FOUND"

    async def test_create_training_job_unapproved_dataset_conflict(
        self, test_api_client: AsyncClient
    ) -> None:
        """Referencing an unapproved (DRAFT) dataset version returns 409 Conflict."""
        from datetime import UTC, datetime
        from unittest.mock import AsyncMock, patch
        from uuid import UUID

        from aegisai.database.models import TrainingDatasetVersion

        headers = auth_headers(tenant_id=TENANT_A, user_id=USER_ADMIN, role="admin")
        ds_id = "ds-unapproved-draft"
        ver = "1.0.0"
        await self._setup_approved_dataset(test_api_client, ds_id=ds_id, version=ver)

        draft_ver = TrainingDatasetVersion(
            dataset_id=ds_id,
            version=ver,
            tenant_id=UUID(TENANT_A),
            format="chat_messages",
            content_identity_sha256="a" * 64,
            materialization_sha256="b" * 64,
            manifest_sha256="c" * 64,
            sample_count=10,
            train_count=8,
            validation_count=2,
            test_count=0,
            storage_uri="datasets/test.jsonl",
            status="DRAFT",
            created_at=datetime.now(UTC),
        )

        with patch(
            "aegisai.training.datasets.repository.TrainingDatasetRepository.get_version",
            AsyncMock(return_value=draft_ver),
        ):
            job_payload = {
                "job_id": "job_unapproved_test",
                "dataset_id": ds_id,
                "dataset_version": ver,
                "base_model_id": "base-model-id",
                "target_model_name": "target-model",
            }

            resp = await test_api_client.post(
                "/api/v1/training/jobs",
                headers=headers,
                json=job_payload,
            )
            assert resp.status_code == 409
            assert resp.json()["error"]["code"] == "CONFLICT"
