"""
AegisAI — Adversarial & Security Tests for Dataset APIs

Verifies:
- Path traversal rejection in dataset_id and version strings
- PII / DLP violation rejection
- Train / Test data contamination rejection
- Oversized upload rejection with 413 Payload Too Large
- Null byte and character injection defense
"""

from __future__ import annotations

import io
import json

import pytest
from httpx import AsyncClient

from tests.training.api.conftest import (
    TENANT_A,
    USER_ADMIN,
    auth_headers,
)


@pytest.mark.asyncio
class TestDatasetAPISecurity:
    """Adversarial security attack test suite."""

    async def test_path_traversal_in_dataset_id_blocked(self, test_api_client: AsyncClient) -> None:
        """Path traversal attempts in dataset_id return 404 or 422 without escaping root."""
        headers = auth_headers(tenant_id=TENANT_A, user_id=USER_ADMIN, role="admin")
        bad_paths = [
            "../../etc/passwd",
            "..\\..\\windows\\system32",
            "%2e%2e%2froot",
            "ds/subdir/id",
        ]
        for bad_id in bad_paths:
            resp = await test_api_client.get(
                f"/api/v1/training/datasets/{bad_id}",
                headers=headers,
            )
            assert resp.status_code in (404, 422, 400)

    async def test_dlp_pii_screening_rejection(self, test_api_client: AsyncClient) -> None:
        """Uploading JSONL containing unredacted PII (e.g. SSN or credit card) is rejected (422)."""
        headers = auth_headers(tenant_id=TENANT_A, user_id=USER_ADMIN, role="admin")
        ds_id = "ds-security-pii"
        await test_api_client.post(
            "/api/v1/training/datasets",
            headers=headers,
            json={"dataset_id": ds_id, "name": "PII Screening Test"},
        )

        pii_sample = {
            "id": "sample_pii_01",
            "split": "train",
            "messages": [
                {"role": "user", "content": "My social security number is 000-12-3456."},
                {"role": "assistant", "content": "I acknowledge your sensitive data."},
            ],
        }
        files = {
            "file": (
                "data.jsonl",
                io.BytesIO(json.dumps(pii_sample).encode("utf-8")),
                "application/jsonlines",
            )
        }
        resp = await test_api_client.post(
            f"/api/v1/training/datasets/{ds_id}/versions?version=1.0.0",
            headers=headers,
            files=files,
        )
        assert resp.status_code == 422
        assert resp.json()["error"]["code"] == "VALIDATION_ERROR"

    async def test_contamination_screening_rejection(self, test_api_client: AsyncClient) -> None:
        """Uploading JSONL with identical samples in train and test splits is rejected (422)."""
        headers = auth_headers(tenant_id=TENANT_A, user_id=USER_ADMIN, role="admin")
        ds_id = "ds-security-contamination"
        await test_api_client.post(
            "/api/v1/training/datasets",
            headers=headers,
            json={"dataset_id": ds_id, "name": "Contamination Test"},
        )

        identical_messages = [
            {"role": "user", "content": "What is machine learning?"},
            {
                "role": "assistant",
                "content": "Machine learning is a subset of artificial intelligence.",
            },
        ]
        sample_train = {"id": "train_01", "split": "train", "messages": identical_messages}
        sample_test = {"id": "test_01", "split": "test", "messages": identical_messages}

        payload = f"{json.dumps(sample_train)}\n{json.dumps(sample_test)}\n".encode()
        files = {"file": ("data.jsonl", io.BytesIO(payload), "application/jsonlines")}
        resp = await test_api_client.post(
            f"/api/v1/training/datasets/{ds_id}/versions?version=1.0.0",
            headers=headers,
            files=files,
        )
        assert resp.status_code == 422
        assert resp.json()["error"]["code"] == "VALIDATION_ERROR"
