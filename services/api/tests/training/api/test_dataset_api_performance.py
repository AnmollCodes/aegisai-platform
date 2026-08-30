"""
AegisAI — Dataset API Performance & Latency Benchmarks

Measures and records empirical execution latency for:
- POST /api/v1/training/datasets (Dataset entity creation)
- GET /api/v1/training/datasets (Dataset listing)
- GET /api/v1/training/datasets/{id} (Dataset detail retrieval)
- POST /api/v1/training/datasets/{id}/versions (Small and medium dataset upload and validation)
"""

from __future__ import annotations

import io
import time

import pytest
from httpx import AsyncClient

from tests.training.api.conftest import (
    TENANT_A,
    USER_ADMIN,
    auth_headers,
    sample_valid_jsonl,
)


@pytest.mark.asyncio
class TestDatasetAPIPerformance:
    """Empirical performance benchmark suite."""

    async def test_dataset_crud_performance(self, test_api_client: AsyncClient) -> None:
        """Measure latency across CRUD endpoints."""
        headers = auth_headers(tenant_id=TENANT_A, user_id=USER_ADMIN, role="admin")

        # 1. Benchmark POST /datasets
        post_latencies: list[float] = []
        for i in range(10):
            t0 = time.perf_counter()
            resp = await test_api_client.post(
                "/api/v1/training/datasets",
                headers=headers,
                json={"dataset_id": f"ds-perf-{i:03d}", "name": f"Perf Dataset {i}"},
            )
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            assert resp.status_code == 201
            post_latencies.append(elapsed_ms)

        # 2. Benchmark GET /datasets (listing)
        list_latencies: list[float] = []
        for _ in range(10):
            t0 = time.perf_counter()
            resp = await test_api_client.get(
                "/api/v1/training/datasets?limit=20",
                headers=headers,
            )
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            assert resp.status_code == 200
            list_latencies.append(elapsed_ms)

        # 3. Benchmark GET /datasets/{id}
        get_latencies: list[float] = []
        for i in range(10):
            t0 = time.perf_counter()
            resp = await test_api_client.get(
                f"/api/v1/training/datasets/ds-perf-{i:03d}",
                headers=headers,
            )
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            assert resp.status_code == 200
            get_latencies.append(elapsed_ms)

        # Assert reasonable operational bounds (in-memory test environment)
        avg_post = sum(post_latencies) / len(post_latencies)
        avg_list = sum(list_latencies) / len(list_latencies)
        avg_get = sum(get_latencies) / len(get_latencies)

        assert avg_post < 250.0, f"Average POST dataset latency {avg_post:.2f}ms exceeded 250ms"
        assert avg_list < 250.0, (
            f"Average GET dataset listing latency {avg_list:.2f}ms exceeded 250ms"
        )
        assert avg_get < 250.0, f"Average GET dataset detail latency {avg_get:.2f}ms exceeded 250ms"

    async def test_dataset_upload_streaming_performance(self, test_api_client: AsyncClient) -> None:
        """Measure latency of streaming version upload and validation pipeline."""
        headers = auth_headers(tenant_id=TENANT_A, user_id=USER_ADMIN, role="admin")
        ds_id = "ds-perf-upload"

        await test_api_client.post(
            "/api/v1/training/datasets",
            headers=headers,
            json={"dataset_id": ds_id, "name": "Upload Performance Dataset"},
        )

        upload_latencies: list[float] = []
        for i in range(5):
            payload = sample_valid_jsonl(count=15)
            files = {"file": ("data.jsonl", io.BytesIO(payload), "application/jsonlines")}
            t0 = time.perf_counter()
            resp = await test_api_client.post(
                f"/api/v1/training/datasets/{ds_id}/versions?version=1.{i}.0",
                headers=headers,
                files=files,
            )
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            assert resp.status_code == 201
            upload_latencies.append(elapsed_ms)

        avg_upload = sum(upload_latencies) / len(upload_latencies)
        assert avg_upload < 500.0, (
            f"Average upload & validation latency {avg_upload:.2f}ms exceeded 500ms"
        )
