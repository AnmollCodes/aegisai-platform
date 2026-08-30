"""
AegisAI — Phase 8.7.2 Training Job API Performance Benchmark Tests

Measures empirical REST gateway overhead for:
- POST /api/v1/training/jobs
- GET  /api/v1/training/jobs
- GET  /api/v1/training/jobs/{job_id}
- POST /api/v1/training/jobs/{job_id}/cancel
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
class TestJobAPIPerformance:
    """Empirical latency benchmark suite for Job API endpoints."""

    async def _setup_approved_dataset(
        self, client: AsyncClient, ds_id: str, version: str = "1.0.0"
    ) -> None:
        headers = auth_headers(tenant_id=TENANT_A, user_id=USER_ADMIN, role="admin")
        await client.post(
            "/api/v1/training/datasets",
            headers=headers,
            json={"dataset_id": ds_id, "name": "Benchmark Test Dataset"},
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

    async def test_job_api_latency_benchmarks(self, test_api_client: AsyncClient) -> None:
        """Measure latency of all 4 Job API endpoints across multiple iterations."""
        headers = auth_headers(tenant_id=TENANT_A, user_id=USER_ADMIN, role="admin")
        ds_id = "ds-perf-benchmark"
        await self._setup_approved_dataset(test_api_client, ds_id=ds_id)

        # 1. Benchmark POST /jobs
        post_durations: list[float] = []
        for i in range(10):
            payload = {
                "job_id": f"job_perf_{i}",
                "dataset_id": ds_id,
                "dataset_version": "1.0.0",
                "base_model_id": "Qwen/Qwen2.5-Coder-1.5B-Instruct",
                "target_model_name": f"qwen-adapter-{i}",
                "hyperparameters": {"seed": 42 + i},
            }
            start = time.perf_counter()
            resp = await test_api_client.post(
                "/api/v1/training/jobs", headers=headers, json=payload
            )
            dur = (time.perf_counter() - start) * 1000.0
            assert resp.status_code == 201
            post_durations.append(dur)

        avg_post = sum(post_durations) / len(post_durations)
        print(f"\n[PERF] POST /api/v1/training/jobs avg latency: {avg_post:.2f} ms")

        # 2. Benchmark GET /jobs
        get_list_durations: list[float] = []
        for _ in range(10):
            start = time.perf_counter()
            resp = await test_api_client.get("/api/v1/training/jobs?limit=50", headers=headers)
            dur = (time.perf_counter() - start) * 1000.0
            assert resp.status_code == 200
            get_list_durations.append(dur)

        avg_get_list = sum(get_list_durations) / len(get_list_durations)
        print(f"[PERF] GET  /api/v1/training/jobs avg latency: {avg_get_list:.2f} ms")

        # 3. Benchmark GET /jobs/{job_id}
        get_single_durations: list[float] = []
        for i in range(10):
            start = time.perf_counter()
            resp = await test_api_client.get(f"/api/v1/training/jobs/job_perf_{i}", headers=headers)
            dur = (time.perf_counter() - start) * 1000.0
            assert resp.status_code == 200
            get_single_durations.append(dur)

        avg_get_single = sum(get_single_durations) / len(get_single_durations)
        print(f"[PERF] GET  /api/v1/training/jobs/{{id}} avg latency: {avg_get_single:.2f} ms")

        # 4. Benchmark POST /jobs/{job_id}/cancel
        cancel_durations: list[float] = []
        for i in range(10):
            start = time.perf_counter()
            resp = await test_api_client.post(
                f"/api/v1/training/jobs/job_perf_{i}/cancel", headers=headers
            )
            dur = (time.perf_counter() - start) * 1000.0
            assert resp.status_code == 200
            cancel_durations.append(dur)

        avg_cancel = sum(cancel_durations) / len(cancel_durations)
        print(f"[PERF] POST /api/v1/training/jobs/{{id}}/cancel avg latency: {avg_cancel:.2f} ms")

        # Assert latencies are well within local benchmark targets (< 100 ms)
        assert avg_post < 100.0
        assert avg_get_list < 50.0
        assert avg_get_single < 50.0
        assert avg_cancel < 50.0
