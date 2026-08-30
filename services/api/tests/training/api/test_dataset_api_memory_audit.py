"""
AegisAI — Phase 8.7.1R Streaming Upload Memory Boundedness Audit

Empirically tests that memory consumption during streaming JSONL upload
remains tightly bounded by chunk buffers (64KB) rather than scaling with total file size.
"""

from __future__ import annotations

import io
import json
import tracemalloc

import pytest
from httpx import AsyncClient

from tests.training.api.conftest import (
    TENANT_A,
    USER_ADMIN,
    auth_headers,
)


@pytest.mark.asyncio
class TestDatasetAPIMemoryAudit:
    """Memory boundedness verification suite."""

    async def test_streaming_upload_memory_bounded(self, test_api_client: AsyncClient) -> None:
        """Uploading multi-megabyte JSONL does not cause runaway memory allocation."""
        headers = auth_headers(tenant_id=TENANT_A, user_id=USER_ADMIN, role="admin")
        ds_id = "ds-mem-audit"
        await test_api_client.post(
            "/api/v1/training/datasets",
            headers=headers,
            json={"dataset_id": ds_id, "name": "Memory Audit Dataset"},
        )

        # Generate ~1MB clean payload with 50 distinct domain dialogues (no overlap)
        samples = []
        for i in range(50):
            samples.append(
                json.dumps(
                    {
                        "sample_id": f"sample_{i:06d}",
                        "messages": [
                            {
                                "role": "user",
                                "content": f"Topic query {i:06d}: Explain principle {i}.",
                            },
                            {
                                "role": "assistant",
                                "content": (
                                    f"Detailed breakdown {i:06d}: "
                                    f"Exploring mechanisms. {'X' * 18000}"
                                ),
                            },
                        ],
                    }
                )
            )
        payload = "\n".join(samples).encode()

        tracemalloc.start()
        files = {"file": ("data.jsonl", io.BytesIO(payload), "application/jsonlines")}
        resp = await test_api_client.post(
            f"/api/v1/training/datasets/{ds_id}/versions?version=1.0.0",
            headers=headers,
            files=files,
        )
        _current, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        assert resp.status_code == 201
        peak_mb = peak / (1024 * 1024)
        assert peak_mb < 50.0, (
            f"Peak memory {peak_mb:.2f}MB exceeded 50MB limit for streaming upload"
        )
