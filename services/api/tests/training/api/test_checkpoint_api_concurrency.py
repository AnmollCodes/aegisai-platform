"""
AegisAI — Phase 8.7.3 Checkpoint Concurrency & Race Condition Test Suite

Tests concurrent access to Checkpoint endpoints:
- 10x concurrent verify calls on the same checkpoint
- Concurrent verify + detail reads
- Verify that CAS transitions and idempotency prevent deadlocks or inconsistent states
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import TYPE_CHECKING
from unittest.mock import patch

import pytest
from httpx import AsyncClient

from tests.training.api.conftest import (
    TENANT_A,
    USER_ADMIN,
    auth_headers,
    create_mock_checkpoint_artifact,
)

if TYPE_CHECKING:
    from tests.training.api.conftest import InMemoryArtifactStore


@pytest.mark.asyncio
class TestCheckpointAPIConcurrency:
    """Concurrency and race condition tests for Checkpoint endpoints."""

    async def test_concurrent_verify_calls_on_same_checkpoint(
        self,
        test_api_client: AsyncClient,
        artifact_store: InMemoryArtifactStore,
        tmp_path: Path,
    ) -> None:
        """10 concurrent verification calls execute safely and all return 200 OK."""
        root = tmp_path.resolve()
        job_id = "job_conc_01"
        cid = "chk_conc_01"
        chk_dir = root / TENANT_A.replace("-", "_") / job_id / cid

        manifest_sha, _ = create_mock_checkpoint_artifact(
            chk_dir, artifact_id=cid, job_id=job_id, tenant_id=TENANT_A
        )

        await artifact_store.create_checkpoint(
            None,
            checkpoint_id=cid,
            job_id=job_id,
            tenant_id=TENANT_A,
            step=100,
            epoch=1.0,
            storage_uri=str(chk_dir),
            manifest_sha256=manifest_sha,
            overall_sha256="overall_sha",
            status="CREATED",
        )

        from aegisai.training.artifacts.store import LocalFilesystemArtifactStore

        real_store = LocalFilesystemArtifactStore(root=root)

        with patch.object(
            LocalFilesystemArtifactStore, "verify_artifact", real_store.verify_artifact
        ):
            headers = auth_headers(tenant_id=TENANT_A, user_id=USER_ADMIN, role="admin")
            tasks = [
                test_api_client.post(f"/api/v1/training/checkpoints/{cid}/verify", headers=headers)
                for _ in range(10)
            ]
            responses = await asyncio.gather(*tasks)
            assert all(r.status_code == 200 for r in responses)
            assert all(r.json()["verified"] is True for r in responses)

            # Checkpoint ends in VERIFIED status
            chk = await artifact_store.get_checkpoint(None, tenant_id=TENANT_A, checkpoint_id=cid)
            assert chk is not None
            assert chk.status == "VERIFIED"

    async def test_concurrent_verify_and_detail_reads(
        self,
        test_api_client: AsyncClient,
        artifact_store: InMemoryArtifactStore,
        tmp_path: Path,
    ) -> None:
        """Concurrent verify calls and detail reads do not race or block."""
        root = tmp_path.resolve()
        job_id = "job_conc_02"
        cid = "chk_conc_02"
        chk_dir = root / TENANT_A.replace("-", "_") / job_id / cid

        manifest_sha, _ = create_mock_checkpoint_artifact(
            chk_dir, artifact_id=cid, job_id=job_id, tenant_id=TENANT_A
        )

        await artifact_store.create_checkpoint(
            None,
            checkpoint_id=cid,
            job_id=job_id,
            tenant_id=TENANT_A,
            step=200,
            epoch=2.0,
            storage_uri=str(chk_dir),
            manifest_sha256=manifest_sha,
            overall_sha256="overall_sha",
            status="CREATED",
        )
        await artifact_store.persist_file_metadata(
            None,
            checkpoint_id=cid,
            relative_path="adapter_config.json",
            sha256="cfg_sha",
            size_bytes=200,
        )

        from aegisai.training.artifacts.store import LocalFilesystemArtifactStore

        real_store = LocalFilesystemArtifactStore(root=root)

        with patch.object(
            LocalFilesystemArtifactStore, "verify_artifact", real_store.verify_artifact
        ):
            headers = auth_headers(tenant_id=TENANT_A, user_id=USER_ADMIN, role="admin")
            verify_tasks = [
                test_api_client.post(f"/api/v1/training/checkpoints/{cid}/verify", headers=headers)
                for _ in range(5)
            ]
            read_tasks = [
                test_api_client.get(f"/api/v1/training/checkpoints/{cid}", headers=headers)
                for _ in range(5)
            ]
            all_responses = await asyncio.gather(*verify_tasks, *read_tasks)
            assert all(r.status_code == 200 for r in all_responses)
