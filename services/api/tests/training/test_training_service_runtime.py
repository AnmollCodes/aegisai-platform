"""
test_training_service_runtime.py — Integration tests for TrainingService execution runtime.
"""

from __future__ import annotations

import hashlib
import json
import uuid
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import pytest

from aegisai.database.models import TrainingJob
from aegisai.training.artifacts.store import LocalFilesystemArtifactStore
from aegisai.training.enums import TrainingJobStatus
from aegisai.training.execution.protocols import StepMetrics
from aegisai.training.service import TrainingService


@pytest.mark.asyncio
async def test_training_service_execute_claimed_job_e2e(tmp_path: Path) -> None:
    """TrainingService.execute_claimed_job orchestrates execution, fencing, and publication."""
    dataset_file = tmp_path / "dataset.jsonl"
    records = [{"input": "Hello", "output": "World"} for _ in range(3)]
    content = "\n".join(json.dumps(r) for r in records).encode("utf-8")
    dataset_file.write_bytes(content)
    sha256 = hashlib.sha256(content).hexdigest()

    store_dir = tmp_path / "artifact_store"
    artifact_store = LocalFilesystemArtifactStore(root=store_dir)

    tenant_id = uuid.uuid4()
    job_id = "job_service_runtime_test"

    job = TrainingJob(
        job_id=job_id,
        tenant_id=tenant_id,
        worker_id="worker_test_01",
        lease_token=uuid.uuid4(),
        lease_epoch=1,
        base_model_id="tiny-random-gpt2",
        status=TrainingJobStatus.VALIDATING,
        hyperparameters={
            "max_steps": 2,
            "batch_size": 2,
            "max_seq_length": 16,
            "learning_rate": 1e-3,
        },
    )

    mock_repo = MagicMock()

    # Track status transitions
    status_history: list[TrainingJobStatus] = []

    async def _fenced_update(session, **kwargs):
        target = kwargs.get("target_status")
        if target:
            job.status = target
            status_history.append(target)
        return job

    mock_repo.fenced_update_job = AsyncMock(side_effect=_fenced_update)
    mock_repo.heartbeat_job = AsyncMock(return_value=True)

    class TestSessionFactory:
        async def __aenter__(self):
            return MagicMock()

        async def __aexit__(self, *args):
            pass

    emitted_telemetry: list[StepMetrics] = []

    service = TrainingService(job_repo=mock_repo)

    result_job = await service.execute_claimed_job(
        session_factory=TestSessionFactory,
        job=job,
        artifact_store=artifact_store,
        dataset_path=str(dataset_file),
        dataset_sha256=sha256,
        staging_dir=str(tmp_path / "staging"),
        telemetry_sink=lambda m: emitted_telemetry.append(m),
    )

    assert result_job.status == TrainingJobStatus.COMPLETED
    assert TrainingJobStatus.RUNNING in status_history
    assert TrainingJobStatus.COMPLETED in status_history
    assert len(emitted_telemetry) >= 1

    # Verify published artifact exists in LocalFilesystemArtifactStore
    published_arts = list(store_dir.rglob("manifest.json"))
    assert len(published_arts) == 1
