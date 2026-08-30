"""
test_orchestrator_fencing.py — Universal 4-tuple lease fencing enforcement under
DefaultTrainingOrchestrator.
"""

from __future__ import annotations

import uuid
from unittest.mock import AsyncMock, MagicMock

import pytest

from aegisai.database.models import TrainingDatasetVersion, TrainingJob
from aegisai.training.enums import DatasetStatus, TrainingJobStatus
from aegisai.training.errors import TrainingLeaseLostError
from aegisai.training.orchestration import DefaultTrainingOrchestrator


@pytest.mark.asyncio
async def test_orchestrator_fencing_stale_worker_raises_lease_lost() -> None:
    """If a worker's lease is lost/preempted, the orchestrator halts and raises
    TrainingLeaseLostError."""
    tenant_id = uuid.uuid4()
    mock_dataset_repo = MagicMock()
    mock_dataset_repo.get_version = AsyncMock(
        return_value=TrainingDatasetVersion(
            dataset_id="ds_test",
            version="v1.0",
            status=DatasetStatus.APPROVED.value,
            materialization_sha256="b" * 64,
            storage_uri="/tmp/ds_test.jsonl",
        )
    )

    mock_job_repo = MagicMock()
    claimed_job = TrainingJob(
        job_id="job_fenced_001",
        tenant_id=tenant_id,
        status=TrainingJobStatus.VALIDATING.value,
        dataset_id="ds_test",
        dataset_version="v1.0",
        base_model_id="tiny-random-gpt2",
        worker_id="worker_A",
        lease_token=uuid.uuid4(),
        lease_epoch=1,
        hyperparameters={"max_steps": 2, "batch_size": 2},
    )
    mock_job_repo.claim_job_for_worker = AsyncMock(return_value=claimed_job)
    # Simulated lease lost: fenced_update_job raises TrainingLeaseLostError
    mock_job_repo.fenced_update_job = AsyncMock(
        side_effect=TrainingLeaseLostError("Lease epoch 1 has been revoked")
    )
    mock_job_repo.heartbeat_job = AsyncMock(return_value=False)

    class TestSessionFactory:
        async def __aenter__(self):
            return MagicMock()

        async def __aexit__(self, *args):
            pass

    orchestrator = DefaultTrainingOrchestrator(
        dataset_repo=mock_dataset_repo,
        job_repo=mock_job_repo,
    )

    with pytest.raises(TrainingLeaseLostError, match="revoked"):
        await orchestrator.process_next_job(
            session_factory=TestSessionFactory,
            worker_id="worker_A",
        )
