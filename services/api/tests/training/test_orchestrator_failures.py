"""
test_orchestrator_failures.py — Exhaustive failure taxonomy and recovery tests.
"""

from __future__ import annotations

import uuid
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import pytest

from aegisai.database.models import TrainingJob
from aegisai.training.enums import TrainingJobStatus
from aegisai.training.errors import DatasetLifecycleError
from aegisai.training.orchestration import DefaultTrainingOrchestrator


@pytest.mark.asyncio
async def test_orchestrator_unapproved_dataset_materialization_fails_cleanly(
    tmp_path: Path,
) -> None:
    """If a dataset version becomes unapproved or missing during claim execution,
    job transitions to FAILED."""
    tenant_id = uuid.uuid4()
    job_id = "job_fail_001"

    job = TrainingJob(
        job_id=job_id,
        tenant_id=tenant_id,
        worker_id="worker_01",
        lease_token=uuid.uuid4(),
        lease_epoch=1,
        dataset_id="ds_missing",
        dataset_version="v1.0",
        base_model_id="tiny-random-gpt2",
        status=TrainingJobStatus.VALIDATING.value,
        hyperparameters={"max_steps": 1, "batch_size": 2},
    )

    mock_dataset_repo = MagicMock()
    # Missing dataset version
    mock_dataset_repo.get_version = AsyncMock(return_value=None)

    mock_job_repo = MagicMock()
    mock_job_repo.claim_job_for_worker = AsyncMock(return_value=job)
    mock_job_repo.fenced_update_job = AsyncMock()

    class TestSessionFactory:
        async def __aenter__(self):
            return MagicMock()

        async def __aexit__(self, *args):
            pass

    orchestrator = DefaultTrainingOrchestrator(
        dataset_repo=mock_dataset_repo,
        job_repo=mock_job_repo,
    )

    with pytest.raises(DatasetLifecycleError):
        await orchestrator.process_next_job(
            session_factory=TestSessionFactory,
            worker_id="worker_01",
        )

    # Verify failure recorded in DB under fence
    mock_job_repo.fenced_update_job.assert_awaited_once()
    call_kwargs = mock_job_repo.fenced_update_job.await_args.kwargs
    assert call_kwargs["target_status"] == TrainingJobStatus.FAILED
