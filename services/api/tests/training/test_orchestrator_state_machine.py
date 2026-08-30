"""
test_orchestrator_state_machine.py — State transition and lifecycle invariants
under DefaultTrainingOrchestrator.
"""

from __future__ import annotations

import uuid
from unittest.mock import AsyncMock, MagicMock

import pytest

from aegisai.database.models import TrainingDatasetVersion, TrainingJob
from aegisai.training.contracts import TrainingHyperparameters
from aegisai.training.enums import DatasetStatus, TrainingJobStatus
from aegisai.training.errors import DatasetLifecycleError
from aegisai.training.orchestration import (
    DefaultTrainingOrchestrator,
    TrainingJobSubmissionRequest,
)


@pytest.mark.asyncio
async def test_orchestrator_submit_unapproved_dataset_rejected() -> None:
    """Submitting a job on a non-APPROVED dataset version fails immediately
    with DatasetLifecycleError."""
    mock_dataset_repo = MagicMock()
    mock_dataset_repo.get_version = AsyncMock(
        return_value=TrainingDatasetVersion(
            dataset_id="ds_unapproved",
            version="v1.0",
            status=DatasetStatus.DRAFT.value,
        )
    )

    orchestrator = DefaultTrainingOrchestrator(dataset_repo=mock_dataset_repo)

    req = TrainingJobSubmissionRequest(
        dataset_id="ds_unapproved",
        dataset_version="v1.0",
        base_model_id="tiny-random-gpt2",
        target_model_name="model_test",
        hyperparameters=TrainingHyperparameters(
            learning_rate=1e-4, micro_batch_size=2, num_epochs=1
        ),
    )

    mock_session = AsyncMock()
    with pytest.raises(
        DatasetLifecycleError, match="Only APPROVED dataset versions can be trained on"
    ):
        await orchestrator.submit_job(mock_session, tenant_id=uuid.uuid4(), request=req)


@pytest.mark.asyncio
async def test_orchestrator_submit_approved_dataset_enqueued() -> None:
    """Submitting a job on an APPROVED dataset successfully enqueues the job in QUEUED status."""
    tenant_id = uuid.uuid4()
    mock_dataset_repo = MagicMock()
    mock_dataset_repo.get_version = AsyncMock(
        return_value=TrainingDatasetVersion(
            dataset_id="ds_approved",
            version="v1.0",
            status=DatasetStatus.APPROVED.value,
            materialization_sha256="b" * 64,
        )
    )

    mock_job_repo = MagicMock()
    created_job = TrainingJob(
        job_id="job_001",
        tenant_id=tenant_id,
        status=TrainingJobStatus.QUEUED.value,
        dataset_id="ds_approved",
        dataset_version="v1.0",
        base_model_id="tiny-random-gpt2",
        target_model_name="model_test",
        configuration_checksum="c" * 64,
    )
    mock_job_repo.create_job = AsyncMock(return_value=created_job)
    mock_job_repo.get_active_job_by_idempotency_hash = AsyncMock(return_value=None)

    orchestrator = DefaultTrainingOrchestrator(
        dataset_repo=mock_dataset_repo,
        job_repo=mock_job_repo,
    )

    req = TrainingJobSubmissionRequest(
        dataset_id="ds_approved",
        dataset_version="v1.0",
        base_model_id="tiny-random-gpt2",
        target_model_name="model_test",
        hyperparameters=TrainingHyperparameters(
            learning_rate=1e-4, micro_batch_size=2, num_epochs=1
        ),
    )

    mock_session = AsyncMock()
    job = await orchestrator.submit_job(mock_session, tenant_id=tenant_id, request=req)

    assert job.status == TrainingJobStatus.QUEUED.value
    assert job.job_id == "job_001"
