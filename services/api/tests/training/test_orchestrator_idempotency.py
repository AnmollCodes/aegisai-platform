"""
test_orchestrator_idempotency.py — Re-submission and duplicate claim idempotency tests.
"""

from __future__ import annotations

import uuid
from unittest.mock import AsyncMock, MagicMock

import pytest

from aegisai.database.models import TrainingDatasetVersion, TrainingJob
from aegisai.training.contracts import TrainingHyperparameters
from aegisai.training.enums import DatasetStatus, TrainingJobStatus
from aegisai.training.orchestration import (
    DefaultTrainingOrchestrator,
    TrainingJobSubmissionRequest,
)


@pytest.mark.asyncio
async def test_orchestrator_idempotent_resubmission_returns_existing_job() -> None:
    """Submitting the identical training request returns the active existing job
    without creating duplicate."""
    tenant_id = uuid.uuid4()
    mock_dataset_repo = MagicMock()
    mock_dataset_repo.get_version = AsyncMock(
        return_value=TrainingDatasetVersion(
            dataset_id="ds_test",
            version="v1.0",
            status=DatasetStatus.APPROVED.value,
            materialization_sha256="b" * 64,
        )
    )

    existing_active_job = TrainingJob(
        job_id="job_existing_001",
        tenant_id=tenant_id,
        status=TrainingJobStatus.QUEUED.value,
        dataset_id="ds_test",
        dataset_version="v1.0",
        base_model_id="tiny-random-gpt2",
        target_model_name="model_test",
        configuration_checksum="c" * 64,
    )

    mock_job_repo = MagicMock()
    # Repository create_job returns existing active job when matching idempotency hash is found
    mock_job_repo.create_job = AsyncMock(return_value=existing_active_job)

    orchestrator = DefaultTrainingOrchestrator(
        dataset_repo=mock_dataset_repo,
        job_repo=mock_job_repo,
    )

    req = TrainingJobSubmissionRequest(
        dataset_id="ds_test",
        dataset_version="v1.0",
        base_model_id="tiny-random-gpt2",
        target_model_name="model_test",
        hyperparameters=TrainingHyperparameters(
            learning_rate=1e-4, micro_batch_size=2, num_epochs=1
        ),
        idempotency_key="idemp_key_123",
    )

    mock_session = AsyncMock()
    job1 = await orchestrator.submit_job(mock_session, tenant_id=tenant_id, request=req)
    job2 = await orchestrator.submit_job(mock_session, tenant_id=tenant_id, request=req)

    assert job1.job_id == "job_existing_001"
    assert job2.job_id == "job_existing_001"
    assert job1 is job2
