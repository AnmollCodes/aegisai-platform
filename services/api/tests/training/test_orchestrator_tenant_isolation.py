"""
test_orchestrator_tenant_isolation.py — Multi-tenant boundary and namespace isolation tests.
"""

from __future__ import annotations

import uuid
from unittest.mock import AsyncMock, MagicMock

import pytest

from aegisai.training.contracts import TrainingHyperparameters
from aegisai.training.errors import DatasetLifecycleError, TrainingJobNotFoundError
from aegisai.training.orchestration import (
    DefaultTrainingOrchestrator,
    TrainingJobSubmissionRequest,
)


@pytest.mark.asyncio
async def test_tenant_cannot_submit_job_against_other_tenant_dataset() -> None:
    """A tenant attempting to train on another tenant's dataset is blocked
    with DatasetLifecycleError."""
    tenant_a = uuid.uuid4()
    tenant_b = uuid.uuid4()

    mock_dataset_repo = MagicMock()

    # get_version returns None when querying for tenant_b on tenant_a's dataset
    async def _get_version(session, *, tenant_id, dataset_id, version):
        if tenant_id == tenant_a:
            return MagicMock(status="APPROVED")
        return None

    mock_dataset_repo.get_version = AsyncMock(side_effect=_get_version)

    orchestrator = DefaultTrainingOrchestrator(dataset_repo=mock_dataset_repo)

    req = TrainingJobSubmissionRequest(
        dataset_id="ds_tenant_A",
        dataset_version="v1.0",
        base_model_id="tiny-random-gpt2",
        target_model_name="model_test",
        hyperparameters=TrainingHyperparameters(
            learning_rate=1e-4, micro_batch_size=2, num_epochs=1
        ),
    )

    mock_session = AsyncMock()
    # Tenant B attempt fails
    with pytest.raises(DatasetLifecycleError, match="not found for tenant"):
        await orchestrator.submit_job(mock_session, tenant_id=tenant_b, request=req)


@pytest.mark.asyncio
async def test_tenant_cannot_cancel_other_tenant_job() -> None:
    """A tenant attempting to cancel a job belonging to another tenant raises
    TrainingJobNotFoundError."""
    tenant_a = uuid.uuid4()
    tenant_b = uuid.uuid4()

    mock_job_repo = MagicMock()

    async def _get_job(session, *, tenant_id, job_id):
        if tenant_id == tenant_a:
            return MagicMock(status="RUNNING")
        return None

    mock_job_repo.get_job = AsyncMock(side_effect=_get_job)

    orchestrator = DefaultTrainingOrchestrator(job_repo=mock_job_repo)
    mock_session = AsyncMock()

    with pytest.raises(TrainingJobNotFoundError, match="not found for tenant"):
        await orchestrator.cancel_job(
            mock_session,
            tenant_id=tenant_b,
            job_id="job_tenant_A_001",
            reason="Malicious cancel attempt",
        )
