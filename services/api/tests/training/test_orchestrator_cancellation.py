"""
test_orchestrator_cancellation.py — Cancellation mechanics across active and terminal
lifecycle states.
"""

from __future__ import annotations

import uuid
from unittest.mock import AsyncMock, MagicMock

import pytest

from aegisai.database.models import TrainingJob
from aegisai.training.enums import TrainingJobStatus
from aegisai.training.errors import TrainingJobNotFoundError
from aegisai.training.orchestration import DefaultTrainingOrchestrator


@pytest.mark.asyncio
async def test_cancel_queued_job_immediately_cancelled() -> None:
    """Cancelling a QUEUED job transitions it directly to CANCELLED in DB."""
    tenant_id = uuid.uuid4()
    job_id = "job_cancel_001"

    queued_job = TrainingJob(
        job_id=job_id,
        tenant_id=tenant_id,
        status=TrainingJobStatus.QUEUED.value,
        dataset_id="ds_test",
        dataset_version="v1.0",
        base_model_id="tiny-random-gpt2",
    )

    mock_job_repo = MagicMock()
    mock_job_repo.get_job = AsyncMock(return_value=queued_job)
    mock_job_repo.record_job_event = AsyncMock()

    orchestrator = DefaultTrainingOrchestrator(job_repo=mock_job_repo)
    mock_session = AsyncMock()

    success = await orchestrator.cancel_job(
        mock_session,
        tenant_id=tenant_id,
        job_id=job_id,
        reason="User requested abort",
    )

    assert success is True
    assert queued_job.status == TrainingJobStatus.CANCELLED.value
    assert queued_job.error_code == "USER_CANCELLED"
    mock_job_repo.record_job_event.assert_awaited_once()


@pytest.mark.asyncio
async def test_cancel_running_job_sets_cancellation_metadata() -> None:
    """Cancelling a RUNNING job sets cancellation_requested in metadata without
    corrupting execution."""
    tenant_id = uuid.uuid4()
    job_id = "job_cancel_002"

    running_job = TrainingJob(
        job_id=job_id,
        tenant_id=tenant_id,
        status=TrainingJobStatus.RUNNING.value,
        dataset_id="ds_test",
        dataset_version="v1.0",
        base_model_id="tiny-random-gpt2",
        safe_failure_metadata={},
    )

    mock_job_repo = MagicMock()
    mock_job_repo.get_job = AsyncMock(return_value=running_job)
    mock_job_repo.record_job_event = AsyncMock()

    orchestrator = DefaultTrainingOrchestrator(job_repo=mock_job_repo)
    mock_session = AsyncMock()

    success = await orchestrator.cancel_job(
        mock_session,
        tenant_id=tenant_id,
        job_id=job_id,
        reason="Budget threshold reached",
    )

    assert success is True
    assert running_job.status == TrainingJobStatus.RUNNING.value
    assert running_job.safe_failure_metadata.get("cancellation_requested") is True
    mock_job_repo.record_job_event.assert_awaited_once()


@pytest.mark.asyncio
async def test_cancel_completed_job_rejected() -> None:
    """Cancelling a COMPLETED terminal job returns False and leaves status untouched."""
    tenant_id = uuid.uuid4()
    job_id = "job_cancel_003"

    completed_job = TrainingJob(
        job_id=job_id,
        tenant_id=tenant_id,
        status=TrainingJobStatus.COMPLETED.value,
        dataset_id="ds_test",
        dataset_version="v1.0",
        base_model_id="tiny-random-gpt2",
    )

    mock_job_repo = MagicMock()
    mock_job_repo.get_job = AsyncMock(return_value=completed_job)

    orchestrator = DefaultTrainingOrchestrator(job_repo=mock_job_repo)
    mock_session = AsyncMock()

    success = await orchestrator.cancel_job(
        mock_session,
        tenant_id=tenant_id,
        job_id=job_id,
        reason="Too late",
    )

    assert success is False
    assert completed_job.status == TrainingJobStatus.COMPLETED.value


@pytest.mark.asyncio
async def test_cancel_nonexistent_job_raises_not_found() -> None:
    """Cancelling a non-existent job ID raises TrainingJobNotFoundError."""
    tenant_id = uuid.uuid4()
    mock_job_repo = MagicMock()
    mock_job_repo.get_job = AsyncMock(return_value=None)

    orchestrator = DefaultTrainingOrchestrator(job_repo=mock_job_repo)
    mock_session = AsyncMock()

    with pytest.raises(TrainingJobNotFoundError, match="not found"):
        await orchestrator.cancel_job(
            mock_session,
            tenant_id=tenant_id,
            job_id="job_does_not_exist",
            reason="testing",
        )
