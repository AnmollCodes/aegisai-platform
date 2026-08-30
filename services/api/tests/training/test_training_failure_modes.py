"""
test_training_failure_modes.py — Tests for failure taxonomy, lease fencing, and error mapping.
"""

from __future__ import annotations

import hashlib
import json
import uuid
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import pytest

from aegisai.database.models import TrainingJob
from aegisai.training.enums import TrainingJobStatus
from aegisai.training.execution.errors import (
    DatasetChecksumMismatchError,
    TrainingHardwareCapabilityError,
    TrainingLeaseLostError,
    TrainingSubprocessCrashError,
    TrainingTimeoutError,
)
from aegisai.training.execution.worker import TrainingWorkerExecutor


def test_error_mapping_hierarchy() -> None:
    """All execution exceptions derive from TrainingExecutionError."""
    from aegisai.training.execution.errors import TrainingExecutionError

    assert issubclass(TrainingHardwareCapabilityError, TrainingExecutionError)
    assert issubclass(DatasetChecksumMismatchError, TrainingExecutionError)
    assert issubclass(TrainingTimeoutError, TrainingExecutionError)
    assert issubclass(TrainingLeaseLostError, TrainingExecutionError)
    assert issubclass(TrainingSubprocessCrashError, TrainingExecutionError)


@pytest.mark.asyncio
async def test_worker_lease_loss_stops_execution(tmp_path: Path) -> None:
    """When heartbeat detects lease loss, executor raises TrainingLeaseLostError and halts."""
    mock_job_repo = MagicMock()
    mock_job_repo.fenced_update_job = AsyncMock(
        return_value=TrainingJob(
            job_id="job_lease_loss",
            tenant_id=uuid.uuid4(),
            worker_id="worker_lost",
            lease_token=uuid.uuid4(),
            lease_epoch=1,
            base_model_id="tiny-random-gpt2",
            hyperparameters={"max_steps": 10},
            status=TrainingJobStatus.RUNNING,
        )
    )
    # Simulate heartbeat returning False (lease expired or worker superseded)
    mock_job_repo.heartbeat_job = AsyncMock(return_value=False)

    mock_store = MagicMock()

    executor = TrainingWorkerExecutor(
        job_repo=mock_job_repo,
        artifact_store=mock_store,
        heartbeat_interval_seconds=0.01,
    )

    dataset_file = tmp_path / "dataset.jsonl"
    dataset_file.write_text(json.dumps({"input": "a", "output": "b"}), encoding="utf-8")
    sha256 = hashlib.sha256(dataset_file.read_bytes()).hexdigest()

    job = TrainingJob(
        job_id="job_lease_loss",
        tenant_id=uuid.uuid4(),
        worker_id="worker_lost",
        lease_token=uuid.uuid4(),
        lease_epoch=1,
        base_model_id="tiny-random-gpt2",
        status=TrainingJobStatus.VALIDATING,
        hyperparameters={"max_steps": 10},
    )

    class DummySessionFactory:
        async def __aenter__(self):
            return MagicMock()

        async def __aexit__(self, *args):
            pass

    with pytest.raises(TrainingLeaseLostError, match="Lease lost on job"):
        await executor.execute_job(
            session_factory=DummySessionFactory,
            job=job,
            dataset_path=str(dataset_file),
            dataset_sha256=sha256,
            staging_dir=str(tmp_path / "staging"),
        )
