"""
test_orchestrator_evaluation.py — Candidate quality evaluation gating under
DefaultTrainingOrchestrator.
"""

from __future__ import annotations

import json
import uuid
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import pytest

from aegisai.database.models import TrainingDatasetVersion, TrainingJob
from aegisai.training.artifacts.store import LocalFilesystemArtifactStore
from aegisai.training.enums import DatasetStatus, TrainingJobStatus
from aegisai.training.execution.errors import TrainingExecutionError
from aegisai.training.orchestration import DefaultTrainingOrchestrator


@pytest.mark.asyncio
async def test_orchestrator_eval_runner_failure_blocks_completion(tmp_path: Path) -> None:
    """When EvaluationRunner returns passed=False, orchestrator raises
    TrainingExecutionError and marks job FAILED."""
    dataset_file = tmp_path / "ds.jsonl"
    records = [{"input": "Hello", "output": "World"}]
    import hashlib

    raw_content = "\n".join(json.dumps(r) for r in records).encode("utf-8")
    dataset_file.write_bytes(raw_content)
    sha256 = hashlib.sha256(raw_content).hexdigest()

    store_dir = tmp_path / "cas_store"
    artifact_store = LocalFilesystemArtifactStore(root=store_dir)

    tenant_id = uuid.uuid4()
    job_id = "job_eval_fail_001"

    job = TrainingJob(
        job_id=job_id,
        tenant_id=tenant_id,
        worker_id="worker_eval_01",
        lease_token=uuid.uuid4(),
        lease_epoch=1,
        dataset_id="ds_eval",
        dataset_version="v1.0",
        base_model_id="tiny-random-gpt2",
        status=TrainingJobStatus.VALIDATING.value,
        hyperparameters={"max_steps": 1, "batch_size": 2, "learning_rate": 1e-3},
    )

    mock_dataset_repo = MagicMock()
    mock_dataset_repo.get_version = AsyncMock(
        return_value=TrainingDatasetVersion(
            dataset_id="ds_eval",
            version="v1.0",
            status=DatasetStatus.APPROVED.value,
            materialization_sha256=sha256,
            storage_uri=str(dataset_file),
        )
    )

    mock_job_repo = MagicMock()
    mock_job_repo.claim_job_for_worker = AsyncMock(return_value=job)

    # Track status transitions
    status_history: list[str] = []

    async def _fenced_update(session, **kwargs):
        target = kwargs.get("target_status")
        if target:
            val = target.value if hasattr(target, "value") else str(target)
            job.status = val
            status_history.append(val)
        return job

    mock_job_repo.fenced_update_job = AsyncMock(side_effect=_fenced_update)
    mock_job_repo.heartbeat_job = AsyncMock(return_value=True)

    # EvaluationRunner returns passed=False
    mock_eval_runner = MagicMock()
    mock_eval_runner.evaluate_candidate = AsyncMock(
        return_value=MagicMock(passed=False, message="Regression threshold breached")
    )

    class TestSessionFactory:
        async def __aenter__(self):
            return MagicMock()

        async def __aexit__(self, *args):
            pass

    orchestrator = DefaultTrainingOrchestrator(
        dataset_repo=mock_dataset_repo,
        job_repo=mock_job_repo,
        artifact_store=artifact_store,
        evaluation_runner=mock_eval_runner,
    )

    with pytest.raises(TrainingExecutionError, match="Candidate adapter evaluation failed"):
        await orchestrator.process_next_job(
            session_factory=TestSessionFactory,
            worker_id="worker_eval_01",
        )

    assert TrainingJobStatus.FAILED.value in status_history
    assert TrainingJobStatus.COMPLETED.value not in status_history
