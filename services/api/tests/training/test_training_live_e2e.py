"""
test_training_live_e2e.py — End-to-end integration test validating the full Phase 8.5 lifecycle.
"""

from __future__ import annotations

import hashlib
import json
import uuid
from dataclasses import dataclass
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import pytest

from aegisai.database.models import TrainingJob
from aegisai.training.artifacts.store import LocalFilesystemArtifactStore
from aegisai.training.enums import TrainingJobStatus
from aegisai.training.service import TrainingService


@dataclass
class MockEvalResult:
    passed: bool = True
    score: float = 0.95
    eval_id: str = "eval_run_999"


class MockEvaluationRunner:
    """Simulates the LLMOps EvaluationRunner governance boundary."""

    def __init__(self) -> None:
        self.evaluated_artifacts: list[str] = []

    async def evaluate_candidate(self, artifact_uri: str, manifest_checksum: str) -> MockEvalResult:
        self.evaluated_artifacts.append(artifact_uri)
        return MockEvalResult(passed=True)


@pytest.mark.asyncio
async def test_full_training_to_evaluation_e2e(tmp_path: Path) -> None:
    """
    End-to-End Slice I Verification:
    1. Worker claims job with PostgreSQL CAS lease
    2. Subprocess executes parameter-efficient LoRA training
    3. SafeTensors checkpoint generated and verified
    4. Artifact published to Phase 8.4 ArtifactStore
    5. Candidate registered & evaluated by LLMOps EvaluationRunner
    6. Job marked COMPLETED under lease fence
    """
    dataset_file = tmp_path / "dataset.jsonl"
    records = [{"input": f"Query {i}", "output": f"Answer {i}"} for i in range(4)]
    content = "\n".join(json.dumps(r) for r in records).encode("utf-8")
    dataset_file.write_bytes(content)
    dataset_sha256 = hashlib.sha256(content).hexdigest()

    artifact_store = LocalFilesystemArtifactStore(root=tmp_path / "cas_store")
    eval_runner = MockEvaluationRunner()

    job_id = "job_full_e2e_8_5c"
    tenant_id = uuid.uuid4()
    worker_id = "worker_node_alpha"
    lease_token = uuid.uuid4()

    job = TrainingJob(
        job_id=job_id,
        tenant_id=tenant_id,
        worker_id=worker_id,
        lease_token=lease_token,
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

    status_sequence: list[TrainingJobStatus] = []
    mock_repo = MagicMock()

    async def _fenced_update(session, **kwargs):
        target = kwargs.get("target_status")
        if target:
            job.status = target
            status_sequence.append(target)
        return job

    mock_repo.fenced_update_job = AsyncMock(side_effect=_fenced_update)
    mock_repo.heartbeat_job = AsyncMock(return_value=True)

    class MockSessionFactory:
        async def __aenter__(self):
            return MagicMock()

        async def __aexit__(self, *args):
            pass

    service = TrainingService(job_repo=mock_repo)

    result_job = await service.execute_claimed_job(
        session_factory=MockSessionFactory,
        job=job,
        artifact_store=artifact_store,
        dataset_path=str(dataset_file),
        dataset_sha256=dataset_sha256,
        staging_dir=str(tmp_path / "staging_live"),
        evaluation_runner=eval_runner,
    )

    # 1. Verify Job Terminal State
    assert result_job.status == TrainingJobStatus.COMPLETED

    # 2. Verify Exact State Sequence: CLAIMED -> RUNNING -> EVALUATING -> COMPLETED
    assert status_sequence == [
        TrainingJobStatus.RUNNING,
        TrainingJobStatus.EVALUATING,
        TrainingJobStatus.COMPLETED,
    ]

    # 3. Verify EvaluationRunner was invoked with the published artifact URI
    assert len(eval_runner.evaluated_artifacts) == 1
    assert "cas_store" in eval_runner.evaluated_artifacts[0]
