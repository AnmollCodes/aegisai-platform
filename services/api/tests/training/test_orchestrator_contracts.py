"""
test_orchestrator_contracts.py — Contract tests for DefaultTrainingOrchestrator.
"""

from __future__ import annotations

import uuid
from unittest.mock import MagicMock

import pytest

from aegisai.training.contracts import TrainingHyperparameters
from aegisai.training.enums import JobPriority, ReproducibilityLevel, TrainingJobStatus
from aegisai.training.orchestration import (
    DefaultTrainingOrchestrator,
    TrainingJobResponse,
    TrainingJobSubmissionRequest,
    TrainingOrchestrationConfig,
    TrainingOrchestrator,
)


def test_orchestrator_protocol_conformance() -> None:
    """DefaultTrainingOrchestrator implements the TrainingOrchestrator Protocol."""
    orchestrator = DefaultTrainingOrchestrator()
    assert isinstance(orchestrator, TrainingOrchestrator)


def test_orchestration_config_validation() -> None:
    """TrainingOrchestrationConfig validates timing invariants and safety margins."""
    config = TrainingOrchestrationConfig(
        heartbeat_interval_seconds=10.0,
        lease_timeout_seconds=300,
        reconciliation_interval_seconds=60,
    )
    assert config.heartbeat_interval_seconds == 10.0
    assert config.lease_timeout_seconds == 300
    assert config.reconciliation_interval_seconds == 60

    # Safety margin violation: lease_timeout < heartbeat * 3
    with pytest.raises(ValueError, match="must be at least 3x heartbeat_interval_seconds"):
        TrainingOrchestrationConfig(
            heartbeat_interval_seconds=30.0,
            lease_timeout_seconds=30,  # Invalid: equates heartbeat to lease timeout
        )

    with pytest.raises(ValueError, match="must be positive"):
        TrainingOrchestrationConfig(heartbeat_interval_seconds=0.0)


def test_submission_request_and_response_dataclasses() -> None:
    """Submission and response models enforce strict typing and field invariants."""
    tenant_id = uuid.uuid4()
    req = TrainingJobSubmissionRequest(
        dataset_id="ds_test",
        dataset_version="v1.0",
        base_model_id="tiny-random-gpt2",
        target_model_name="model_test_01",
        hyperparameters=TrainingHyperparameters(
            learning_rate=1e-4,
            micro_batch_size=2,
            num_epochs=1,
        ),
        priority=JobPriority.HIGH,
        reproducibility_level=ReproducibilityLevel.BITWISE_VERIFIED,
    )
    assert req.dataset_id == "ds_test"
    assert req.priority == JobPriority.HIGH

    resp = TrainingJobResponse(
        job_id="job_001",
        tenant_id=tenant_id,
        status=TrainingJobStatus.QUEUED,
        dataset_id="ds_test",
        dataset_version="v1.0",
        base_model_id="tiny-random-gpt2",
        target_model_name="model_test_01",
        configuration_checksum="a" * 64,
        created_at=MagicMock(),
    )
    assert resp.job_id == "job_001"
    assert resp.status == TrainingJobStatus.QUEUED
