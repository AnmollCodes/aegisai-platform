"""
AegisAI — Phase 8.7.2 Training Job API Contracts Test Suite

Tests:
1. Valid JobCreateRequest serialization & parsing
2. Extra fields rejection (mass assignment defense)
3. Invalid job_id / dataset_id / version format rejection
4. Hyperparameters default values and range bounds
"""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from aegisai.training.api_contracts import (
    JobCreateRequest,
)
from aegisai.training.contracts import TrainingHyperparameters


class TestJobAPIContracts:
    """Contract and schema validation suite for Training Job API."""

    def test_job_create_request_valid(self) -> None:
        """Valid JobCreateRequest passes schema validation."""
        req = JobCreateRequest(
            job_id="job_lora_qwen_01",
            dataset_id="customer-support-v1",
            dataset_version="1.0.0",
            base_model_id="Qwen/Qwen2.5-Coder-1.5B-Instruct",
            target_model_name="qwen-coder-support-adapter",
            priority=150,
            requested_runtime_profile="gpu_standard",
            idempotency_key="idemp_key_12345",
        )
        assert req.job_id == "job_lora_qwen_01"
        assert req.dataset_id == "customer-support-v1"
        assert req.dataset_version == "1.0.0"
        assert req.priority == 150
        assert req.hyperparameters.method.value.upper() == "QLORA"

    def test_job_create_request_rejects_extra_fields(self) -> None:
        """Extra fields (mass assignment attempts) must be rejected with ValidationError."""
        with pytest.raises(ValidationError):
            JobCreateRequest.model_validate(
                {
                    "job_id": "job_valid_01",
                    "dataset_id": "customer-support-v1",
                    "dataset_version": "1.0.0",
                    "base_model_id": "base-model",
                    "target_model_name": "target-model",
                    "tenant_id": "attacker-tenant",
                    "status": "APPROVED",
                    "worker_id": "worker-override",
                }
            )

    def test_job_create_request_rejects_invalid_id_regex(self) -> None:
        """Invalid job_id regex (e.g. uppercase or spaces) is rejected."""
        with pytest.raises(ValidationError):
            JobCreateRequest.model_validate(
                {
                    "job_id": "INVALID JOB ID!",
                    "dataset_id": "customer-support-v1",
                    "dataset_version": "1.0.0",
                    "base_model_id": "base-model",
                    "target_model_name": "target-model",
                }
            )

    def test_job_create_hyperparameter_bounds_enforced(self) -> None:
        """Hyperparameter range bounds (e.g. negative learning rate) are enforced."""
        with pytest.raises(ValidationError):
            TrainingHyperparameters(learning_rate=-0.001)

        with pytest.raises(ValidationError):
            TrainingHyperparameters(lora_r=128)  # max is 64
