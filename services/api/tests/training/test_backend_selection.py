"""
test_backend_selection.py — Tests for deterministic backend selection and zero-silent-downgrade.
"""

from __future__ import annotations

import uuid

import pytest

from aegisai.training.execution.capability import TrainingCapabilityResolver
from aegisai.training.execution.config import TrainingHyperparameters, TrainingJobPlan
from aegisai.training.execution.enums import (
    BackendIdentifier,
    BackendStatus,
    QuantizationType,
    TrainingMethod,
)
from aegisai.training.execution.errors import TrainingHardwareCapabilityError
from aegisai.training.execution.protocols import CapabilityReport


def _create_plan(
    method: TrainingMethod = TrainingMethod.LORA,
    quantization: QuantizationType = QuantizationType.NONE,
) -> TrainingJobPlan:
    return TrainingJobPlan(
        job_id="job_test_selection",
        tenant_id=uuid.uuid4(),
        base_model="meta-llama/Llama-3.1-8B",
        tokenizer="meta-llama/Llama-3.1-8B",
        training_method=method,
        quantization=quantization,
        hyperparameters=TrainingHyperparameters(),
        dataset_version_id=uuid.uuid4(),
        dataset_materialization_sha256=(
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        ),
        dataset_materialized_path="/staging/dataset.jsonl",
        output_staging_dir="/staging/output",
    )


def test_qlora_rejected_when_no_cuda() -> None:
    """Zero silent downgrade: QLoRA requested without CUDA raises error."""
    plan = _create_plan(method=TrainingMethod.QLORA, quantization=QuantizationType.FOUR_BIT)

    cpu_report = CapabilityReport(
        backend_id=BackendIdentifier.STANDARD_LORA,
        status=BackendStatus.DEV_ONLY,
        device_name="Generic Host CPU",
        device_memory_gb=0.0,
        cuda_version=None,
        driver_version=None,
        supports_quantization=False,
        supports_lora=True,
        supports_qlora=False,
        rejection_reason="No CUDA GPU",
    )

    with (
        pytest.raises(TrainingHardwareCapabilityError, match="requires a validated CUDA 4-bit"),
        pytest.MonkeyPatch.context() as mp,
    ):
        mp.setattr(
            TrainingCapabilityResolver,
            "detect_capabilities",
            classmethod(lambda cls: cpu_report),
        )
        TrainingCapabilityResolver.resolve_backend(plan)


def test_qlora_rejected_when_xpu_only() -> None:
    """Zero silent downgrade: QLoRA requested on Intel XPU raises error."""
    plan = _create_plan(method=TrainingMethod.QLORA, quantization=QuantizationType.FOUR_BIT)

    xpu_report = CapabilityReport(
        backend_id=BackendIdentifier.INTEL_XPU_LORA,
        status=BackendStatus.GATED,
        device_name="Intel Arc 140V GPU",
        device_memory_gb=16.0,
        cuda_version=None,
        driver_version=None,
        supports_quantization=False,
        supports_lora=True,
        supports_qlora=False,
        rejection_reason="Intel XPU QLoRA unproven",
    )

    with (
        pytest.raises(TrainingHardwareCapabilityError, match="requires a validated CUDA 4-bit"),
        pytest.MonkeyPatch.context() as mp,
    ):
        mp.setattr(
            TrainingCapabilityResolver,
            "detect_capabilities",
            classmethod(lambda cls: xpu_report),
        )
        TrainingCapabilityResolver.resolve_backend(plan)


def test_config_hash_determinism_and_mutation() -> None:
    """Config hash is deterministic and changes upon any parameter mutation."""
    plan1 = _create_plan()
    assert plan1.compute_config_hash() == plan1.compute_config_hash()

    # Mutation to hyperparameter changes hash
    plan_mutated = TrainingJobPlan(
        job_id=plan1.job_id,
        tenant_id=plan1.tenant_id,
        base_model=plan1.base_model,
        tokenizer=plan1.tokenizer,
        training_method=plan1.training_method,
        quantization=plan1.quantization,
        hyperparameters=TrainingHyperparameters(learning_rate=1e-3),  # Mutated
        dataset_version_id=plan1.dataset_version_id,
        dataset_materialization_sha256=plan1.dataset_materialization_sha256,
        dataset_materialized_path=plan1.dataset_materialized_path,
        output_staging_dir=plan1.output_staging_dir,
    )
    assert plan1.compute_config_hash() != plan_mutated.compute_config_hash()
