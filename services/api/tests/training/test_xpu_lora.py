"""
test_xpu_lora.py — Tests for IntelXPULoRABackend with XPU capability gating.
"""

from __future__ import annotations

import uuid
from pathlib import Path

import pytest

from aegisai.training.execution.backends.intel_xpu_lora import IntelXPULoRABackend
from aegisai.training.execution.config import TrainingHyperparameters, TrainingJobPlan
from aegisai.training.execution.enums import BackendStatus, QuantizationType, TrainingMethod
from aegisai.training.execution.errors import TrainingHardwareCapabilityError


def _make_xpu_plan(tmp_path: Path) -> TrainingJobPlan:
    return TrainingJobPlan(
        job_id="job_xpu_test",
        tenant_id=uuid.uuid4(),
        base_model="tiny-random-gpt2",
        tokenizer="tiny-random-gpt2",
        training_method=TrainingMethod.LORA,
        quantization=QuantizationType.NONE,
        hyperparameters=TrainingHyperparameters(max_steps=1),
        dataset_version_id=uuid.uuid4(),
        dataset_materialization_sha256="dummy",
        dataset_materialized_path=str(tmp_path / "dataset.jsonl"),
        output_staging_dir=str(tmp_path / "staging"),
    )


def test_intel_xpu_preflight_on_non_xpu_host(tmp_path: Path) -> None:
    """IntelXPULoRABackend preflight returns BLOCKED when XPU is unavailable in runtime."""
    import torch

    backend = IntelXPULoRABackend()
    plan = _make_xpu_plan(tmp_path)

    xpu_available = getattr(torch, "xpu", None) is not None and torch.xpu.is_available()
    if not xpu_available:
        report = backend.preflight_check(plan)
        assert report.status == BackendStatus.BLOCKED
        assert "Intel XPU backend is not available" in (report.rejection_reason or "")
        with pytest.raises(TrainingHardwareCapabilityError):
            backend.prepare_model(plan)
