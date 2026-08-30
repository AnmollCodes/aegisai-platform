"""
test_cuda_qlora.py — Tests for CUDAQLoRABackend and CUDALoRABackend with live GPU gating.
"""

from __future__ import annotations

import os
import uuid
from pathlib import Path

import pytest

from aegisai.training.execution.backends.cuda_qlora import CUDAQLoRABackend
from aegisai.training.execution.config import TrainingHyperparameters, TrainingJobPlan
from aegisai.training.execution.enums import BackendStatus, QuantizationType, TrainingMethod
from aegisai.training.execution.errors import TrainingHardwareCapabilityError


def _make_cuda_plan(
    tmp_path: Path,
    method: TrainingMethod = TrainingMethod.QLORA,
) -> TrainingJobPlan:
    q_type = QuantizationType.FOUR_BIT if method == TrainingMethod.QLORA else QuantizationType.NONE
    return TrainingJobPlan(
        job_id="job_cuda_test",
        tenant_id=uuid.uuid4(),
        base_model="tiny-random-gpt2",
        tokenizer="tiny-random-gpt2",
        training_method=method,
        quantization=q_type,
        hyperparameters=TrainingHyperparameters(max_steps=1),
        dataset_version_id=uuid.uuid4(),
        dataset_materialization_sha256="dummy",
        dataset_materialized_path=str(tmp_path / "dataset.jsonl"),
        output_staging_dir=str(tmp_path / "staging"),
    )


def test_cuda_qlora_preflight_on_cpu_host(tmp_path: Path) -> None:
    """CUDAQLoRABackend preflight returns BLOCKED when CUDA is unavailable."""
    import torch

    backend = CUDAQLoRABackend()
    plan = _make_cuda_plan(tmp_path)

    if not torch.cuda.is_available():
        report = backend.preflight_check(plan)
        assert report.status == BackendStatus.BLOCKED
        assert "NVIDIA CUDA is not available" in (report.rejection_reason or "")
        with pytest.raises(TrainingHardwareCapabilityError):
            backend.prepare_model(plan)


@pytest.mark.skipif(
    os.environ.get("AEGIS_TRAINING_GPU_TEST") != "1",
    reason="Live GPU execution test requires AEGIS_TRAINING_GPU_TEST=1",
)
def test_cuda_qlora_live_gpu_execution(tmp_path: Path) -> None:
    """Live GPU test executing actual CUDA forward/backward/LoRA step."""
    import torch

    if not torch.cuda.is_available():
        pytest.skip("NVIDIA CUDA hardware not detected.")

    backend = CUDAQLoRABackend()
    plan = _make_cuda_plan(tmp_path)
    model = backend.prepare_model(plan)
    peft_model = backend.prepare_peft(model, plan)

    out_dir = backend.execute_train_loop(
        model=peft_model,
        tokenizer=None,
        dataset_path=Path(plan.dataset_materialized_path),
        plan=plan,
    )
    assert (out_dir / "adapter_model.safetensors").exists()
    backend.cleanup()
