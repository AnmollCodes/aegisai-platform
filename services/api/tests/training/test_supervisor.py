"""
test_supervisor.py — Tests for TrainingSubprocessSupervisor lifecycle, timeouts, and signals.
"""

from __future__ import annotations

import hashlib
import json
import uuid
from pathlib import Path

import pytest

from aegisai.training.execution.config import TrainingHyperparameters, TrainingJobPlan
from aegisai.training.execution.enums import QuantizationType, TrainingMethod
from aegisai.training.execution.errors import (
    DatasetChecksumMismatchError,
    TrainingHardwareCapabilityError,
)
from aegisai.training.execution.protocols import StepMetrics
from aegisai.training.execution.supervisor import TrainingSubprocessSupervisor


@pytest.fixture
def sample_dataset(tmp_path: Path) -> tuple[Path, str]:
    dataset_file = tmp_path / "dataset.jsonl"
    records = [{"input": "Hello", "output": "World"} for _ in range(5)]
    content = "\n".join(json.dumps(r) for r in records).encode("utf-8")
    dataset_file.write_bytes(content)
    sha256 = hashlib.sha256(content).hexdigest()
    return dataset_file, sha256


@pytest.mark.asyncio
async def test_supervisor_end_to_end_standard_lora(
    tmp_path: Path, sample_dataset: tuple[Path, str]
) -> None:
    """Supervisor runs training subprocess to completion and streams StepMetrics."""
    dataset_file, sha256 = sample_dataset
    staging_dir = tmp_path / "staging_output"

    plan = TrainingJobPlan(
        job_id="job_sup_test",
        tenant_id=uuid.uuid4(),
        base_model="tiny-random-gpt2",
        tokenizer="tiny-random-gpt2",
        training_method=TrainingMethod.LORA,
        quantization=QuantizationType.NONE,
        hyperparameters=TrainingHyperparameters(
            max_steps=3,
            batch_size=2,
            max_seq_length=16,
            learning_rate=1e-3,
        ),
        dataset_version_id=uuid.uuid4(),
        dataset_materialization_sha256=sha256,
        dataset_materialized_path=str(dataset_file),
        output_staging_dir=str(staging_dir),
    )

    supervisor = TrainingSubprocessSupervisor(plan)
    events: list[StepMetrics | dict] = []

    async for event in supervisor.execute(timeout_seconds=120, step_timeout_seconds=60.0):
        events.append(event)

    # Verify streamed StepMetrics
    step_metrics = [e for e in events if isinstance(e, StepMetrics)]
    assert len(step_metrics) >= 1
    assert step_metrics[0].step == 0
    assert step_metrics[0].loss > 0.0

    # Verify final completion event
    complete_events = [
        e for e in events if isinstance(e, dict) and e.get("event_type") == "TRAINING_COMPLETE"
    ]
    assert len(complete_events) == 1
    assert complete_events[0]["status"] == "SUCCESS"

    # Verify SafeTensors adapter output file was generated
    adapter_dir = Path(complete_events[0]["adapter_dir"])
    assert (adapter_dir / "adapter_model.safetensors").exists()
    assert (adapter_dir / "adapter_config.json").exists()


@pytest.mark.asyncio
async def test_supervisor_dataset_checksum_mismatch(
    tmp_path: Path, sample_dataset: tuple[Path, str]
) -> None:
    """Supervisor captures DatasetChecksumMismatchError if dataset is tampered."""
    dataset_file, _ = sample_dataset
    staging_dir = tmp_path / "staging_tamper"

    plan = TrainingJobPlan(
        job_id="job_tamper_test",
        tenant_id=uuid.uuid4(),
        base_model="tiny-random-gpt2",
        tokenizer="tiny-random-gpt2",
        training_method=TrainingMethod.LORA,
        quantization=QuantizationType.NONE,
        hyperparameters=TrainingHyperparameters(max_steps=1),
        dataset_version_id=uuid.uuid4(),
        dataset_materialization_sha256=(
            "badbadbadbadbadbadbadbadbadbadbadbadbadbadbadbadbadbadbadbadbadbad"
        ),
        dataset_materialized_path=str(dataset_file),
        output_staging_dir=str(staging_dir),
    )

    supervisor = TrainingSubprocessSupervisor(plan)
    with pytest.raises(
        DatasetChecksumMismatchError, match="Dataset materialization checksum mismatch"
    ):
        async for _ in supervisor.execute(timeout_seconds=30):
            pass


@pytest.mark.asyncio
async def test_supervisor_qlora_capability_rejection(
    tmp_path: Path, sample_dataset: tuple[Path, str]
) -> None:
    """Supervisor captures TrainingHardwareCapabilityError on host without CUDA."""
    dataset_file, sha256 = sample_dataset
    staging_dir = tmp_path / "staging_qlora_fail"

    plan = TrainingJobPlan(
        job_id="job_qlora_reject",
        tenant_id=uuid.uuid4(),
        base_model="meta-llama/Llama-3.1-8B",
        tokenizer="meta-llama/Llama-3.1-8B",
        training_method=TrainingMethod.QLORA,
        quantization=QuantizationType.FOUR_BIT,
        hyperparameters=TrainingHyperparameters(max_steps=1),
        dataset_version_id=uuid.uuid4(),
        dataset_materialization_sha256=sha256,
        dataset_materialized_path=str(dataset_file),
        output_staging_dir=str(staging_dir),
    )

    supervisor = TrainingSubprocessSupervisor(plan)
    with pytest.raises(TrainingHardwareCapabilityError):
        async for _ in supervisor.execute(timeout_seconds=30):
            pass
