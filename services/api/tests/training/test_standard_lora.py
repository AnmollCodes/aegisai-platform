"""
test_standard_lora.py — Tests for StandardLoRABackend model preparation and checkpoint output.
"""

from __future__ import annotations

import json
import uuid
from pathlib import Path

import pytest

from aegisai.training.execution.backends.standard_lora import StandardLoRABackend
from aegisai.training.execution.config import TrainingHyperparameters, TrainingJobPlan
from aegisai.training.execution.enums import QuantizationType, TrainingMethod
from aegisai.training.execution.protocols import StepMetrics


def test_standard_lora_train_loop(tmp_path: Path) -> None:
    """StandardLoRABackend executes training loop on CPU and saves SafeTensors adapter."""
    pytest.importorskip("peft", reason="peft package required for standard LoRA execution")

    dataset_file = tmp_path / "dataset.jsonl"
    records = [{"input": f"Sample {i}", "output": f"Target {i}"} for i in range(5)]
    dataset_file.write_text("\n".join(json.dumps(r) for r in records), encoding="utf-8")

    plan = TrainingJobPlan(
        job_id="job_lora_test",
        tenant_id=uuid.uuid4(),
        base_model="tiny-random-gpt2",
        tokenizer="tiny-random-gpt2",
        training_method=TrainingMethod.LORA,
        quantization=QuantizationType.NONE,
        hyperparameters=TrainingHyperparameters(
            max_steps=2,
            batch_size=2,
            max_seq_length=16,
            learning_rate=1e-3,
        ),
        dataset_version_id=uuid.uuid4(),
        dataset_materialization_sha256="dummy_hash",
        dataset_materialized_path=str(dataset_file),
        output_staging_dir=str(tmp_path / "staging"),
    )

    backend = StandardLoRABackend()
    model = backend.prepare_model(plan)
    peft_model = backend.prepare_peft(model, plan)

    # Verify parameter gradient isolation
    trainable_params = sum(p.numel() for p in peft_model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in peft_model.parameters())
    assert trainable_params < total_params
    assert trainable_params > 0

    emitted_metrics: list[StepMetrics] = []

    out_dir = backend.execute_train_loop(
        model=peft_model,
        tokenizer=None,
        dataset_path=dataset_file,
        plan=plan,
        telemetry_callback=lambda m: emitted_metrics.append(m),
    )

    assert len(emitted_metrics) == 2
    assert emitted_metrics[0].step == 0
    assert emitted_metrics[1].step == 1
    assert (out_dir / "adapter_model.safetensors").exists()
    assert (out_dir / "adapter_config.json").exists()
