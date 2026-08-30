"""
runner.py — CLI entrypoint executed strictly inside the isolated training subprocess.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import uuid
from pathlib import Path
from typing import Any

from aegisai.training.execution.capability import TrainingCapabilityResolver
from aegisai.training.execution.config import TrainingHyperparameters, TrainingJobPlan
from aegisai.training.execution.enums import QuantizationType, TrainingMethod
from aegisai.training.execution.errors import DatasetChecksumMismatchError
from aegisai.training.execution.protocols import StepMetrics
from aegisai.training.execution.telemetry import NumericTelemetryEmitter


def _deserialize_plan(data: dict[str, Any]) -> TrainingJobPlan:
    hp_data = data["hyperparameters"]
    hp = TrainingHyperparameters(
        learning_rate=float(hp_data.get("learning_rate", 2e-4)),
        batch_size=int(hp_data.get("batch_size", 4)),
        gradient_accumulation_steps=int(hp_data.get("gradient_accumulation_steps", 4)),
        max_seq_length=int(hp_data.get("max_seq_length", 2048)),
        max_steps=int(hp_data.get("max_steps", 500)),
        max_epochs=int(hp_data.get("max_epochs", 3)),
        warmup_steps=int(hp_data.get("warmup_steps", 20)),
        weight_decay=float(hp_data.get("weight_decay", 0.01)),
        seed=int(hp_data.get("seed", 42)),
        lora_r=int(hp_data.get("lora_r", 16)),
        lora_alpha=int(hp_data.get("lora_alpha", 32)),
        lora_dropout=float(hp_data.get("lora_dropout", 0.05)),
        target_modules=tuple(hp_data.get("target_modules", ("q_proj", "v_proj"))),
        gradient_checkpointing=bool(hp_data.get("gradient_checkpointing", True)),
        optimizer=str(hp_data.get("optimizer", "adamw_torch")),
        lr_scheduler_type=str(hp_data.get("lr_scheduler_type", "cosine")),
    )
    return TrainingJobPlan(
        job_id=str(data["job_id"]),
        tenant_id=uuid.UUID(str(data["tenant_id"])),
        base_model=str(data["base_model"]),
        tokenizer=str(data["tokenizer"]),
        training_method=TrainingMethod(str(data["training_method"])),
        quantization=QuantizationType(str(data["quantization"])),
        hyperparameters=hp,
        dataset_version_id=uuid.UUID(str(data["dataset_version_id"])),
        dataset_materialization_sha256=str(data["dataset_materialization_sha256"]),
        dataset_materialized_path=str(data["dataset_materialized_path"]),
        output_staging_dir=str(data["output_staging_dir"]),
    )


def verify_dataset_integrity(file_path: Path, expected_sha256: str) -> None:
    """Stream file bytes and verify exact match with expected SHA-256."""
    if not file_path.exists():
        raise DatasetChecksumMismatchError(f"Materialized dataset file does not exist: {file_path}")
    hasher = hashlib.sha256()
    with open(file_path, "rb") as f:
        while chunk := f.read(65536):
            hasher.update(chunk)
    actual = hasher.hexdigest()
    if actual != expected_sha256:
        raise DatasetChecksumMismatchError(
            f"Dataset materialization checksum mismatch. Expected {expected_sha256}, got {actual}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="AegisAI Training Subprocess Runner")
    parser.add_argument("--plan", type=Path, required=True, help="Path to JSON training plan")
    args = parser.parse_args()

    if not args.plan.exists():
        sys.stderr.write(f"Plan file not found: {args.plan}\n")
        sys.exit(1)

    try:
        with open(args.plan, encoding="utf-8") as f:
            plan_data = json.load(f)
        plan = _deserialize_plan(plan_data)

        # 1. Verify Dataset Cryptographic Checksum
        dataset_file = Path(plan.dataset_materialized_path)
        verify_dataset_integrity(dataset_file, plan.dataset_materialization_sha256)

        # 2. Resolve Backend
        backend = TrainingCapabilityResolver.resolve_backend(plan)

        # 3. Telemetry Callback emitting strictly JSON-Lines to stdout
        def emit_telemetry(metrics: StepMetrics) -> None:
            json_line = NumericTelemetryEmitter.serialize_metric(metrics)
            sys.stdout.write(json_line + "\n")
            sys.stdout.flush()

        # 4. Load Models & Tokenizer
        model = backend.prepare_model(plan)
        peft_model = backend.prepare_peft(model, plan)

        # 5. Execute Training Loop
        adapter_output_dir = backend.execute_train_loop(
            model=peft_model,
            tokenizer=None,
            dataset_path=dataset_file,
            plan=plan,
            telemetry_callback=emit_telemetry,
        )

        # 6. Validate SafeTensors Checkpoint Header
        from aegisai.training.artifacts.verifier import validate_safetensors_header

        sf_path = adapter_output_dir / "adapter_model.safetensors"
        if sf_path.exists():
            validate_safetensors_header(sf_path)

        backend.cleanup()

        # Output final result event
        final_event = {
            "event_type": "TRAINING_COMPLETE",
            "job_id": plan.job_id,
            "adapter_dir": str(adapter_output_dir),
            "status": "SUCCESS",
        }
        sys.stdout.write(json.dumps(final_event) + "\n")
        sys.stdout.flush()
        sys.exit(0)

    except Exception as exc:
        err_event = {
            "event_type": "TRAINING_ERROR",
            "error_type": exc.__class__.__name__,
            "error_message": str(exc),
        }
        sys.stderr.write(json.dumps(err_event) + "\n")
        sys.stderr.flush()
        sys.exit(1)


if __name__ == "__main__":
    main()
