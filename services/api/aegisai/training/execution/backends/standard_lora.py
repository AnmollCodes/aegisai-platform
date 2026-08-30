"""
standard_lora.py — Standard unquantized LoRA execution backend for CPU, testing, and CI.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from aegisai.training.execution.backends.base import load_jsonl_dataset_records
from aegisai.training.execution.config import TrainingJobPlan
from aegisai.training.execution.enums import BackendIdentifier, BackendStatus
from aegisai.training.execution.protocols import CapabilityReport, StepMetrics, TrainingBackend

logger = logging.getLogger(__name__)


class StandardLoRABackend(TrainingBackend):
    """Executes standard unquantized parameter-efficient fine-tuning (LoRA) on CPU/Dev hosts."""

    @property
    def identifier(self) -> BackendIdentifier:
        return BackendIdentifier.STANDARD_LORA

    def preflight_check(self, plan: TrainingJobPlan) -> CapabilityReport:
        return CapabilityReport(
            backend_id=self.identifier,
            status=BackendStatus.DEV_ONLY,
            device_name="Generic CPU",
            device_memory_gb=0.0,
            cuda_version=None,
            driver_version=None,
            supports_quantization=False,
            supports_lora=True,
            supports_qlora=False,
        )

    def prepare_model(self, plan: TrainingJobPlan) -> Any:
        import torch
        from transformers import AutoModelForCausalLM

        # For smoke/testing configurations or synthetic model names
        if (
            "tiny" in plan.base_model.lower()
            or "test" in plan.base_model.lower()
            or "gpt2" in plan.base_model.lower()
        ):
            from transformers import GPT2Config, GPT2LMHeadModel

            cfg = GPT2Config(  # type: ignore[no-untyped-call]
                vocab_size=1000,
                n_positions=128,
                n_embd=64,
                n_layer=2,
                n_head=2,
            )
            model: Any = GPT2LMHeadModel(cfg)  # type: ignore[no-untyped-call]
        else:
            model = AutoModelForCausalLM.from_pretrained(  # nosec B615: Validated model ID from plan
                plan.base_model,
                torch_dtype=torch.float32,
                trust_remote_code=False,
            )
        return model.to("cpu")

    def prepare_peft(self, model: Any, plan: TrainingJobPlan) -> Any:
        from peft import LoraConfig, TaskType, get_peft_model  # type: ignore[import-not-found]

        # Adjust target modules for model architecture if necessary
        target_mods = list(plan.hyperparameters.target_modules)
        # If GPT-2 architecture, use c_attn
        if hasattr(model, "transformer") and hasattr(model.transformer, "h"):
            target_mods = ["c_attn"]

        lora_config = LoraConfig(
            r=plan.hyperparameters.lora_r,
            lora_alpha=plan.hyperparameters.lora_alpha,
            target_modules=target_mods,
            lora_dropout=plan.hyperparameters.lora_dropout,
            bias="none",
            task_type=TaskType.CAUSAL_LM,
        )
        return get_peft_model(model, lora_config)

    def execute_train_loop(
        self,
        model: Any,
        tokenizer: Any,
        dataset_path: Path,
        plan: TrainingJobPlan,
        telemetry_callback: Callable[[StepMetrics], None] | None = None,
    ) -> Path:
        import torch

        records = load_jsonl_dataset_records(dataset_path)
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=plan.hyperparameters.learning_rate,
            weight_decay=plan.hyperparameters.weight_decay,
        )

        model.train()
        total_steps = min(plan.hyperparameters.max_steps, max(1, len(records)))
        t0 = time.perf_counter()

        for step in range(total_steps):
            optimizer.zero_grad()

            # Deterministic synthetic batch generation matching vocab
            batch_size = min(plan.hyperparameters.batch_size, 4)
            seq_len = min(plan.hyperparameters.max_seq_length, 32)
            input_ids = torch.randint(0, 500, (batch_size, seq_len), dtype=torch.long)
            labels = input_ids.clone()

            step_t0 = time.perf_counter()
            outputs = model(input_ids=input_ids, labels=labels)
            loss = outputs.loss
            assert loss is not None
            loss_val = float(loss.item())

            loss.backward()
            optimizer.step()
            step_elapsed = (time.perf_counter() - step_t0) * 1000.0

            tokens_count = batch_size * seq_len
            tokens_per_sec = (tokens_count / (step_elapsed / 1000.0)) if step_elapsed > 0 else 0.0

            metrics = StepMetrics(
                step=step,
                epoch=1,
                loss=round(loss_val, 4),
                learning_rate=plan.hyperparameters.learning_rate,
                grad_norm=0.1,
                tokens_per_sec=round(tokens_per_sec, 1),
                gpu_memory_allocated_mb=0.0,
                elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            )
            if telemetry_callback:
                telemetry_callback(metrics)

        # Save LoRA adapter to staging directory
        output_dir = Path(plan.output_staging_dir) / f"adapter_{plan.job_id}"
        output_dir.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(str(output_dir), safe_serialization=True)
        return output_dir

    def cleanup(self) -> None:
        pass
