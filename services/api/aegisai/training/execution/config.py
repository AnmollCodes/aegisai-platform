"""
config.py — Immutable training configuration schemas and canonical cryptographic hashing.
"""

from __future__ import annotations

import hashlib
import json
import uuid
from dataclasses import asdict, dataclass
from typing import Any

from aegisai.training.execution.enums import QuantizationType, TrainingMethod


@dataclass(frozen=True)
class TrainingHyperparameters:
    """Immutable hyperparameters governing model optimization and adapter geometry."""

    learning_rate: float = 2e-4
    batch_size: int = 4
    gradient_accumulation_steps: int = 4
    max_seq_length: int = 2048
    max_steps: int = 500
    max_epochs: int = 3
    warmup_steps: int = 20
    weight_decay: float = 0.01
    seed: int = 42
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    target_modules: tuple[str, ...] = ("q_proj", "v_proj", "k_proj", "o_proj")
    gradient_checkpointing: bool = True
    optimizer: str = "adamw_torch"
    lr_scheduler_type: str = "cosine"


@dataclass(frozen=True)
class TrainingJobPlan:
    """Complete specification for a single training execution run."""

    job_id: str
    tenant_id: uuid.UUID
    base_model: str
    tokenizer: str
    training_method: TrainingMethod
    quantization: QuantizationType
    hyperparameters: TrainingHyperparameters
    dataset_version_id: uuid.UUID
    dataset_materialization_sha256: str
    dataset_materialized_path: str
    output_staging_dir: str

    def compute_config_hash(self) -> str:
        """Compute deterministic SHA-256 hash of canonical configuration representation."""
        raw_dict: dict[str, Any] = {
            "base_model": self.base_model,
            "tokenizer": self.tokenizer,
            "training_method": self.training_method.value,
            "quantization": self.quantization.value,
            "hyperparameters": asdict(self.hyperparameters),
            "dataset_version_id": str(self.dataset_version_id),
            "dataset_materialization_sha256": self.dataset_materialization_sha256,
        }
        canonical_json = json.dumps(raw_dict, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(canonical_json.encode("utf-8")).hexdigest()
