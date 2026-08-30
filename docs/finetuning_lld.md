# AegisAI Phase 8.0S — Fine-Tuning & TrainingOps Low-Level Design (LLD)

**Document Version:** 1.1.0 (Post-Phase 8.0T Invariant Audit)  
**Status:** APPROVED FOR PHASE 8.1 IMPLEMENTATION  
**Author:** Principal Engineer & Product Architect  
**Subsystem:** TrainingOps / Fine-Tuning Engine  
**Target Release:** AegisAI v1.1.0  
**Frozen Core Baseline:** AegisAI v1.0.0 (commit `87b5db5`)

---

## 1. Executive Summary & Design Invariants

This document specifies the authoritative **Low-Level Design (LLD)** for the AegisAI Fine-Tuning / TrainingOps subsystem (Phase 8). It formalizes all domain contracts, PostgreSQL schema definitions, worker lease fencing protocols, artifact publication pipelines, and subsystem integration boundaries.

### Core Architectural Invariants:
1. **Reuse Over Duplication:** Evaluation delegates to `EvaluationRunner` (Phase 7.3); model identity to `ModelRegistry` (Phase 7.2); activation to `LLMOpsGovernanceService` (Phase 7.7); telemetry to `LLMOpsCollector` (Phase 7.1).
2. **PostgreSQL as Control Plane Concurrency Authority:** Worker leases, fencing tokens (`lease_epoch`), and idempotency locks are strictly enforced at the database layer.
3. **Zero Large Binaries in PostgreSQL:** Model weights, adapters, and raw tokenized datasets are stored exclusively in the `TrainingArtifactStore` (SafeTensors format).
4. **SafeTensors Exclusivity & Code Execution Prohibition:** PyTorch pickle `.bin`/`.pt` formats are rejected. `trust_remote_code=False` is hardcoded.
5. **Universal Worker Fencing:** Every worker database mutation enforces `WHERE job_id = :id AND lease_token = :token AND lease_epoch = :epoch`.
6. **Separation of Powers:** Training produces `DRAFT` candidates only. Evaluation provides immutable evidence. Governance enforces dual-approval activation. Training **never** directly activates production routing.
7. **Telemetry Privacy:** Telemetry spans record **only numeric scalars and hashes**. Raw training samples or proprietary text are strictly prohibited in spans and application logs.

---

## PART 1 — MODULE TREE

The Fine-Tuning subsystem resides strictly within the `services/api/aegisai/training/` package:

```
services/api/aegisai/training/
├── __init__.py
├── contracts.py              # Pydantic v2 domain schemas, requests, and responses
├── enums.py                  # State machine enums, error codes, and hardware tiers
├── errors.py                 # Typed exceptions inheriting from AegisAIError
├── config.py                 # Pydantic training settings & hyperparameter bounds
├── datasets/
│   ├── __init__.py
│   ├── validator.py          # Schema, Unicode NFKC, special-token, and PII/DLP screening
│   ├── hasher.py             # Dual-hashing: content_identity_sha256 & materialization_sha256
│   ├── split.py              # Train/val/test partitioning & MinHash/Exact contamination gating
│   └── repository.py         # SQLAlchemy repository for training_datasets & versions
├── jobs/
│   ├── __init__.py
│   ├── fingerprint.py        # Canonical configuration hashing & idempotency generator
│   └── repository.py         # SQLAlchemy repository for training_jobs & job events
├── workers/
│   ├── __init__.py
│   ├── lease.py              # Fencing token protocol & CAS lease state transitions
│   ├── supervisor.py         # Worker lease poller & subprocess execution supervisor
│   └── reaper.py             # Stale job sweeper & crash recovery background task
├── artifacts/
│   ├── __init__.py
│   ├── store.py              # TrainingArtifactStore protocol (Local & S3/MinIO)
│   ├── verifier.py           # SafeTensors header inspector & SHA-256 verifier
│   ├── publisher.py          # Two-phase atomic checkpoint publication engine
│   ├── reconciler.py         # Dual-write background orphan reconciler
│   └── repository.py         # SQLAlchemy repository for training_checkpoints & artifacts
├── runtime/
│   ├── __init__.py
│   ├── device.py             # GPU discovery, CUDA device masking, and NVML preflight
│   ├── adapter.py            # TrainerAdapter abstract protocol
│   ├── lora.py               # HuggingFace PEFT / QLoRA 4-bit trainer implementation
│   └── runner.py             # Isolated CLI entrypoint executed in dedicated OS subprocess
├── evaluation/
│   ├── __init__.py
│   └── adapter.py            # Clean adapter bridging checkpoint to EvaluationRunner
├── governance/
│   ├── __init__.py
│   └── adapter.py            # Bridge registering candidate DRAFT models in ModelRegistry
├── service.py                # High-level TrainingService orchestration layer
└── router.py                 # FastAPI endpoints mounted under /api/v1/training
```

---

## PART 2 — DOMAIN CONTRACTS

All contracts are strictly typed using Pydantic v2 with immutable frozen models (`model_config = ConfigDict(frozen=True)`).

```python
from datetime import datetime
from enum import Enum
from typing import Any, Literal
from uuid import UUID
from pydantic import BaseModel, ConfigDict, Field, StringConstraints
from typing_extensions import Annotated

# --- IDENTIFIERS ---
DatasetId = Annotated[str, StringConstraints(min_length=3, max_length=64, pattern=r"^[a-z0-9-_]+$")]
JobId = Annotated[str, StringConstraints(min_length=3, max_length=64, pattern=r"^job_[a-z0-9-_]+$")]
CheckpointId = Annotated[str, StringConstraints(min_length=3, max_length=64, pattern=r"^chk_[a-z0-9-_]+$")]
ArtifactId = Annotated[str, StringConstraints(min_length=3, max_length=64, pattern=r"^art_[a-z0-9-_]+$")]
SHA256Hash = Annotated[str, StringConstraints(min_length=64, max_length=64, pattern=r"^[a-f0-9]{64}$")]

# --- ENUMS ---
class ReproducibilityLevel(str, Enum):
    BITWISE_VERIFIED = "BITWISE_VERIFIED"
    CONFIGURATION_REPRODUCIBLE = "CONFIGURATION_REPRODUCIBLE"
    ENVIRONMENT_DEPENDENT = "ENVIRONMENT_DEPENDENT"

class MessageRole(str, Enum):
    SYSTEM = "system"
    USER = "user"
    ASSISTANT = "assistant"

class TrainingMessage(BaseModel):
    model_config = ConfigDict(frozen=True)
    role: MessageRole
    content: Annotated[str, StringConstraints(min_length=1, max_length=32768)]

class TrainingSampleRecord(BaseModel):
    model_config = ConfigDict(frozen=True)
    sample_id: str
    messages: list[TrainingMessage] = Field(min_length=2)

class DatasetValidationIssue(BaseModel):
    model_config = ConfigDict(frozen=True)
    issue_type: Literal["SCHEMA_ERROR", "DLP_VIOLATION", "SPECIAL_TOKEN_COLLISION", "UNICODE_ERROR", "CONTAMINATION"]
    line_number: int | None = None
    sample_id: str | None = None
    message: str
    severity: Literal["ERROR", "WARNING"]

class DatasetValidationResult(BaseModel):
    model_config = ConfigDict(frozen=True)
    is_valid: bool
    content_identity_sha256: SHA256Hash | None = None
    materialization_sha256: SHA256Hash | None = None
    manifest_sha256: SHA256Hash | None = None
    total_samples: int = 0
    train_count: int = 0
    validation_count: int = 0
    test_count: int = 0
    min_tokens: int = 0
    max_tokens: int = 0
    avg_tokens: float = 0.0
    issues: list[DatasetValidationIssue] = Field(default_factory=list)

class TrainingDatasetRecord(BaseModel):
    model_config = ConfigDict(frozen=True)
    dataset_id: DatasetId
    tenant_id: UUID
    name: str
    description: str | None = None
    created_by: str
    created_at: datetime

class TrainingDatasetVersionRecord(BaseModel):
    model_config = ConfigDict(frozen=True)
    dataset_id: DatasetId
    version: str
    tenant_id: UUID
    format: Literal["chat_messages"]
    content_identity_sha256: SHA256Hash
    materialization_sha256: SHA256Hash
    manifest_sha256: SHA256Hash
    sample_count: int
    train_count: int
    validation_count: int
    test_count: int
    storage_uri: str
    status: Literal["DRAFT", "VALIDATING", "APPROVED", "REJECTED", "RETIRED"]
    created_at: datetime

# --- HYPERPARAMETERS & CONFIGURATION ---
class TrainingHyperparameters(BaseModel):
    model_config = ConfigDict(frozen=True)
    method: Literal["QLORA", "LORA"] = "QLORA"
    quantization: Literal["4bit", "8bit", "none"] = "4bit"
    lora_r: int = Field(default=16, ge=1, le=64)
    lora_alpha: int = Field(default=32, ge=1, le=128)
    lora_dropout: float = Field(default=0.05, ge=0.0, le=0.5)
    target_modules: list[str] = Field(default_factory=lambda: ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
    sequence_length: int = Field(default=2048, ge=128, le=4096)
    micro_batch_size: int = Field(default=1, ge=1, le=8)
    gradient_accumulation_steps: int = Field(default=8, ge=1, le=64)
    learning_rate: float = Field(default=2e-4, gt=0.0, le=1e-2)
    num_epochs: int = Field(default=3, ge=1, le=20)
    optimizer: Literal["adamw_bnb_8bit", "adamw_torch", "paged_adamw_8bit"] = "paged_adamw_8bit"
    scheduler: Literal["cosine", "linear", "constant"] = "cosine"
    warmup_ratio: float = Field(default=0.03, ge=0.0, le=0.2)
    weight_decay: float = Field(default=0.01, ge=0.0, le=0.1)
    seed: int = Field(default=42, ge=0, le=2147483647)
    gradient_checkpointing: bool = True
    precision: Literal["bfloat16", "float16"] = "bfloat16"
    checkpoint_interval_steps: int = Field(default=100, ge=10)

class TrainingConfigurationRecord(BaseModel):
    model_config = ConfigDict(frozen=True)
    configuration_checksum: SHA256Hash
    dataset_id: DatasetId
    dataset_version: str
    dataset_materialization_sha256: SHA256Hash
    base_model_id: str
    base_model_revision: str | None = None
    tokenizer_id: str
    hyperparameters: TrainingHyperparameters
    reproducibility_level: ReproducibilityLevel = ReproducibilityLevel.CONFIGURATION_REPRODUCIBLE
    runtime_commit_sha: str
    python_version: str
    pytorch_version: str
    transformers_version: str
    peft_version: str
    cuda_version: str

# --- TRAINING JOB & LEASE CONTRACTS ---
class TrainingJobRecord(BaseModel):
    model_config = ConfigDict(frozen=True)
    job_id: JobId
    tenant_id: UUID
    job_idempotency_hash: SHA256Hash
    dataset_id: DatasetId
    dataset_version: str
    base_model_id: str
    target_model_name: str
    baseline_model_id: str | None = None
    configuration_checksum: SHA256Hash
    hyperparameters: TrainingHyperparameters
    status: Literal["QUEUED", "VALIDATING", "RUNNING", "EVALUATING", "COMPLETED", "FAILED", "CANCELLED", "LIMIT_EXCEEDED"]
    worker_id: str | None = None
    worker_pid: int | None = None
    allocated_gpu_index: int | None = None
    lease_token: UUID | None = None
    lease_epoch: int = 0
    lease_renewed_at: datetime | None = None
    retry_count: int = 0
    max_retries: int = 2
    started_at: datetime | None = None
    completed_at: datetime | None = None
    duration_seconds: int | None = None
    cost_usd: float | None = None
    cost_status: Literal["UNPRICED", "ESTIMATED", "RECONCILED"] = "UNPRICED"
    error_code: str | None = None
    error_message: str | None = None
    created_by: str
    created_at: datetime

class TrainingWorkerLease(BaseModel):
    model_config = ConfigDict(frozen=True)
    job_id: JobId
    worker_id: str
    worker_pid: int
    lease_token: UUID
    lease_epoch: int
    allocated_gpu_index: int
    lease_expires_at: datetime

# --- ARTIFACTS & CHECKPOINTS ---
class LoRAAdapterArtifact(BaseModel):
    model_config = ConfigDict(frozen=True)
    artifact_id: ArtifactId
    job_id: JobId
    tenant_id: UUID
    base_model_id: str
    adapter_type: Literal["LORA", "QLORA"]
    r: int
    lora_alpha: int
    target_modules: list[str]
    storage_uri: str
    sha256: SHA256Hash
    size_bytes: int
    created_at: datetime

class MergedModelArtifact(BaseModel):
    model_config = ConfigDict(frozen=True)
    artifact_id: ArtifactId
    source_adapter_artifact_id: ArtifactId
    tenant_id: UUID
    base_model_id: str
    storage_uri: str
    sha256: SHA256Hash
    size_bytes: int
    created_at: datetime

class TrainingCheckpointRecord(BaseModel):
    model_config = ConfigDict(frozen=True)
    checkpoint_id: CheckpointId
    job_id: JobId
    tenant_id: UUID
    step: int
    epoch: float
    training_loss: float | None = None
    validation_loss: float | None = None
    storage_uri: str
    manifest_sha256: SHA256Hash
    overall_sha256: SHA256Hash
    is_final: bool = False
    status: Literal["CREATED", "VALIDATING", "VERIFIED", "REGISTER_PENDING", "REGISTERED", "ORPHANED", "CORRUPTED", "RETIRED"]
    created_at: datetime
```

---

## PART 3 — ENUMS & STATE MACHINES

```python
class DatasetStatus(str, Enum):
    DRAFT = "DRAFT"
    VALIDATING = "VALIDATING"
    APPROVED = "APPROVED"
    REJECTED = "REJECTED"
    RETIRED = "RETIRED"

class TrainingJobStatus(str, Enum):
    QUEUED = "QUEUED"
    VALIDATING = "VALIDATING"
    RUNNING = "RUNNING"
    EVALUATING = "EVALUATING"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"
    CANCELLED = "CANCELLED"
    LIMIT_EXCEEDED = "LIMIT_EXCEEDED"

class CheckpointStatus(str, Enum):
    CREATED = "CREATED"
    VALIDATING = "VALIDATING"
    VERIFIED = "VERIFIED"
    REGISTER_PENDING = "REGISTER_PENDING"
    REGISTERED = "REGISTERED"
    ORPHANED = "ORPHANED"
    CORRUPTED = "CORRUPTED"
    RETIRED = "RETIRED"
```

### State Machine Transition Rules:
1. **Dataset:** `DRAFT` $\to$ `VALIDATING` $\to$ `APPROVED` / `REJECTED` $\to$ `RETIRED`. Approved versions are strictly immutable.
2. **Training Job:** `QUEUED` $\to$ `VALIDATING` $\to$ `RUNNING` $\to$ `EVALUATING` $\to$ `COMPLETED`. Terminal states (`COMPLETED`, `FAILED`, `CANCELLED`, `LIMIT_EXCEEDED`) are immutable.
3. **Checkpoint & Dual-Write:** `CREATED` $\to$ `VALIDATING` $\to$ `VERIFIED` $\to$ `REGISTER_PENDING` $\to$ `REGISTERED`. Background reconciler flags unresolved `REGISTER_PENDING` ($> 15\text{m}$) as `ORPHANED`.

---

## PART 4 — DATABASE DESIGN (PostgreSQL 16)

Schema: **`llmops`**

```sql
-- 1. TRAINING DATASETS
CREATE TABLE llmops.training_datasets (
    dataset_id VARCHAR(64) PRIMARY KEY,
    tenant_id UUID NOT NULL REFERENCES public.tenants(tenant_id) ON DELETE RESTRICT,
    name VARCHAR(128) NOT NULL,
    description TEXT,
    created_by VARCHAR(64) NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
CREATE INDEX ix_training_datasets_tenant ON llmops.training_datasets (tenant_id, created_at DESC);

-- 2. TRAINING DATASET VERSIONS
CREATE TABLE llmops.training_dataset_versions (
    dataset_id VARCHAR(64) NOT NULL REFERENCES llmops.training_datasets(dataset_id) ON DELETE RESTRICT,
    version VARCHAR(32) NOT NULL,
    tenant_id UUID NOT NULL REFERENCES public.tenants(tenant_id) ON DELETE RESTRICT,
    format VARCHAR(32) NOT NULL DEFAULT 'chat_messages',
    content_identity_sha256 VARCHAR(64) NOT NULL,
    materialization_sha256 VARCHAR(64) NOT NULL,
    manifest_sha256 VARCHAR(64) NOT NULL,
    sample_count INTEGER NOT NULL CHECK (sample_count >= 0),
    train_count INTEGER NOT NULL CHECK (train_count >= 0),
    validation_count INTEGER NOT NULL CHECK (validation_count >= 0),
    test_count INTEGER NOT NULL CHECK (test_count >= 0),
    storage_uri TEXT NOT NULL,
    status VARCHAR(32) NOT NULL DEFAULT 'DRAFT',
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    PRIMARY KEY (dataset_id, version),
    CONSTRAINT ck_dataset_status CHECK (status IN ('DRAFT', 'VALIDATING', 'APPROVED', 'REJECTED', 'RETIRED'))
);
CREATE INDEX ix_training_dataset_versions_lookup ON llmops.training_dataset_versions (tenant_id, status);

-- 3. TRAINING JOBS
CREATE TABLE llmops.training_jobs (
    job_id VARCHAR(64) PRIMARY KEY,
    tenant_id UUID NOT NULL REFERENCES public.tenants(tenant_id) ON DELETE RESTRICT,
    job_idempotency_hash VARCHAR(64) NOT NULL,
    dataset_id VARCHAR(64) NOT NULL,
    dataset_version VARCHAR(32) NOT NULL,
    base_model_id VARCHAR(128) NOT NULL,
    target_model_name VARCHAR(128) NOT NULL,
    baseline_model_id VARCHAR(128),
    configuration_checksum VARCHAR(64) NOT NULL,
    hyperparameters JSONB NOT NULL,
    status VARCHAR(32) NOT NULL DEFAULT 'QUEUED',
    worker_id VARCHAR(64),
    worker_pid INTEGER,
    allocated_gpu_index INTEGER,
    lease_token UUID,
    lease_epoch INTEGER NOT NULL DEFAULT 0,
    lease_renewed_at TIMESTAMPTZ,
    retry_count INTEGER NOT NULL DEFAULT 0,
    max_retries INTEGER NOT NULL DEFAULT 2,
    started_at TIMESTAMPTZ,
    completed_at TIMESTAMPTZ,
    duration_seconds INTEGER,
    cost_usd DOUBLE PRECISION,
    cost_status VARCHAR(32) NOT NULL DEFAULT 'UNPRICED',
    error_code VARCHAR(64),
    error_message TEXT,
    created_by VARCHAR(64) NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    CONSTRAINT fk_training_jobs_dataset_version FOREIGN KEY (dataset_id, dataset_version) 
        REFERENCES llmops.training_dataset_versions(dataset_id, version) ON DELETE RESTRICT,
    CONSTRAINT ck_job_status CHECK (status IN ('QUEUED', 'VALIDATING', 'RUNNING', 'EVALUATING', 'COMPLETED', 'FAILED', 'CANCELLED', 'LIMIT_EXCEEDED')),
    CONSTRAINT ck_cost_status CHECK (cost_status IN ('UNPRICED', 'ESTIMATED', 'RECONCILED'))
);
CREATE UNIQUE INDEX uq_tenant_active_job_hash ON llmops.training_jobs (tenant_id, job_idempotency_hash) 
    WHERE status IN ('QUEUED', 'VALIDATING', 'RUNNING', 'EVALUATING');
CREATE INDEX ix_training_jobs_queue_poll ON llmops.training_jobs (created_at ASC) 
    WHERE status = 'QUEUED';
CREATE INDEX ix_training_jobs_reaper ON llmops.training_jobs (lease_renewed_at ASC) 
    WHERE status IN ('VALIDATING', 'RUNNING', 'EVALUATING');

-- 4. TRAINING CHECKPOINTS
CREATE TABLE llmops.training_checkpoints (
    checkpoint_id VARCHAR(64) PRIMARY KEY,
    job_id VARCHAR(64) NOT NULL REFERENCES llmops.training_jobs(job_id) ON DELETE RESTRICT,
    tenant_id UUID NOT NULL REFERENCES public.tenants(tenant_id) ON DELETE RESTRICT,
    step INTEGER NOT NULL CHECK (step >= 0),
    epoch DOUBLE PRECISION NOT NULL CHECK (epoch >= 0.0),
    training_loss DOUBLE PRECISION,
    validation_loss DOUBLE PRECISION,
    storage_uri TEXT NOT NULL,
    manifest_sha256 VARCHAR(64) NOT NULL,
    overall_sha256 VARCHAR(64) NOT NULL,
    is_final BOOLEAN NOT NULL DEFAULT FALSE,
    status VARCHAR(32) NOT NULL DEFAULT 'CREATED',
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    CONSTRAINT ck_checkpoint_status CHECK (status IN ('CREATED', 'VALIDATING', 'VERIFIED', 'REGISTER_PENDING', 'REGISTERED', 'ORPHANED', 'CORRUPTED', 'RETIRED'))
);
CREATE INDEX ix_training_checkpoints_job ON llmops.training_checkpoints (job_id, step DESC);
CREATE UNIQUE INDEX uq_training_checkpoints_final ON llmops.training_checkpoints (job_id) 
    WHERE is_final = TRUE AND status IN ('VERIFIED', 'REGISTERED');
```

---

## PART 5 — ALEMBIC MIGRATION SPECIFICATION

- **Migration Script:** `services/api/alembic/versions/0011_phase8_trainingops_control_plane.py`
- **Revision Dependencies:** `down_revision = "0010_phase7_llmops_control_plane"`
- **Additive Invariant:** Strictly creates new tables and indexes in schema `llmops`. Zero mutations to existing public or Phase 7 tables.

---

## PART 6 — DATASET VALIDATION & 3-STAGE CONTAMINATION PIPELINE

```
RAW JSONL Upload
      │
      ▼
1. Encoding & Syntax Check: Strict UTF-8 validation; JSON schema check.
      │
      ▼
2. Normalization: Apply `unicodedata.normalize("NFKC", text)` & strip bidi controls.
      │
      ▼
3. Token Collision Guard: Reject raw special tokens (<|im_start|>, <|end_of_text|>) in user messages.
      │
      ▼
4. DLP & PII Screening: Regex match API keys (sk-, sk-ant-), bearer tokens, SSNs, credit cards.
      │
      ▼
5. Contamination Pipeline (3 Stages):
   a. Extract all unique prompts from Train and Test partitions.
   b. MinHash/LSH Screening: Compute 64-bit MinHash signatures. Identify pairs with Jaccard $\ge 0.80$.
   c. Exact Character/Token Verification: Compute exact Jaccard over tokenized n-grams for candidate pairs.
   d. If any test prompt shares $\ge 0.85$ exact similarity with a training prompt -> Status: REJECTED.
      │
      ▼
6. Dual-Hash Computation:
   • content_identity_sha256 = Order-independent XOR/Merkle hash of sorted sample hashes.
   • materialization_sha256 = Strict SHA-256 over exact file byte stream.
   • manifest_sha256 = SHA-256 over dataset metadata JSON.
      │
      ▼
7. Status -> APPROVED (or REJECTED with line-indexed issues)
```

---

## PART 7 — CANONICAL TRAINING CONFIGURATION & CHECKSUM

The `configuration_checksum` is deterministically computed via:
```python
import hashlib, json

def compute_configuration_checksum(config: TrainingConfigurationRecord) -> str:
    canonical_payload = {
        "dataset_materialization_sha256": config.dataset_materialization_sha256,
        "base_model_id": config.base_model_id,
        "tokenizer_id": config.tokenizer_id,
        "hyperparameters": config.hyperparameters.model_dump(mode="json"),
        "reproducibility_level": config.reproducibility_level.value,
        "runtime_commit_sha": config.runtime_commit_sha,
        "python_version": config.python_version,
        "pytorch_version": config.pytorch_version,
        "peft_version": config.peft_version,
        "cuda_version": config.cuda_version,
    }
    encoded = json.dumps(canonical_payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()
```

---

## PART 8 — HARDWARE RESOURCE & SUPPORT MATRIX

| Model Architecture | Parameter Size | Quantization | Max Seq Len | Micro-Batch | LoRA Rank ($r$) | Gradient Checkpoint | Estimated VRAM | Target GPU Class | Status |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Llama-3.1** | 8B | 4-bit (NF4) | 2048 | 1 | 16 | **ON** | ~9.2 GB | NVIDIA RTX 4090 / T4 / A10G | **TIER 1 (VERIFIED)** |
| **Llama-3.1** | 8B | 4-bit (NF4) | 4096 | 1 | 16 | **ON** | ~13.8 GB | NVIDIA A10G / L4 / A100 | **TIER 1 (VERIFIED)** |
| **Mistral-0.3**| 7B | 4-bit (NF4) | 2048 | 1 | 16 | **ON** | ~8.8 GB | NVIDIA RTX 4090 / T4 / A10G | **TIER 1 (VERIFIED)** |
| **Qwen-2.5** | 7B | 4-bit (NF4) | 2048 | 1 | 16 | **ON** | ~9.4 GB | NVIDIA RTX 4090 / T4 / A10G | **TIER 1 (VERIFIED)** |
| **Llama-3.1** | 8B | 8-bit (int8) | 2048 | 1 | 16 | **ON** | ~15.6 GB | NVIDIA A10G / A100 | **TIER 2 (PENDING_BENCHMARK)**|
| **Llama-3.1** | 8B | 16-bit (bf16)| 2048 | 1 | 16 | **ON** | ~26.4 GB | NVIDIA A100 (40GB/80GB) | **TIER 3 (PENDING_BENCHMARK)**|

---

## PART 9 — UNIVERSAL WORKER LEASE & FENCING PROTOCOL

### Cadence & Timeouts:
- Heartbeat: **30 seconds**
- Lease Expiration: **300 seconds** (5 minutes)

### Atomic Lease Operations:

#### 1. Claiming a Job (Worker Poller):
```sql
UPDATE llmops.training_jobs
SET status = 'VALIDATING',
    worker_id = :worker_id,
    worker_pid = :worker_pid,
    allocated_gpu_index = :gpu_index,
    lease_token = gen_random_uuid(),
    lease_epoch = lease_epoch + 1,
    lease_renewed_at = NOW(),
    started_at = NOW()
WHERE job_id = (
    SELECT job_id FROM llmops.training_jobs
    WHERE status = 'QUEUED'
    ORDER BY created_at ASC
    LIMIT 1
    FOR UPDATE SKIP LOCKED
)
RETURNING job_id, tenant_id, lease_token, lease_epoch, allocated_gpu_index;
```

#### 2. Universal Fenced Worker Mutation Invariant:
**Every single database update initiated by a worker must include:**
```sql
UPDATE llmops.training_jobs
SET status = :target_status,
    -- updated fields
WHERE job_id = :job_id 
  AND lease_token = :worker_lease_token 
  AND lease_epoch = :worker_lease_epoch;
```
If `ROW_COUNT == 0`: Worker detects it has been fenced out. It must immediately abort the subprocess, purge temporary scratch files, and terminate.

---

## PART 10 — WORKER ACQUISITION & FAIRNESS

- Max 2 concurrent jobs per tenant.
- FIFO ordering across tenants via `ORDER BY created_at ASC`.
- Graceful shutdown handles `SIGTERM` by sending cooperative cancellation to subprocess, waiting 30s, and releasing lease.

---

## PART 11 — 3-TIER GPU OWNERSHIP & RECONCILIATION

```
1. Control Plane State (PostgreSQL):
   • Records `allocated_gpu_index` and `lease_token`.

2. OS Process State:
   • Records `worker_pid`.
   • Poller verifies PID is active via `os.kill(pid, 0)`.

3. Runtime NVML Physical Probe:
   • Supervisor queries NVML before allocating GPU.
   • Verifies device is healthy and VRAM allocated < 500MB.
```

---

## PART 12 — TRAINING EXECUTION INTERFACE (`TrainerAdapter`)

```python
from abc import ABC, abstractmethod
from pathlib import Path
from aegisai.training.contracts import TrainingConfigurationRecord, TrainingCheckpointManifest

class TrainerAdapter(ABC):
    @abstractmethod
    def validate_environment(self) -> None: ...
    @abstractmethod
    def prepare_dataset(self, dataset_path: Path, config: TrainingConfigurationRecord) -> None: ...
    @abstractmethod
    def train(self, output_dir: Path, on_step_callback: Any) -> None: ...
    @abstractmethod
    def save_checkpoint(self, checkpoint_dir: Path, is_final: bool) -> TrainingCheckpointManifest: ...
    @abstractmethod
    def cleanup(self) -> None: ...
```

---

## PART 13 — TWO-PHASE CHECKPOINT PUBLICATION & DUAL-WRITE PROTOCOL

```
1. Write weights & configs to `.tmp_chk_{id}/` in SafeTensors format.
2. Call `os.sync()` on all open file descriptors; compute per-file SHA-256.
3. Verify SafeTensors header and tensor shapes.
4. Write `manifest.json`.
5. Atomic directory rename: `.tmp_chk_{id}/` -> `checkpoints/{chk_id}/`.
6. Insert DB record into `llmops.training_checkpoints` (Status: `REGISTER_PENDING`).
7. Verify file presence in store -> Update status to `VERIFIED`.
8. Background `ArtifactReconciler` sweeps stale `REGISTER_PENDING` records.
```

---

## PART 14 — ARTIFACT STORE PROTOCOL (`TrainingArtifactStore`)

```python
from abc import ABC, abstractmethod
from pathlib import Path

class TrainingArtifactStore(ABC):
    @abstractmethod
    async def put_file(self, local_path: Path, remote_key: str) -> str: ...
    @abstractmethod
    async def get_file(self, remote_key: str, destination_path: Path) -> Path: ...
    @abstractmethod
    async def verify_checksum(self, remote_key: str, expected_sha256: str) -> bool: ...
    @abstractmethod
    async def delete_prefix(self, remote_prefix: str) -> int: ...
```

---

## PART 15 — SAFE MODEL LOADING PROTOCOL

1. SafeTensors format exclusively. PyTorch `.bin`, `.pt`, `.pkl` are strictly rejected.
2. Enforce `trust_remote_code=False` unconditionally.
3. Validate SafeTensors headers against base model target module names.
4. Tokenizer vocabulary compatibility verified before adapter attachment.

---

## PART 16 — ADAPTER VS MERGED MODEL POLICY

- **Default (Adapter-First):** Training yields standalone `LoRAAdapterArtifact` (`adapter_model.safetensors`, ~150MB). Base models remain shared and immutable in local cache.
- **Optional (Standalone Merged Model):** Offline CLI utility exports `MergedModelArtifact` with independent artifact ID, distinct SHA-256, and separate `llmops.model_registry` record.

---

## PART 17 — EVALUATION INTEGRATION (`EvaluationRunner`)

1. Trigger `EvaluationRunner.run_evaluation(...)` against isolated golden test split.
2. Bind candidate artifact + test dataset + baseline model + gate policy to the evaluation record.
3. Require primary metric improvement over `baseline_model_id` (e.g. accuracy $+2\%$).

---

## PART 18 — MODEL REGISTRY INTEGRATION (`ModelRegistry`)

- Registers model in `llmops.model_registry` with status **`DRAFT`** (Strictly non-serving).
- Stores compound fingerprint:
  $$\text{ModelFingerprint} = \text{SHA256}(\text{base\_model\_id} + \text{base\_model\_sha} + \text{adapter\_sha256} + \text{tokenizer\_sha256} + \text{config\_sha256})$$

---

## PART 19 — PROMOTION GOVERNANCE INTEGRATION (`LLMOpsGovernanceService`)

- Training service has **zero write access** to promotion tables.
- Promotion requires: 1) Evaluation status `PASS`; 2) Dual-approval quorum from authorized administrators via `LLMOpsGovernanceService.approve_promotion()`.

---

## PART 20 — CANCELLATION & TIMEOUT SEMANTICS

- Cooperative cancellation checked at step loop.
- Upon cancellation: Job marked `CANCELLED`, scratch `.tmp_*` directories purged, GPU VRAM released. Zero partial checkpoints are registered.

---

## PART 21 — FAILURE TAXONOMY

Standard error hierarchy inheriting from `AegisAIError`:

| Error Code | HTTP Code | Retryable? | Operator Action / Runbook |
| :--- | :---: | :---: | :--- |
| `DATASET_VALIDATION_ERROR` | 422 | NO | Fix dataset format, remove PII/secrets. |
| `DATASET_CONTAMINATED` | 422 | NO | Remove test prompt overlap from training split. |
| `TRAINING_QUOTA_EXCEEDED` | 429 | NO | Upgrade tenant GPU quota or wait for capacity. |
| `CUDA_OUT_OF_MEMORY` | 500 | NO | Reduce micro-batch size or sequence length (FT-02). |
| `WORKER_HEARTBEAT_TIMEOUT` | 500 | YES (Max 2) | Automatic retry by `TrainingReaper` (FT-01). |
| `LEASE_LOST` | 409 | NO | Worker self-terminates; job reclaimed by reaper. |
| `CHECKPOINT_CORRUPTED` | 500 | NO | Inspect disk I/O; re-run training job. |

---

## PART 22 — COST MODEL

$$\text{Cost}_{\text{USD}} = \left( \frac{\text{duration\_seconds}}{3600} \right) \times \text{gpu\_hourly\_rate}$$
- If `gpu_hourly_rate` is missing/null, record `cost_usd = NULL` and `cost_status = 'UNPRICED'`. Never report $0.00 unless explicitly marked free tier.

---

## PART 23 — LLMOPS TELEMETRY CONTRACTS

Telemetry spans emitted to `llmops.spans`:
- Span Name: `training_step`
- Span Type: `training`
- Attributes: `job_id`, `step`, `loss`, `learning_rate`, `vram_mb`, `tokens_per_sec`.
- **Privacy Rule:** Strictly 0 prompt strings or training data allowed in spans.

---

## PART 24 — API CONTRACTS (`/api/v1/training`)

| Endpoint | Method | Role Required | Description |
| :--- | :---: | :--- | :--- |
| `/api/v1/training/datasets` | `POST` | `tenant_admin`, `platform_admin` | Upload and register dataset |
| `/api/v1/training/datasets` | `GET` | `member`, `tenant_admin` | List datasets for tenant |
| `/api/v1/training/datasets/{id}/versions` | `GET` | `member`, `tenant_admin` | List dataset versions |
| `/api/v1/training/jobs` | `POST` | `tenant_admin`, `platform_admin` | Submit training job |
| `/api/v1/training/jobs` | `GET` | `member`, `tenant_admin` | List training jobs |
| `/api/v1/training/jobs/{id}` | `GET` | `member`, `tenant_admin` | Get job status & metrics |
| `/api/v1/training/jobs/{id}/cancel` | `POST` | `tenant_admin`, `platform_admin` | Cancel in-flight job |
| `/api/v1/training/jobs/{id}/checkpoints` | `GET` | `member`, `tenant_admin` | List checkpoints |

---

## PART 25 — REPOSITORY & SERVICE INTERFACES

```python
class TrainingJobRepository(ABC):
    @abstractmethod
    async def create_job(self, job: TrainingJobRecord) -> TrainingJobRecord: ...
    @abstractmethod
    async def get_job(self, tenant_id: UUID, job_id: str) -> TrainingJobRecord | None: ...
    @abstractmethod
    async def claim_next_queued_job(self, worker_id: str, worker_pid: int, gpu_index: int) -> TrainingWorkerLease | None: ...
    @abstractmethod
    async def renew_lease(self, lease: TrainingWorkerLease) -> bool: ...
    @abstractmethod
    async def transition_status_fenced(self, job_id: str, lease_token: UUID, lease_epoch: int, target_status: str, **kwargs) -> bool: ...
```

---

## PART 26 — TEST DESIGN MATRIX

1. **Unit Tests (`tests/training/unit/`):**
   - `test_dataset_validator_pII_and_secrets()`
   - `test_dataset_hasher_dual_hash_determinism()`
   - `test_minhash_and_exact_contamination_pipeline()`
   - `test_configuration_checksum_stability()`
   - `test_safetensors_header_verifier()`
2. **PostgreSQL Integration Tests (`tests/training/integration/`):**
   - `test_worker_lease_claim_skip_locked()`
   - `test_universal_lease_fencing_epoch_rejection()`
   - `test_idempotency_hash_unique_constraint()`
   - `test_stale_reaper_recovery()`
   - `test_tenant_isolation_database_boundary()`
3. **Artifact & Real Training Tests (`tests/training/runtime/`):**
   - `test_two_phase_atomic_checkpoint_publication()`
   - `test_dual_write_reconciler_orphan_cleanup()`
   - `test_real_mini_lora_training_smoke_cpu_gpu()`
   - `test_post_training_evaluation_runner_handshake()`
   - `test_model_registry_draft_candidate_registration()`
4. **Security & Strix Adversarial Tests (`tests/security/`):**
   - `test_strix_training_poisoned_dataset_injection()`
   - `test_strix_cross_tenant_dataset_access_blocked()`
   - `test_strix_direct_activation_bypass_blocked()`

---

## PART 27 — CRASH & RECOVERY MATRIX

| Simulated Failure Event | Detection Mechanism | Recovery Action | Resulting Persistent State |
| :--- | :--- | :--- | :--- |
| **Worker `SIGKILL` / Hard Crash** | `TrainingReaper` detects `lease_renewed_at < NOW() - 300s` | If retries remain: reset to `QUEUED`. Else: `FAILED`. | `QUEUED` (retry 1) or `FAILED` (`WORKER_TIMEOUT`) |
| **CUDA Out of Memory (OOM)** | Subprocess catches `torch.cuda.OutOfMemoryError` | Delete scratch directories; release GPU; log error. | `FAILED` (`CUDA_OUT_OF_MEMORY`) |
| **Database Connection Loss** | Worker heartbeat fails 3 consecutive attempts | Subprocess self-terminates cooperatively. | Reaper recovers job upon DB reconnect. |
| **Mid-Write Checkpoint Interruption**| `.tmp_chk_{id}` exists without atomic rename | Reaper purges `.tmp_*` directories. | No corrupted checkpoint registered. |

---

## PART 28 — DISASTER RECOVERY

1. **Metadata Recovery:** Restored via `scripts/db_backup_restore.py`.
2. **Artifact Recovery:** Restored from immutable S3/MinIO bucket backup.
3. **Integrity Check:** Post-restore verification validates that every `VERIFIED` checkpoint matches its `overall_sha256`.
4. **Zero Auto-Activation:** Restored candidate models remain in their historical state; no unvetted model becomes `ACTIVE`.

---

## PART 29 — RETENTION & GARBAGE COLLECTION

- **Intermediate Step Checkpoints:** Automatically purged upon job completion; only `final/` checkpoint is retained.
- **Unpromoted Checkpoints:** Retained for 30 days after job completion, then flagged `RETIRED` and purged.
- **ACTIVE Models:** **Strictly immutable and preserved forever.** Deletion is blocked by foreign key references in `promotion_audit_events`.

---

## PART 30 — SCALABILITY LADDER

1. **Tier 1 (v1.0):** Single worker daemon per GPU host; PostgreSQL `SKIP LOCKED` queue.
2. **Tier 2 (v1.5):** Multi-worker host pool sharing centralized S3/MinIO storage; dedicated Reaper daemon.
3. **Tier 3 (v2.0):** Distributed multi-node Ray/Slurm queue adapter (only if multi-node pretraining is mandated in future roadmaps).

---

## PART 31 — TRUST BOUNDARY MAP

```
[Client / UI] 
      │ (Untrusted / HTTPS)
      ▼
[FastAPI Router] ──(JWT Authenticated, Tenant Scoped)
      │
      ▼
[Dataset Validation] ──(Sanitized, Dual-Hashed, DLP Clean)
      │
      ▼
[PostgreSQL Queue] ──(Fenced Lease Token, Row Locked)
      │
      ▼
[Isolated Subprocess] ──(CUDA Masked, SafeTensors Only, No Web Traffic)
      │
      ▼
[Artifact Store] ──(Immutable SafeTensors, Tenant Prefixed)
      │
      ▼
[EvaluationRunner] ──(Isolated Test Partition, Gate Policy)
      │
      ▼
[Model Registry] ──(DRAFT Candidate Only)
      │
      ▼
[Governance Service] ──(Dual Approval Quorum -> ACTIVE)
```

---

## PART 32 — DEPENDENCY POLICY

Required external dependencies for Phase 8.1 – 8.15:
- `torch >= 2.3.0` (Core tensor execution)
- `transformers >= 4.40.0` (HuggingFace causal LM models & tokenizers)
- `peft >= 0.11.0` (Parameter-Efficient Fine-Tuning LoRA/QLoRA)
- `bitsandbytes >= 0.43.0` (4-bit/8-bit quantization kernels)
- `safetensors >= 0.4.3` (Safe weight serialization)
- `accelerate >= 0.30.0` (Device placement & mixed precision)

*Rejected Dependencies:* Ray, Celery, Temporal, Slurm, JavaClaw, Symphony (runtime), MolmoWeb, CatchMe, Tandem.

---

## PART 33 — OPERATIONAL RUNBOOK REQUIREMENTS

- **Runbook FT-01: Stale Job Recovery:** How to inspect and manually reconcile jobs stuck in `RUNNING` status.
- **Runbook FT-02: GPU VRAM OOM Triage:** How to adjust micro-batch size and sequence length for failing jobs.
- **Runbook FT-03: Governed Rollback:** Step-by-step instructions for executing an emergency rollback of a promoted fine-tuned model back to the base foundational model.

---

## PART 34 — DOCUMENTATION DELIVERABLES

1. `docs/api/training.md` — REST API reference and request examples.
2. `docs/runbooks/trainingops.md` — Operator maintenance and crash recovery guide.
3. `docs/architecture/training_security.md` — Threat model and DLP/PII sanitization specifications.

---

## PART 35 — IMPLEMENTATION ROADMAP (PHASE 8.1 – 8.15)

```
Phase 8.1:  Domain Contracts & Typed Models (`aegisai.training.contracts`)
Phase 8.2:  Dataset Validation & Dual-Hashing Engine
Phase 8.3:  Alembic Migration 0011 & SQLAlchemy Repositories
Phase 8.4:  Worker Lease Engine & Universal Fencing Token Protocol
Phase 8.5:  Artifact Store Protocol & SafeTensors Publisher
Phase 8.6:  TrainerAdapter & Isolated Subprocess Runner
Phase 8.7:  Real Mini-LoRA / QLoRA Smoke Training Test (Vertical Slice)
Phase 8.8:  EvaluationRunner Integration Handshake
Phase 8.9:  Model Registry DRAFT Candidate Ingestion
Phase 8.10: Promotion & Rollback Governance Integration
Phase 8.11: LLMOps Observability & Span Telemetry Integration
Phase 8.12: FastAPI REST API Router & RBAC Endpoints
Phase 8.13: Security Hardening & Strix Adversarial Suite
Phase 8.14: End-to-End Golden Path Multi-Tenant Verification
Phase 8.15: Production Readiness Audit & Release Tag v1.1.0-rc1
```

---

## PART 36 — ARCHITECTURAL QUALITY GATE VERIFICATION

1. **Reused Subsystems:** `EvaluationRunner` (Phase 7.3), `ModelRegistry` (Phase 7.2), `LLMOpsGovernanceService` (Phase 7.7), `LLMOpsCollector` (Phase 7.1).
2. **Duplicated Logic:** Zero. No duplicate evaluation runner, no second model registry, no separate promotion workflow.
3. **PostgreSQL Authority:** Worker lease claims, fencing epochs, job state transitions, dataset approvals.
4. **Worker Subprocess Authority:** Epoch/step progression, intermediate `.tmp_*` weight serialization.
5. **Immutable Artifacts:** Approved dataset versions, verified SafeTensors checkpoints, evaluation run records, promotion audit logs.
6. **Forbidden in Telemetry:** Raw prompts, training samples, customer text, system prompts, API keys.
7. **Safe Retries:** Jobs interrupted by transient worker crash or host reboot (when retry count < 2).
8. **Forbidden Retries:** Dataset validation failures, schema errors, DLP/PII violations, parameter configuration errors.
9. **Worker Loss Handling:** `TrainingReaper` reclaims stale lease after 300s timeout; fencing token prevents zombie write-back.
10. **Artifact Corruption Handling:** SHA-256 mismatch marks checkpoint `CORRUPTED`; registration in `model_registry` is blocked.
11. **Evaluation Failure Handling:** Checkpoint remains in `model_registry` as `DRAFT` (or `REJECTED`); promotion is blocked.
12. **Promotion Rejection Handling:** Model remains strictly non-serving in `DRAFT` status; production routing is untouched.
13. **Rollback Handling:** Governance service atomically restores previous immutable base/adapter version.
14. **Deterministic Lineage:** Dataset content hash, configuration checksum, runtime commit SHA, base model hash.
15. **Environment Dependencies:** CUDA kernel floating-point non-determinism (bounded to empirical convergence within $\pm 1\%$).

---

## Conclusion & Readiness Verdict

The Phase 8.0S Low-Level Design is **complete, concrete, and implementation-ready**. A senior engineer can implement Phase 8.1 directly from these specifications without inventing missing contracts or state machines.

**Verdict: `LLD COMPLETE — READY FOR PHASE 8.1 IMPLEMENTATION`**
