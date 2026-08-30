# AegisAI Phase 8.5B — TrainingOps Multi-Backend Training Runtime High-Level Design (HLD)

**Document Version:** 1.0.0  
**Phase:** 8.5B (TrainingOps Multi-Backend Training Runtime Design)  
**Status:** **PROPOSED ARCHITECTURE DESIGN**  
**Author:** Principal Engineer & Product Architect  
**Subsystem:** TrainingOps / ML Execution Plane  
**Target:** Safe, Fenced, Capability-Driven Fine-Tuning Execution  

---

## 1. Executive Summary & Architectural Principles

Phase 8.5B defines the execution plane of AegisAI TrainingOps. Building upon the verified immutable dataset plane (Phase 8.2), the PostgreSQL CAS control plane (Phase 8.3), and the streaming SafeTensors artifact plane (Phase 8.4), Phase 8.5B establishes an isolated, capability-driven training runtime.

### 1.1 Core Invariants & Non-Negotiables
1. **Capability Discovery Over Assumption:** Backends are discovered dynamically at worker startup based on physical device, driver, and PyTorch runtime.
2. **Zero Silent Downgrade:** If a requested training method or backend cannot be satisfied (e.g., QLoRA requested without CUDA), the runtime rejects the job with `TrainingHardwareCapabilityError`. The system **never** silently downgrades CUDA $\rightarrow$ CPU or QLoRA $\rightarrow$ LoRA.
3. **Subprocess Isolation:** The core API server never executes ML training. Worker nodes claim jobs via Phase 8.3 lease fencing and spawn dedicated OS subprocesses for training execution.
4. **Strict Terminology:** `QLoRA` is used exclusively when 4-bit quantization (`bitsandbytes`) + LoRA adapters are executed on a validated backend. Unquantized runs are strictly designated `LoRA`.
5. **Phase 8.4 Artifact Exclusivity:** Checkpoint outputs are validated via pure-Python SafeTensors headers, hashed with streaming SHA-256, and published to `LocalFilesystemArtifactStore` / CAS storage. Training code never implements ad-hoc artifact storage.
6. **Numeric Telemetry & Privacy:** Logged and streamed metrics consist strictly of numeric scalars (`loss`, `lr`, `grad_norm`, `tokens/sec`, `memory`). Zero prompt text or dataset content is emitted.
7. **Governance Boundary:** Training produces a candidate artifact in `REGISTERED` status and hands off to `EvaluationRunner`. Training code **never** promotes or activates models.

```
                    AegisAI Control Plane
               (FastAPI + PostgreSQL + Redis)
                           │
             TrainingJob QUEUED (Phase 8.3)
                           │
             Worker Lease Claim (CAS Fence)
                           │
                           ▼
                  CapabilityResolver
                           │
         ┌─────────────────┼─────────────────┐
         ▼                 ▼                 ▼
  CUDAQLoRABackend  IntelXPULoRABackend  StandardLoRABackend
    [SUPPORTED]          [GATED]             [DEV/CI]
         │                 │                 │
         └─────────────────┼─────────────────┘
                           │
                           ▼
                 TrainingSubprocessSupervisor
                 (Process isolation, Pipes, Limits)
                           │
                           ▼
                 Phase 8.4 ArtifactStore
                 (SafeTensors, SHA-256, Publication)
                           │
                           ▼
                   Candidate REGISTERED
                           │
                           ▼
                    EvaluationRunner
```

---

## 2. Training Runtime Lifecycle & State Machine

Every training job transitions through explicit, terminal-guaranteed states governed by Phase 8.3 lease fencing:

```mermaid
stateDiagram-v2
    [*] --> QUEUED : Tenant Submits Config
    QUEUED --> CLAIMED : Worker Claims Job (Acquires Lease)
    CLAIMED --> VALIDATING : Materialize Dataset & Verify Hashes
    VALIDATING --> RESOLVING_BACKEND : Capability Discovery
    RESOLVING_BACKEND --> SPAWNING_SUBPROCESS : Launch Python Runtime
    SPAWNING_SUBPROCESS --> RUNNING : Subprocess Streams Step 0
    
    RUNNING --> RUNNING : Stream Numeric Telemetry (Loss, LR)
    RUNNING --> CHECKPOINTING : Epoch/Step Boundary Reached
    CHECKPOINTING --> RUNNING : Checkpoint Verified
    
    RUNNING --> PUBLISHING_ARTIFACT : Training Steps Complete
    PUBLISHING_ARTIFACT --> COMPLETED : SafeTensors Registered (Phase 8.4)
    
    RUNNING --> CANCELLING : Cancel Requested
    CANCELLING --> CANCELLED : Subprocess Terminated & Cleaned
    
    VALIDATING --> FAILED : Hash Mismatch / Security Rejection
    RESOLVING_BACKEND --> FAILED : Capability Mismatch / Hardware Missing
    RUNNING --> FAILED : Subprocess Crash / OOM / Exception
    
    COMPLETED --> [*]
    CANCELLED --> [*]
    FAILED --> [*]
```

### 2.1 State Transition Invariants
- **`QUEUED` $\rightarrow$ `CLAIMED`:** Requires atomic CAS lease acquisition (`lease_token`, `lease_epoch`, `lease_expires_at`).
- **`VALIDATING`:** Cryptographically asserts `content_identity_sha256`, `materialization_sha256`, and `manifest_sha256` match the approved `TrainingDatasetVersion`.
- **`RESOLVING_BACKEND`:** Resolves requested configuration against physical worker hardware capabilities. Rejects unresolvable requests.
- **`RUNNING` $\rightarrow$ `CHECKPOINTING`:** Staged adapter weights serialized to SafeTensors and validated.
- **`PUBLISHING_ARTIFACT` $\rightarrow$ `COMPLETED`:** Published through `ArtifactPublisher` with streaming SHA-256; CAS update sets `job.status = COMPLETED` and records `artifact_id`.

---

## 3. Capability-Driven Backend Protocol (`TrainingBackend`)

AegisAI defines an abstract, decoupled contract for all ML hardware backends:

```python
class TrainingBackend(Protocol):
    """Abstract interface defining capabilities and execution lifecycle for an ML backend."""

    @property
    def backend_name(self) -> str: ...

    @property
    def device_type(self) -> str: ...

    @property
    def supports_quantization(self) -> bool: ...

    @property
    def supports_lora(self) -> bool: ...

    @property
    def supports_qlora(self) -> bool: ...

    @property
    def supports_gradient_checkpointing(self) -> bool: ...

    def preflight_check(self, config: TrainingConfig) -> CapabilityReport:
        """Validate physical device, driver, memory headroom, and runtime dependencies."""
        ...

    def prepare_model(self, config: TrainingConfig) -> Any:
        """Load base model with appropriate precision, quantization, and device placement."""
        ...

    def prepare_peft(self, model: Any, config: TrainingConfig) -> Any:
        """Attach LoRA adapters with gradient isolation."""
        ...

    def train_step(self, batch: Any, model: Any, optimizer: Any, config: TrainingConfig) -> StepMetrics:
        """Execute single forward, backward, and optimizer step on target device."""
        ...

    def save_adapter(self, model: Any, output_dir: Path) -> Path:
        """Serialize adapter weights to SafeTensors format."""
        ...

    def cleanup(self) -> None:
        """Release device memory and reset runtime state."""
        ...
```

---

## 4. Hardware & Backend Support Matrix

AegisAI maintains a strict, versioned hardware support matrix. No capability is claimed without active verification:

| Backend Identifier | Target Hardware | Operating System | Runtime & Drivers | Quantization | Status | Notes |
|---|---|---|---|---|---|---|
| **`CUDAQLoRABackend`** | NVIDIA Ampere / Ada / Hopper / Blackwell | Linux / Windows | CUDA $\ge 12.1$, `bitsandbytes` | 4-Bit NF4 / FP4, 8-Bit | **SUPPORTED** | Primary production training backend for cloud workers. |
| **`CUDALoRABackend`** | NVIDIA Turing / Ampere / Ada / Hopper | Linux / Windows | CUDA $\ge 12.1$ | Unquantized FP16 / BF16 | **SUPPORTED** | Full precision / half-precision LoRA. |
| **`IntelXPULoRABackend`** | Intel Arc / Data Center Max / Flex | Linux / Windows 11 | OneAPI Level Zero, PyTorch XPU | Unquantized FP32 / BF16 | **GATED** | Requires active OneAPI driver and `USE_XPU=ON` build. |
| **`IntelXPUQLoRABackend`** | Intel Arc / Data Center Max / Flex | Linux / Windows 11 | OneAPI Level Zero, `bitsandbytes-xpu` | 4-Bit NF4 | **BLOCKED** | Blocked until end-to-end 4-bit XPU kernel execution is proven. |
| **`StandardLoRABackend`** | Generic x86-64 / ARM64 CPU | Linux / macOS / Windows | PyTorch CPU, AVX2 / AVX-512 | Unquantized FP32 | **DEV / CI ONLY** | Fast deterministic test harness and offline CI validation. |

---

## 5. Worker Subprocess Model & Process Supervision

To safeguard the control plane from segfaults, CUDA driver hangs, out-of-memory kernel panics, and resource leaks, training runs in a dedicated OS subprocess:

```
[Worker Process (Python AsyncIO)]
      │
      ├─ 1. Acquires DB lease & updates heartbeat
      ├─ 2. Writes JSON training plan to isolated temp dir
      ├─ 3. Spawns Subprocess: `python -m aegisai.training.runner --config ...`
      │        │
      │        ├─ stdout pipe: JSON-Lines telemetry stream
      │        ├─ stderr pipe: Captured execution logs (redacted)
      │        └─ PID monitor: Process resource & health tracking
      │
      ├─ 4. Heartbeat loop refreshes lease while PID is alive
      ├─ 5. On cancellation request -> Sends SIGTERM -> Waits 15s -> Sends SIGKILL
      └─ 6. On subprocess exit -> Inspects exit code -> Collects artifact or records error
```

### 5.1 Process Isolation Guarantees
- **Environment Scrubbing:** Subprocess environment is purged of host API keys and database credentials. Only required runtime flags (`PYTHONPATH`, `CUDA_VISIBLE_DEVICES`, cache dirs) are passed.
- **Pipe Redirection:** `stdout` is consumed strictly as a newline-delimited JSON stream of typed events. Non-JSON lines are routed to structured debug logs.
- **Exit Code Protocol:**
  - `0`: Clean completion.
  - `137` (SIGKILL) / `143` (SIGTERM): Cancellation or resource ceiling enforcement.
  - `1`: Unhandled domain exception (parsed from stderr JSON payload).

---

## 6. Lease Fencing & Authority Protocol

AegisAI enforces the proven Phase 8.3 CAS lease fencing across all mutations:

```
DB Mutation Query:
UPDATE training_jobs
SET status = :new_status,
    lease_epoch = lease_epoch + 1,
    updated_at = NOW()
WHERE id = :job_id
  AND lease_token = :worker_lease_token
  AND lease_epoch = :expected_lease_epoch
  AND status NOT IN ('COMPLETED', 'CANCELLED', 'FAILED');
```

- If a worker stalls or experiences network partition exceeding `lease_timeout_seconds` ($60\text{s}$), the control plane allows a healthy worker to claim the job.
- The zombie worker's subsequent CAS mutations **fail with 0 rows updated**, triggering immediate self-termination of the zombie subprocess.

---

## 7. Dataset Consumption & Verification Contract

Training consumes only `APPROVED` `TrainingDatasetVersion` records:

```
Dataset Security Checklist Before Execution:
1. Query DB: DatasetVersion.status == APPROVED (Dual-approval verified).
2. Read Local Manifest: Verify file presence in materialization path.
3. Compute Streaming SHA-256: Assert SHA256(materialized_file) == DatasetVersion.materialization_sha256.
4. Verify Content Identity: Assert Hash(normalized_records) == DatasetVersion.content_identity_sha256.
5. On Mismatch: Abort immediately with DatasetChecksumMismatchError.
```

---

## 8. Deterministic Training Configuration & Cryptographic Hashing

Every training run is parameterized by an immutable, cryptographically hashed configuration:

$$\text{Config Hash} = \text{SHA-256}(\text{Canonical JSON}(\text{Hyperparameters} + \text{Model Metadata} + \text{Dataset Hash} + \text{Backend Capabilities}))$$

```json
{
  "base_model": "meta-llama/Llama-3.1-8B",
  "tokenizer": "meta-llama/Llama-3.1-8B",
  "training_method": "LORA",
  "quantization": "NONE",
  "lora_r": 16,
  "lora_alpha": 32,
  "lora_dropout": 0.05,
  "target_modules": ["q_proj", "v_proj", "k_proj", "o_proj"],
  "learning_rate": 0.0002,
  "batch_size": 4,
  "gradient_accumulation_steps": 4,
  "max_seq_length": 2048,
  "max_steps": 500,
  "seed": 42,
  "gradient_checkpointing": true,
  "dataset_version_id": "8f14e45f-...",
  "dataset_materialization_sha256": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
}
```

Any modification to any hyperparameter produces a completely distinct hash and invalidates cached artifact lookups.

---

## 9. Resource Limits & Operational Safety Controls

To protect multi-tenant infrastructure, the runtime enforces explicit operational ceilings:

| Limit Dimension | Default Setting | Hard Maximum | Action on Violation |
|---|---|---|---|
| **Max Total Wall-Clock Time** | 2 hours ($7,200\text{s}$) | 8 hours ($28,800\text{s}$) | SIGTERM subprocess $\rightarrow$ `TrainingTimeoutError` |
| **Max Sequence Length** | 2,048 tokens | 8,192 tokens | Validation rejection during preflight |
| **Max Dataset Records** | 50,000 samples | 250,000 samples | Validation rejection during preflight |
| **GPU Memory Ceiling** | 90% allocated VRAM | 95% allocated VRAM | Early abort with `TrainingCUDAMemoryError` |
| **Max Checkpoint Frequency** | Every 100 steps | Every 50 steps | Throttled by scheduler |

---

## 10. Checkpoint Serialization & Phase 8.4 ArtifactStore Boundary

The training execution plane produces standard SafeTensors adapter artifacts and hands them off exclusively through Phase 8.4:

```
[Training Subprocess]
      │
      ├─ 1. Serializes model.save_pretrained(tmp_staging_dir, safe_serialization=True)
      ├─ 2. Validates SafeTensors header (Phase 8.4 pure-Python validate_safetensors_header)
      │
[Worker Process]
      ├─ 3. Invokes Phase 8.4 ArtifactPublisher.begin_publication(...)
      ├─ 4. Copies SafeTensors & adapter_config.json into publisher staging directory
      ├─ 5. Invokes ArtifactPublisher.publish(artifact_type=ArtifactType.LORA_ADAPTER, ...)
      │        │
      │        ├─ Streams SHA-256 for all payload files
      │        ├─ Generates deterministic artifact manifest
      │        └─ Atomically publishes to CAS filesystem storage
      │
      └─ 6. Registers artifact record in DB via fenced CAS update -> Status: REGISTERED
```

---

## 11. Privacy-Enforcing Numeric Telemetry Architecture

All logs and event streams are strictly scrubbed of customer data. Telemetry packets adhere to the following schema:

```json
{
  "event_type": "TELEMETRY_STEP",
  "job_id": "job_9b3e1c...",
  "step": 50,
  "epoch": 1,
  "loss": 1.4285,
  "learning_rate": 0.000198,
  "grad_norm": 0.384,
  "tokens_per_sec": 1840.5,
  "gpu_memory_allocated_mb": 6144.0,
  "elapsed_ms": 45120
}
```

- **Forbidden Fields:** Prompts, completions, error trace dumps containing dataset samples, tokenizer raw text strings, and customer tenant IDs in event payloads.

---

## 12. Graceful & Forced Cancellation Protocol

```mermaid
sequenceDiagram
    participant User as Tenant Operator
    participant API as Control Plane API
    participant DB as PostgreSQL
    participant Worker as Training Worker
    participant Subproc as Training Subprocess

    User->>API: POST /training/jobs/{id}/cancel
    API->>DB: UPDATE status = 'CANCEL_REQUESTED'
    Note over Worker: Heartbeat loop notices status change
    Worker->>Subproc: Send SIGTERM (Graceful drain)
    alt Subprocess exits within 15s
        Subproc-->>Worker: Exit code 0 / 143
    else Deadline exceeded (> 15s)
        Worker->>Subproc: Send SIGKILL (Forced abort)
        Subproc-->>Worker: Process terminated (137)
    end
    Worker->>DB: Fenced update: status = 'CANCELLED'
    Worker->>Worker: Purge temporary staging directories
```

---

## 13. Comprehensive Failure Taxonomy & Error Mapping

Every failure condition maps to a strongly-typed domain exception:

| Error Class | Trigger Condition | Recoverable? | Job Final State |
|---|---|---|---|
| **`TrainingHardwareCapabilityError`** | Requested GPU / QLoRA backend unavailable on worker | No (Configuration error) | `FAILED` |
| **`DatasetChecksumMismatchError`** | Materialized dataset content hash differs from DB | No (Tamper/Corruption) | `FAILED` |
| **`TrainingCUDAMemoryError`** | GPU OOM encountered during batch forward/backward | No (OOM) | `FAILED` |
| **`TrainingTimeoutError`** | Total execution time exceeds configured ceiling | No (Limit violation) | `FAILED` |
| **`TrainingLeaseLostError`** | Worker heartbeat lapsed; job reclaimed by peer | Yes (Peer reclaims) | *Reassigned* |
| **`TrainingSubprocessCrashError`** | Subprocess terminated unexpectedly (non-zero exit) | No | `FAILED` |
| **`SafeTensorsValidationError`** | Checkpoint header corrupt or contains invalid keys | No (Artifact corrupt) | `FAILED` |

---

## 14. Reproducibility Classification

Every completed training run is stamped with a reproducibility guarantee level:

1. **`BITWISE_VERIFIED`:** Exact determinism verified with fixed seed, deterministic cuDNN flags, and identical batch ordering across identical hardware.
2. **`CONFIGURATION_REPRODUCIBLE`:** Hyperparameters, dataset version, and base model are identical; stochastic floating-point kernel differences may exist across different GPU architectures.
3. **`ENVIRONMENT_DEPENDENT`:** Training relies on external non-pinned dependencies or non-deterministic GPU kernel operations.

---

## 15. Downstream Evaluation & LLMOps Governance Boundaries

TrainingOps maintains strict architectural separation from model evaluation and deployment:

```
[Training Execution]
        │ (Produces Candidate SafeTensors)
        ▼
   [Phase 8.4] Artifact REGISTERED
        │
        ├─────────────────────────────────────────┐
        ▼                                         ▼
[EvaluationRunner]                         [LLMOps Governance]
- Runs benchmark suite                      - Never called by Training code
- Computes perplexity / accuracy            - Dual-engineer signoff required
- Emits gate pass/fail score                - Promotion to ACTIVE / Production
```

---

## 16. Security & Threat Model

| Threat Vector | Mitigation Mechanism |
|---|---|
| **Model Supply Chain Attack** | `trust_remote_code=False` strictly enforced; only SafeTensors weights loaded. |
| **Dataset Poisoning / Tampering** | Content identity and materialization SHA-256 validated prior to reading. |
| **Arbitrary Code Execution in Worker** | Pure-Python SafeTensors deserialization; zero pickle/PyTorch legacy loading. |
| **Tenant Data Cross-Contamination** | Staging directories partitioned by `tenant_id` and wiped post-run. |
| **Subprocess Privilege Escalation** | Worker runs under restricted non-root service account with limited OS capabilities. |

---

## 17. Production Deployment Topology

```
                  ┌─────────────────────────────────────┐
                  │    AegisAI Web / API Gateway        │
                  │   (Stateless, Zero GPU Dependency)  │
                  └──────────────────┬──────────────────┘
                                     │
                    PostgreSQL 16 (CAS Control Plane)
                    Redis (Telemetry Stream Pub/Sub)
                                     │
         ┌───────────────────────────┼───────────────────────────┐
         ▼                           ▼                           ▼
┌──────────────────┐       ┌──────────────────┐       ┌──────────────────┐
│ NVIDIA GPU Worker│       │ Intel XPU Worker │       │ Local/CI Worker  │
│ (A10G/H100 Nodes)│       │ (Arc / Max Nodes)│       │ (CPU Dev Nodes)  │
│   CUDA + QLoRA   │       │   XPU + LoRA     │       │  Standard LoRA   │
└──────────────────┘       └──────────────────┘       └──────────────────┘
         │                           │                           │
         └───────────────────────────┼───────────────────────────┘
                                     ▼
                   Centralized Artifact CAS Storage
                   (Phase 8.4 SafeTensors Store)
```
