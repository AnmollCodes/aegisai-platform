# AegisAI Phase 8.0 — Fine-Tuning & TrainingOps High-Level Design (HLD)

**Document Version:** 1.1.0 (Post-Phase 8.0R Architecture Review)  
**Status:** APPROVED ARCHITECTURAL BASELINE  
**Author:** Principal Engineer & Product Architect  
**Subsystem:** TrainingOps / Fine-Tuning Engine  
**Target Release:** AegisAI v1.1.0  
**Frozen Core Baseline:** AegisAI v1.0.0 (commit `87b5db5`)

---

## 1. Product Problem and User Value

### 1.1 Problem Statement
Enterprise organizations utilizing AegisAI require task-specialized LLMs (e.g., internal policy analysis, proprietary code generation, customer support escalation routing, specialized domain classification) that outperform general-purpose foundational models in accuracy, compliance, latency, and operational inference cost.

However, fine-tuning in enterprise environments presents critical risks:
1. **Accidental Production Mutation:** Unvetted fine-tuned models automatically overriding production routing before rigorous offline benchmarking.
2. **Dataset Poisoning & Leakage:** Sensitive customer PII, internal credentials, or contaminated test prompts polluting training corpora.
3. **Reproducibility Failures:** Training checkpoints detached from exact training configurations, dataset versions, tokenizer versions, and base model hashes.
4. **Tenant Data Bleed:** Custom fine-tuned weights or training datasets leaking across organizational tenant boundaries.
5. **Cost & Resource Opacity:** Unbounded GPU utilization and training job execution without deterministic budget caps or financial auditability.

### 1.2 User Value & Solution
AegisAI TrainingOps introduces a **governed, immutable, multi-tenant fine-tuning subsystem** that integrates directly with existing AegisAI infrastructure (`ModelRegistry`, `EvaluationRunner`, `GovernanceService`, and `LLMOps Telemetry`).

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                            AegisAI Control Plane                            │
│                                                                             │
│  ┌─────────────────┐      ┌─────────────────┐      ┌─────────────────┐     │
│  │ TrainingOps     │      │ Evaluation      │      │ Promotion       │     │
│  │ Subsystem       │ ───► │ Framework       │ ───► │ Governance      │     │
│  │ (LoRA / QLoRA)  │      │ (Offline Gates) │      │ (Dual Approval) │     │
│  └─────────────────┘      └─────────────────┘      └─────────────────┘     │
│           │                                                 │               │
│           ▼                                                 ▼               │
│  ┌─────────────────┐                               ┌─────────────────┐     │
│  │ Artifact Store  │                               │ Model Registry  │     │
│  │ (SafeTensors)   │                               │ (Single ACTIVE) │     │
│  └─────────────────┘                               └─────────────────┘     │
│           │                                                 │               │
│           └────────────────────────┬────────────────────────┘               │
│                                    ▼                                        │
│                         ┌─────────────────────┐                             │
│                         │ LLMOps Observability│                             │
│                         │ (Spans/Rollups/Cost)│                             │
│                         └─────────────────────┘                             │
└─────────────────────────────────────────────────────────────────────────────┘
```

---

## 2. Scope

The Phase 8 Fine-Tuning v1 capability encompasses:
1. **Dataset Management & Validation:** JSONL / Parquet dataset registration, format verification, PII/secret scrubbing, dual-hash cryptographic verification (`content_sha256` and `manifest_sha256`), and train/validation/test split isolation.
2. **Supervised Fine-Tuning (SFT) Engine:** Parameter-Efficient Fine-Tuning (PEFT) using **LoRA** and **QLoRA** (4-bit quantized base models) on standard open causal LM architectures (Llama-3.1, Mistral-0.3, Qwen-2.5).
3. **Asynchronous Job Orchestration:** Database-backed worker lease architecture with process supervision, fencing tokens (`lease_epoch`), GPU allocation tracking, timeout enforcement, and cooperative cancellation.
4. **Two-Phase Atomic Checkpoint Management:** Atomic checkpoint serialization, SafeTensors-only storage, tokenizer configuration bundling, and disk/object storage abstractions (`TrainingArtifactStore`).
5. **Evaluation Linkage:** Automated triggering of candidate checkpoint evaluation via the existing `EvaluationRunner` (Phase 7.3) using isolated test partitions.
6. **Candidate Model Registration:** Conversion of verified checkpoints into candidate `DRAFT` models in the existing `llmops.model_registry`.
7. **Governed Promotion Integration:** Enforcing that candidate fine-tuned models cannot be served in production without passing offline gate policies and obtaining quorum dual-approval via `LLMOpsGovernanceService` (Phase 7.7).
8. **Operational Observability:** Ingestion of sanitized training metrics (loss, learning rate, GPU memory, throughput) into `llmops.spans` and rollup aggregations.

---

## 3. Explicit Non-Goals

1. **Full-Parameter Pre-Training / Continued Pre-Training:** v1 is strictly bounded to SFT with PEFT (LoRA/QLoRA). Multi-node distributed pre-training from raw text is excluded.
2. **Reinforcement Learning from Human/AI Feedback (RLHF / DPO / PPO / GRPO):** Preference optimization pipelines are deferred to Fine-Tuning v2.
3. **Direct-to-Production Auto-Activation:** Training completion will **never** automatically deploy or route traffic to a model without explicit offline evaluation passing and governed dual approval.
4. **External Distributed Schedulers:** No introduction of Ray, Slurm, Kubeflow, Temporal, Celery, or JavaClaw in v1. Execution utilizes isolated Python worker subprocesses managed via PostgreSQL row locks and heartbeat leases.
5. **Dynamic Distributed Multi-Node Clustering:** v1 targets single-node multi-GPU or single-GPU training instances.
6. **Runtime Web-Agent Browsing during Training:** Repositories like `MolmoWeb` or `Tandem` are browser-agent tools and are strictly segregated from TrainingOps.

---

## 4. End-to-End Training Lifecycle

The TrainingOps lifecycle consists of seven sequential, auditable gates:

```
Gate 1: Dataset Registration & Multi-Layer Validation
  │   - JSONL format check, chat template syntax compliance
  │   - Unicode normalization (NFKC) & homoglyph/bidi stripping
  │   - PII / DLP regex and credential screening
  │   - Dual-Hash computation: content_sha256 + manifest_sha256
  │   - Train/Test MinHash deduplication (Jaccard similarity < 0.85)
  ▼
Gate 2: Training Job Configuration & Resource Pre-flight
  │   - Base model validation from Model Registry
  │   - Hyperparameter bounds checking (epochs, lr, batch_size, lora_r, lora_alpha)
  │   - Tenant quota & concurrency check; idempotency hash verification
  ▼
Gate 3: Isolated Subprocess Execution & Lease Heartbeat
  │   - Worker acquires lease with fencing token (lease_epoch, lease_token)
  │   - Heartbeat thread: Updates lease_renewed_at every 30s (timeout: 300s)
  │   - SFT Trainer (LoRA/QLoRA) step execution in dedicated OS subprocess
  │   - Periodic numeric-only telemetry streaming (loss, gpu_mem, tokens/s)
  ▼
Gate 4: Two-Phase Atomic Checkpoint Serialization
  │   - Write weights to `.tmp_chk_{id}/` in SafeTensors format
  │   - `fsync()` and compute per-file SHA-256
  │   - Verify SafeTensors header, parameter shapes, and tokenizer vocabulary
  │   - Atomic rename: `.tmp_chk_{id}/` -> `checkpoints/final/`
  ▼
Gate 5: Automated Offline Evaluation
  │   - Hand-off final artifact to existing EvaluationRunner
  │   - Benchmark against golden test partition using GatePolicy
  │   - Produce immutable EvaluationRunRecord (PASS / FAIL)
  ▼
Gate 6: Model Registry Candidate Ingestion
  │   - Register model artifact version in llmops.model_registry as 'DRAFT'
  │   - Bind compound fingerprint (base model SHA + adapter SHA + tokenizer SHA)
  ▼
Gate 7: Governed Dual-Approval Promotion
      - Platform Admin / Tenant Admin requests promotion via GovernanceService
      - Independent quorum approval
      - Atomic transaction sets model to 'ACTIVE' and deprecates previous version
```

---

## 5. Dataset Lifecycle, Lineage, and Contamination Defense

### 5.1 Dataset State Machine
```
[DRAFT] ──► [VALIDATING] ──► [APPROVED] ──► [RETIRED]
                 │
                 ▼
             [REJECTED]
```

### 5.2 Dual-Hashing & Cryptographic Lineage
To prevent in-place tampering, every approved dataset maintains two distinct cryptographic hashes:
1. `content_sha256`: The exact SHA-256 hash computed over the canonical, deterministic representation of all training, validation, and test sample lines.
2. `manifest_sha256`: The SHA-256 hash of the complete metadata manifest.

```json
{
  "dataset_id": "cust-support-intent-v1",
  "version": "1.0.0",
  "tenant_id": "3fa85f64-5717-4562-b3fc-2c963f66afa6",
  "format": "chat_messages",
  "schema_version": "1.0",
  "content_sha256": "8f39a091d3741a6b0c2e9a7e6b5d4c3b2a1e0f9d8c7b6a5e4d3c2b1a0f9e8d7c",
  "manifest_sha256": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
  "sample_count": 1250,
  "train_count": 1000,
  "validation_count": 150,
  "test_count": 100,
  "token_stats": {
    "min_tokens": 45,
    "max_tokens": 2048,
    "avg_tokens": 312.4,
    "total_tokens": 390500
  },
  "created_at": "2026-08-26T14:30:00Z"
}
```

### 5.3 Contamination & Poisoning Defenses
1. **Unicode & Control Character Sanitization:** Normalizes all input text using Unicode NFKC, stripping bidirectional overrides and unprintable zero-width characters.
2. **Chat Template Token Collision Defense:** Rejects any training sample containing raw special tokens (e.g., `<|im_start|>`, `<|end_of_text|>`, `[INST]`) inside user message content.
3. **Train/Test MinHash Deduplication:** Computes 64-bit MinHash signatures for all prompts. Any test prompt sharing $\ge 0.85$ Jaccard similarity with a training prompt causes dataset validation to fail (`REJECTED`).
4. **Automated Secret & PII Scanning:** Scans all samples against regex patterns for API keys (`sk-`, `sk-ant-`), AWS keys, private keys, JWTs, SSNs, and credit cards.

---

## 6. Training Job Lifecycle, Worker Leases, and Fencing Tokens

### 6.1 Job State Machine
```
[QUEUED] ──► [VALIDATING] ──► [RUNNING] ──► [EVALUATING] ──► [COMPLETED]
   │              │              │              │
(cancel)       (error)        (error)        (error)
   ▼              ▼              ▼              ▼
[CANCELLED]   [FAILED]       [FAILED]       [FAILED]
                                 │
                           (time limit)
                                 ▼
                          [LIMIT_EXCEEDED]
```

### 6.2 Worker Lease & Fencing Token Protocol
To eliminate split-brain workers and duplicate execution during transient database or I/O pauses:
- **Heartbeat Cadence:** Background thread sends heartbeat every **30 seconds**.
- **Lease Expiration Window:** **300 seconds** (5 minutes), providing sufficient buffer for long PyTorch compilation, tensor allocation, and checkpoint I/O.
- **Fencing Token (`lease_epoch`):** Every lease acquisition atomically increments `lease_epoch` and issues a unique `lease_token`.
- **Atomic Terminal Updates:** State transitions enforce `WHERE job_id = :id AND lease_token = :token AND lease_epoch = :epoch`. If 0 rows are updated, the worker immediately aborts and purges scratch files.

---

## 7. Hardware Support Matrix & Empirical VRAM Envelope

Fine-Tuning v1 establishes an **Empirical Supported Hardware Matrix** with strict configuration bounds:

| Model Class | Base Model | Quantization | Max Seq Len | Micro-Batch | LoRA Rank ($r$) | Gradient Checkpointing | Target VRAM | Support Level |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Llama-3.1-8B** | `meta-llama/llama-3.1-8b-instruct` | 4-bit (NF4) | 2048 | 1 | 16 | **ON (Mandatory)** | ~9.2 GB | **TIER 1 ($\le 16\text{GB}$)** |
| **Llama-3.1-8B** | `meta-llama/llama-3.1-8b-instruct` | 4-bit (NF4) | 4096 | 1 | 16 | **ON (Mandatory)** | ~13.8 GB | **TIER 1 ($\le 16\text{GB}$)** |
| **Mistral-7B-v0.3**| `mistralai/mistral-7b-instruct-v0.3`| 4-bit (NF4) | 2048 | 1 | 16 | **ON (Mandatory)** | ~8.8 GB | **TIER 1 ($\le 16\text{GB}$)** |
| **Qwen2.5-7B** | `qwen/qwen-2.5-7b-instruct` | 4-bit (NF4) | 2048 | 1 | 16 | **ON (Mandatory)** | ~9.4 GB | **TIER 1 ($\le 16\text{GB}$)** |
| **Llama-3.1-8B** | `meta-llama/llama-3.1-8b-instruct` | 8-bit (int8)| 2048 | 1 | 16 | **ON (Mandatory)** | ~15.6 GB | **TIER 2 ($\ge 16\text{GB}$)**|
| **Llama-3.1-8B** | `meta-llama/llama-3.1-8b-instruct` | 16-bit (bf16)| 2048 | 1 | 16 | **ON (Mandatory)** | ~26.4 GB | **TIER 3 ($\ge 32\text{GB}$)**|

*Pre-flight Policy:* Single-GPU workers with $\le 16\text{GB}$ VRAM will **reject** jobs configured with 16-bit precision, batch size $> 1$, sequence length $> 4096$, or gradient checkpointing disabled.

---

## 8. Checkpoint Serialization & Two-Phase Atomic Publication

### 8.1 Safe Serialization Policy
- **Strict SafeTensors Enforcement:** Weight serialization and deserialization utilize **SafeTensors format exclusively**. PyTorch `.bin`, `.pt`, `.pkl`, and `.joblib` files are strictly rejected to eliminate arbitrary code execution (RCE) risks.
- **Model Loader Invariants:** `trust_remote_code=False` and `weights_only=True` are hardcoded across all model initialization paths.

### 8.2 Two-Phase Checkpoint Publication Protocol
```
1. Stage in Temporary Scratch Directory:
   Path: /storage/tenants/{tenant_id}/jobs/{job_id}/.tmp_chk_{id}/
   Write: adapter_model.safetensors, adapter_config.json, tokenizer.json

2. Flush & Integrity Inspection:
   Execute os.sync() / fsync() on all written files
   Compute SHA-256 per file
   Verify SafeTensors header and tensor shapes

3. Manifest Generation:
   Write manifest.json containing file hashes, base model SHA, and environment metadata

4. Atomic Commit:
   Execute atomic directory rename:
   os.replace('/.../.tmp_chk_{id}', '/.../checkpoints/final')

5. Database Registration:
   Insert record into llmops.training_checkpoints (Status: VERIFIED)
```

---

## 9. Model Identity, Adapter Semantics, and Serving Strategy

### 9.1 Compound Model Fingerprint
Model records in `llmops.model_registry` must store an immutable compound fingerprint:
$$\text{ModelFingerprint} = \text{SHA256}(\text{base\_model\_id} + \text{base\_model\_sha} + \text{adapter\_sha256} + \text{tokenizer\_sha256} + \text{config\_sha256})$$

### 9.2 Adapter-Only vs Merged Model Serving
- **Default (Adapter-Only):** Training produces standalone PEFT LoRA adapter weights (`adapter_model.safetensors`, ~150MB). Base model weights remain shared in read-only local model cache.
- **Optional (Merged Checkpoint Export):** An administrative utility allows exporting a fully merged standalone model checkpoint, which generates a separate `llmops.model_registry` record with `is_merged=True` and distinct SHA-256.

---

## 10. Existing Subsystem Integrations

### 10.1 Evaluation Integration (`EvaluationRunner` — Phase 7.3)
- Training completion automatically triggers `EvaluationRunner.run_evaluation(...)` against the isolated golden test partition.
- The evaluation produces an immutable record in `llmops.evaluations` with status `PASS` or `FAIL`.

### 10.2 Promotion Governance Integration (`LLMOpsGovernanceService` — Phase 7.7)
- Training completion registers the model in `llmops.model_registry` with status **`DRAFT`** (Strictly non-serving).
- To serve traffic, an authorized administrator must submit a promotion request, pass evaluation gate validation, and obtain independent dual-approval quorum.
- The training subsystem has **zero direct write access** to model activation.

### 10.3 LLMOps Telemetry Integration (`LLMOpsCollector` — Phase 7.1)
- Training step metrics stream to `llmops.spans` with span type `training_step`.
- **Privacy Gating:** Telemetry spans contain **only numeric scalars** (`loss`, `lr`, `vram_mb`, `tokens_per_sec`). Zero prompt text or training data is ever recorded in spans or application logs.

---

## 11. Cost Accounting and Quota Governance

1. **Deterministic Cost Computation:**
   $$\text{Cost}_{\text{USD}} = \left( \frac{\text{Duration}_{\text{seconds}}}{3600} \right) \times \text{Rate}_{\text{GPU/hour}} \times N_{\text{GPUs}}$$
2. **Transparent Cost Status:** If GPU hourly rate is unconfigured, record `cost_usd = NULL` with `cost_status = 'UNPRICED'`. Never report $0.00 unless explicitly marked free tier.
3. **Tenant Quotas:** Enforce maximum concurrent jobs (default 2 per tenant) and monthly GPU hour caps.

---

## 12. Crash Recovery and Stale Job Reaper

```
Worker Process Crashes (Host Reboot / OOM / Hard Kill)
                       │
                       ▼
Database record remains status: 'RUNNING'
                       │
                       ▼
TrainingReaper runs every 60s:
`SELECT * FROM llmops.training_jobs WHERE status = 'RUNNING' AND lease_renewed_at < NOW() - INTERVAL '300s'`
                       │
                       ▼
Is retry_count < max_retries (default 2)?
        ├── YES ──► Reset to 'QUEUED', increment retry_count, log warning span
        └── NO  ──► Transition to 'FAILED', error_code: 'WORKER_HEARTBEAT_TIMEOUT'
```

---

## 13. Proposed Database Entities (`llmops` Schema)

```sql
-- 1. Training Datasets
CREATE TABLE llmops.training_datasets (
    dataset_id VARCHAR(64) PRIMARY KEY,
    tenant_id UUID NOT NULL REFERENCES public.tenants(tenant_id) ON DELETE RESTRICT,
    name VARCHAR(128) NOT NULL,
    description TEXT,
    created_by VARCHAR(64) NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- 2. Training Dataset Versions
CREATE TABLE llmops.training_dataset_versions (
    dataset_id VARCHAR(64) NOT NULL REFERENCES llmops.training_datasets(dataset_id) ON DELETE RESTRICT,
    version VARCHAR(32) NOT NULL,
    tenant_id UUID NOT NULL,
    format VARCHAR(32) NOT NULL,
    content_sha256 VARCHAR(64) NOT NULL,
    manifest_sha256 VARCHAR(64) NOT NULL,
    sample_count INTEGER NOT NULL,
    train_count INTEGER NOT NULL,
    validation_count INTEGER NOT NULL,
    test_count INTEGER NOT NULL,
    storage_uri TEXT NOT NULL,
    status VARCHAR(32) NOT NULL DEFAULT 'DRAFT', -- DRAFT, VALIDATING, APPROVED, REJECTED, RETIRED
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    PRIMARY KEY (dataset_id, version)
);

-- 3. Training Jobs
CREATE TABLE llmops.training_jobs (
    job_id VARCHAR(64) PRIMARY KEY,
    tenant_id UUID NOT NULL REFERENCES public.tenants(tenant_id) ON DELETE RESTRICT,
    job_idempotency_hash VARCHAR(64) NOT NULL,
    dataset_id VARCHAR(64) NOT NULL,
    dataset_version VARCHAR(32) NOT NULL,
    base_model_id VARCHAR(128) NOT NULL,
    target_model_name VARCHAR(128) NOT NULL,
    method VARCHAR(32) NOT NULL DEFAULT 'QLORA', -- LORA, QLORA
    hyperparameters JSONB NOT NULL,
    status VARCHAR(32) NOT NULL DEFAULT 'QUEUED', -- QUEUED, VALIDATING, RUNNING, EVALUATING, COMPLETED, FAILED, CANCELLED, LIMIT_EXCEEDED
    worker_id VARCHAR(64),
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
    cost_status VARCHAR(32) DEFAULT 'UNPRICED', -- UNPRICED, ESTIMATED, RECONCILED
    error_code VARCHAR(64),
    error_message TEXT,
    created_by VARCHAR(64) NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    CONSTRAINT uq_tenant_active_job_hash UNIQUE (tenant_id, job_idempotency_hash)
);

-- 4. Training Checkpoints
CREATE TABLE llmops.training_checkpoints (
    checkpoint_id VARCHAR(64) PRIMARY KEY,
    job_id VARCHAR(64) NOT NULL REFERENCES llmops.training_jobs(job_id) ON DELETE RESTRICT,
    tenant_id UUID NOT NULL,
    step INTEGER NOT NULL,
    epoch DOUBLE PRECISION NOT NULL,
    training_loss DOUBLE PRECISION,
    validation_loss DOUBLE PRECISION,
    storage_uri TEXT NOT NULL,
    manifest_sha256 VARCHAR(64) NOT NULL,
    is_final BOOLEAN NOT NULL DEFAULT FALSE,
    is_merged BOOLEAN NOT NULL DEFAULT FALSE,
    status VARCHAR(32) NOT NULL DEFAULT 'CREATED', -- CREATED, VALIDATING, VERIFIED, REGISTERED, CORRUPTED, RETIRED
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
```

---

## 14. API Boundary Specification

Mounted at `/api/v1/training`:

| Method | Route | Description | Auth Roles |
| :--- | :--- | :--- | :--- |
| `POST` | `/api/v1/training/datasets` | Register new dataset & start validation | `tenant_admin`, `platform_admin` |
| `GET` | `/api/v1/training/datasets` | List datasets for tenant | `member`, `tenant_admin`, `platform_admin` |
| `GET` | `/api/v1/training/datasets/{id}/versions` | List dataset versions | `member`, `tenant_admin`, `platform_admin` |
| `POST` | `/api/v1/training/jobs` | Submit new fine-tuning job | `tenant_admin`, `platform_admin` |
| `GET` | `/api/v1/training/jobs` | List training jobs with filters | `member`, `tenant_admin`, `platform_admin` |
| `GET` | `/api/v1/training/jobs/{id}` | Get training job status and metrics | `member`, `tenant_admin`, `platform_admin` |
| `POST` | `/api/v1/training/jobs/{id}/cancel` | Cancel in-flight training job | `tenant_admin`, `platform_admin` |
| `GET` | `/api/v1/training/jobs/{id}/checkpoints` | List checkpoints for job | `member`, `tenant_admin`, `platform_admin` |

---

## 15. Testing Strategy & Strix External Security Suite

1. **Unit Testing:**
   - Unicode NFKC sanitizer and bidi override stripper.
   - Dual-hash computation (`content_sha256`, `manifest_sha256`).
   - MinHash split deduplication ($\ge 0.85$ Jaccard threshold).
   - SafeTensors header parser and parameter bounds checker.
2. **Integration Testing:**
   - PostgreSQL worker lease polling with `lease_epoch` fencing tokens.
   - Two-phase checkpoint atomic publication with `fsync` verification.
   - Automated hand-off from completed job $\to$ `EvaluationRunner` $\to$ `ModelRegistry`.
   - Governance promotion and rollback drill on fine-tuned adapter.
3. **Real Training Validation (Phase 8.9):**
   - Execute real LoRA/QLoRA training on 100–500 sample mini-corpus.
4. **Strix External Adversarial Suite:**
   - Black-box execution of dataset injection, cross-tenant key guessing, and promotion bypass attacks.

---

## 16. Conclusion & Roadmap Alignment

The Phase 8.0 HLD has successfully incorporated all findings from Phase 8.0R.

Next milestone: **Phase 8.0S — Fine-Tuning Low-Level Design (LLD)**.
