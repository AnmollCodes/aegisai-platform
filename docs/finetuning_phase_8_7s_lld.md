# Phase 8.7.0S — TrainingOps API Gateway Low-Level Design (LLD)
## Actual Interface Audit & Implementation Contracts

**Status:** `DESIGN ONLY`  
**Phase:** 8.7.0S (TrainingOps API LLD & Interface Audit)  
**Security & Authority Model:** OAuth2/OIDC JWT Verified Principal $\to$ Tenant Scope $\to$ RBAC $\to$ Pydantic Strict $\to$ `TrainingService` / `TrainingOrchestrator`  
**Timing Invariant:** $T_{\text{hb}} = 10\text{s}, T_{\text{lease}} = 300\text{s}, T_{\text{reap}} = 60\text{s} \implies T_{\text{lease}} / T_{\text{hb}} = 30\times$  
**Database Schema Policy:** Zero schema changes / No Migration `0013` (Operates against verified `0011` & `0012`)

---

## 1. Actual API Convention & Platform Standards Audit

Inspecting `aegisai/routers/`, `aegisai/routers/api_v1/`, `aegisai/auth/`, and `aegisai/errors.py` reveals the platform's standardized conventions:

| Convention Dimension | Platform Standard | TrainingOps LLD Specification | Alignment Status |
| :--- | :--- | :--- | :--- |
| **Router Prefix** | `/api/v1/training` | `APIRouter(prefix="/training", tags=["training"])` included in `api_v1` router | ✅ `MATCH` |
| **Authentication** | `Depends(get_current_identity)` | Sourced exclusively from verified Bearer JWT claims; returns `AuthenticatedIdentity` | ✅ `MATCH` |
| **Tenant Extraction** | `identity.tenant_id` | Resolved from verified JWT `tenant_id` claim; zero trust for header/body overrides | ✅ `MATCH` |
| **RBAC Enforcement** | `Depends(require_role(*roles))` | Role checking using `require_role("admin", "operator", "member", "viewer")` | ✅ `MATCH` |
| **Request Parsing** | Pydantic v2 `ConfigDict(frozen=True, extra="forbid")` | Strict request models rejecting server-owned and unknown fields | ✅ `MATCH` |
| **Error Response Envelope** | `{"error": {"code": str, "message": str, "request_id": str, "details": dict}}` | Normalizes all exceptions via `AegisAIError` hierarchy and exception handlers | ✅ `MATCH` |
| **Pagination** | `limit: int = Query(20, ge=1, le=100)`, `offset: int = Query(0, ge=0)` | Bounded list endpoints with stable `(created_at DESC, id DESC)` ordering | ✅ `MATCH` |
| **Request Correlation** | `request.state.request_id` / `X-Request-ID` | Extracted from `RequestIDMiddleware` and propagated through all logs and responses | ✅ `MATCH` |
| **Database Sessions** | `Depends(get_db)` / `session_factory()` | Short-lived async context managers; closed immediately after metadata reads/writes | ✅ `MATCH` |

---

## 2. Actual Service Interface Verification Matrix

This matrix audits the exact end-to-end delegation chain across source code:
$$\text{HTTP Request} \longrightarrow \text{Pydantic Contract} \longrightarrow \text{FastAPI Dependency} \longrightarrow \text{Service Method} \longrightarrow \text{Repository Method} \longrightarrow \text{DB Entity} \longrightarrow \text{HTTP Response}$$

| Endpoint & Method | Pydantic Request Contract | Service Delegation | Repository Delegation | Database Table | Response Contract |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `POST /datasets` | `DatasetCreateRequest` | `TrainingDatasetRepository.create_dataset` | `TrainingDatasetRepository.create_dataset` | `llmops.training_datasets` | `DatasetResponse` (201) |
| `GET /datasets` | Query: `limit`, `offset` | `TrainingDatasetRepository.list_datasets` | `TrainingDatasetRepository.list_datasets` | `llmops.training_datasets` | `DatasetListResponse` (200) |
| `GET /datasets/{id}` | Path: `dataset_id` | `TrainingDatasetRepository.get_dataset` | `TrainingDatasetRepository.get_dataset` | `llmops.training_datasets` | `DatasetResponse` (200) |
| `POST /datasets/{id}/versions` | Multipart `UploadFile` stream | `TrainingService.submit_and_validate_dataset` | `DatasetValidator.validate_stream` + `TrainingDatasetRepository.create_version` | `llmops.training_dataset_versions` | `DatasetVersionResponse` (201) |
| `GET /datasets/{id}/versions` | Path: `dataset_id` | `TrainingDatasetRepository.list_versions` | `TrainingDatasetRepository.list_versions` | `llmops.training_dataset_versions` | `DatasetVersionListResponse` (200) |
| `GET /datasets/{id}/versions/{ver}` | Path: `dataset_id`, `version` | `TrainingDatasetRepository.get_version` | `TrainingDatasetRepository.get_version` | `llmops.training_dataset_versions` | `DatasetVersionDetailResponse` (200) |
| `POST /datasets/{id}/versions/{ver}/approve` | Path: `dataset_id`, `version` | `TrainingService.approve_dataset_version` | `TrainingDatasetRepository.approve_version` | `llmops.training_dataset_versions` | `DatasetVersionResponse` (200) |
| `POST /jobs` | `TrainingJobSubmitRequest` | `DefaultTrainingOrchestrator.submit_job` / `TrainingService.submit_training_job` | `TrainingJobRepository.create_job` | `llmops.training_jobs` | `TrainingJobResponse` (201) |
| `GET /jobs` | Query: `status`, `limit`, `offset`| `TrainingJobRepository.list_jobs` | `TrainingJobRepository.list_jobs` | `llmops.training_jobs` | `TrainingJobListResponse` (200) |
| `GET /jobs/{id}` | Path: `job_id` | `TrainingJobRepository.get_job` | `TrainingJobRepository.get_job` | `llmops.training_jobs` | `TrainingJobResponse` (200) |
| `POST /jobs/{id}/cancel` | `JobCancelRequest` | `DefaultTrainingOrchestrator.cancel_job` | `TrainingJobRepository.cancel_job` | `llmops.training_jobs` | `JobCancelResponse` (200) |
| `GET /jobs/{id}/checkpoints` | Path: `job_id` | `ArtifactRepository.list_checkpoints` | `ArtifactRepository.list_checkpoints` | `llmops.training_checkpoints` | `CheckpointListResponse` (200) |
| `GET /checkpoints/{id}` | Path: `checkpoint_id` | `ArtifactRepository.get_checkpoint` | `ArtifactRepository.get_checkpoint` | `llmops.training_checkpoints` | `CheckpointDetailResponse` (200) |
| `POST /checkpoints/{id}/verify`| Path: `checkpoint_id` | `ArtifactStore.verify_artifact` | `LocalFilesystemArtifactStore.verify_artifact` | `llmops.training_checkpoints` | `CheckpointVerifyResponse` (200) |

---

## 3. Pydantic v2 Request & Response Contracts

### A. Dataset Contracts

```python
class DatasetCreateRequest(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    dataset_id: str = Field(..., min_length=3, max_length=64, pattern=r"^[a-z0-9_\-]+$")
    name: str = Field(..., min_length=1, max_length=128)
    description: str = Field(default="", max_length=1024)

class DatasetResponse(BaseModel):
    model_config = ConfigDict(frozen=True)
    dataset_id: str
    tenant_id: str
    name: str
    description: str
    created_by: str
    created_at: datetime

class DatasetListResponse(BaseModel):
    model_config = ConfigDict(frozen=True)
    items: list[DatasetResponse]
    total: int
    limit: int
    offset: int

class DatasetVersionResponse(BaseModel):
    model_config = ConfigDict(frozen=True)
    dataset_id: str
    version: str
    tenant_id: str
    status: str
    sample_count: int
    train_count: int
    validation_count: int
    test_count: int
    content_identity_sha256: str
    materialization_sha256: str
    manifest_sha256: str
    created_at: datetime
    approved_at: datetime | None = None

class DatasetVersionDetailResponse(DatasetVersionResponse):
    format: str
    storage_uri: str
    normalization_version: str
    validator_version: str
    dlp_policy_version: str
    contamination_policy_version: str
    validation_summary: dict[str, Any] = {}

class DatasetVersionListResponse(BaseModel):
    model_config = ConfigDict(frozen=True)
    items: list[DatasetVersionResponse]
    total: int
    limit: int
    offset: int
```

### B. Training Job Contracts

```python
class HyperparametersRequest(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    learning_rate: float = Field(default=2e-4, gt=0.0, le=1.0)
    batch_size: int = Field(default=4, ge=1, le=128)
    micro_batch_size: int = Field(default=1, ge=1, le=32)
    gradient_accumulation_steps: int = Field(default=4, ge=1, le=64)
    max_steps: int = Field(default=100, ge=1, le=50000)
    max_seq_length: int = Field(default=512, ge=64, le=4096)
    warmup_steps: int = Field(default=10, ge=0, le=1000)
    lora_r: int = Field(default=16, ge=1, le=256)
    lora_alpha: int = Field(default=32, ge=1, le=512)
    lora_dropout: float = Field(default=0.05, ge=0.0, le=0.5)
    target_modules: list[str] = Field(default_factory=lambda: ["q_proj", "v_proj"])

class TrainingJobSubmitRequest(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    dataset_id: str = Field(..., min_length=3, max_length=64)
    dataset_version: str = Field(..., min_length=1, max_length=32)
    base_model_id: str = Field(..., min_length=1, max_length=128)
    target_model_name: str = Field(..., min_length=1, max_length=128)
    baseline_model_id: str | None = Field(default=None, max_length=128)
    hyperparameters: HyperparametersRequest = Field(default_factory=HyperparametersRequest)
    requested_runtime_profile: str = Field(default="gpu_standard", max_length=64)
    priority: int = Field(default=100, ge=1, le=1000)

class TrainingJobResponse(BaseModel):
    model_config = ConfigDict(frozen=True)
    job_id: str
    tenant_id: str
    dataset_id: str
    dataset_version: str
    base_model_id: str
    target_model_name: str
    status: str
    priority: int
    requested_runtime_profile: str
    hyperparameters: dict[str, Any]
    current_step: int | None = None
    max_steps: int | None = None
    latest_loss: float | None = None
    cost_usd: float | None = None
    cost_status: str | None = None
    duration_seconds: float | None = None
    created_at: datetime
    started_at: datetime | None = None
    completed_at: datetime | None = None
    error_code: str | None = None
    error_message: str | None = None

class TrainingJobListResponse(BaseModel):
    model_config = ConfigDict(frozen=True)
    items: list[TrainingJobResponse]
    total: int
    limit: int
    offset: int

class JobCancelRequest(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    reason: str = Field(default="User requested cancellation.", max_length=256)

class JobCancelResponse(BaseModel):
    model_config = ConfigDict(frozen=True)
    job_id: str
    tenant_id: str
    status: str
    cancelled: bool
    message: str
```

### C. Checkpoint & Artifact Contracts

```python
class CheckpointResponse(BaseModel):
    model_config = ConfigDict(frozen=True)
    checkpoint_id: str
    job_id: str
    tenant_id: str
    step: int
    epoch: float
    is_final: bool
    status: str
    artifact_type: str
    manifest_sha256: str
    overall_sha256: str
    training_loss: float | None = None
    validation_loss: float | None = None
    created_at: datetime
    verified_at: datetime | None = None

class CheckpointDetailResponse(CheckpointResponse):
    registered_at: datetime | None = None

class CheckpointListResponse(BaseModel):
    model_config = ConfigDict(frozen=True)
    items: list[CheckpointResponse]
    total: int

class CheckpointVerifyResponse(BaseModel):
    model_config = ConfigDict(frozen=True)
    checkpoint_id: str
    tenant_id: str
    verified: bool
    manifest_sha256: str
    verified_at: datetime
```

---

## 4. Dataset Streaming & Security Ingestion Boundary

1. **Streaming Input Pipeline:**
   - Client sends `POST /api/v1/training/datasets/{dataset_id}/versions?version=1.0.0` with `multipart/form-data` containing `file: UploadFile`.
   - The route streams chunks (64KB) directly to a temporary spool file in a secure temp directory with `0600` permissions.
   - Enforces `TRAINING_MAX_DATASET_UPLOAD_BYTES` (500MB max default). If bytes stream exceeds ceiling, stream terminates immediately and returns `HTTP 413 Payload Too Large`.
2. **Synchronous Preflight & Asynchronous Validation:**
   - Temporary file is passed to `DatasetValidator.validate_stream()`, which performs Phase 8.2 JSONL structural parsing, token counting, DLP regex checks, contamination evaluation, and materialization hashing.
   - If validation passes, `TrainingService` records the immutable `TrainingDatasetVersion` in PostgreSQL in `APPROVED` status (or `REJECTED` if policy failed).
   - Temporary spool file is guaranteed deleted in `finally:` block.

---

## 5. Idempotency & Conflict Resolution

1. **Header Protocol:**
   - Endpoint: `POST /api/v1/training/jobs`
   - Header: `Idempotency-Key: <client-token>`
2. **Canonical Hash Computation:**
   - `job_idempotency_hash = compute_job_idempotency_hash(tenant_id, idempotency_key, dataset_sha256, config_checksum)`
3. **Database Unique Constraint Enforcement:**
   - `uq_training_jobs_tenant_idempotency` on `(tenant_id, job_idempotency_hash)`.
4. **Behavior Matrix:**
   - **Identical Replay:** Same key + identical payload $\to$ Returns existing `TrainingJobResponse` with `HTTP 200 OK` (or `201 Created`).
   - **Conflict Replay:** Same key + different configuration $\to$ Raises `TrainingIdempotencyConflictError`, mapped to `HTTP 409 Conflict`.
   - **Terminal Replay:** Completed or failed job with same idempotency key $\to$ Returns terminal record safely without re-queuing.

---

## 6. Checkpoint Verification & Artifact Integrity Semantics

1. **Canonical Checksum Authority:**
   - In accordance with Phase 8.4 artifact store design, artifact content integrity is based strictly on **deterministic SHA-256 CAS hashes** over the serialized SafeTensors files and `manifest.json`.
   - HMAC is reserved solely for privacy-preserving telemetry hashing (`TelemetryHasher`), avoiding conflicting integrity protocols.
2. **Public Path Masking Invariant:**
   - Endpoints **never** return `storage_uri` or local filesystem paths (`E:\AegisAI\...` or `/tmp/...`).
   - Responses only expose `checkpoint_id`, `step`, `epoch`, `manifest_sha256`, and `overall_sha256`.

---

## 7. Performance Claim Discipline

- **Design Target vs Verification:**
  - The design target for `POST /api/v1/training/jobs` admission latency is $\le 20\text{ms}$.
  - **Engineering Ground Truth:** This is recorded as a **design target** only. It will be verified and benchmarked under realistic PostgreSQL loads during Phase 8.7.6 / 8.7R.

---

## 8. Adversarial Threat Model (30 Attack Vectors)

| ID | Attack Vector | Gateway Defense Mechanism | HTTP Result | Test Type |
| :--- | :--- | :--- | :--- | :--- |
| **01** | Header Tenant Spoofing (`X-Tenant-ID`) | Sourced exclusively from cryptographically verified JWT claims | Ignored / 401 | Auth Test |
| **02** | Body Tenant Spoofing (`{"tenant_id": ...}`) | `extra="forbid"` on all request schemas | 422 Unprocessable | Contract Test |
| **03** | Path Traversal in Dataset ID (`../../etc`) | Regex validation `^[a-z0-9_\-]+$` | 422 Unprocessable | Validation Test |
| **04** | Large Upload Memory Exhaustion | Chunked 64KB streaming read with 500MB byte counter | 413 Payload Too Large| Upload Test |
| **05** | Malformed JSONL Ingestion | Syntax error caught line-by-line in Phase 8.2 validator | 422 Unprocessable | Ingestion Test |
| **06** | Stale Idempotency Key Replay | Idempotency hash returns existing active job | 200 OK | Idempotency Test |
| **07** | Idempotency Key Collision | Different config with same key returns conflict | 409 Conflict | Idempotency Test |
| **08** | Unapproved Dataset Job Submission | Service checks `APPROVED` status; rejects `DRAFT`/`REJECTED` | 409 Conflict | Lifecycle Test |
| **09** | Immutable Dataset Modification | Overwriting approved version raises `DatasetImmutableError` | 409 Conflict | Immutability Test |
| **10** | Cancellation Race on Completed Job | Safe no-op; returns terminal state without resurrecting | 200 OK | Race Test |
| **11** | Foreign Tenant Job Cancellation | Scoped tenant WHERE clause returns 404 Not Found | 404 Not Found | Isolation Test |
| **12** | Foreign Tenant Dataset Access | Scoped tenant WHERE clause returns 404 Not Found | 404 Not Found | Isolation Test |
| **13** | Foreign Tenant Checkpoint Access | Scoped tenant WHERE clause returns 404 Not Found | 404 Not Found | Isolation Test |
| **14** | Role Privilege Escalation (Viewer Submit) | `require_role()` dependency blocks unauthorized role | 403 Forbidden | RBAC Test |
| **15** | Role Privilege Escalation (Member Approve)| `require_role("admin", "operator")` blocks Member | 403 Forbidden | RBAC Test |
| **16** | Unbounded List Query DOS | Max `limit=100` enforced on all query parameters | 422 Unprocessable | Pagination Test |
| **17** | Raw Filesystem Path Disclosure | Response contracts exclude internal storage roots | 200 OK (sanitized) | Security Test |
| **18** | Secret / Prompt Leakage in Logs | Structured logs emit scalar metadata only | N/A | Privacy Test |
| **19** | Subprocess Command Injection | Command line constructed strictly from sanitized enums | N/A | Security Test |
| **20** | Long-Lived DB Transaction Lock | API micro-transactions closed immediately | N/A | Concurrency Test |
| **21** | Hyperparameter Out of Bounds | Range validation on `learning_rate`, `batch_size`, `max_steps` | 422 Unprocessable | Contract Test |
| **22** | Non-Existent Base Model ID | Validated against base model whitelist | 422 Unprocessable | Validation Test |
| **23** | Unsupported Runtime Fallback | Validated against capability matrix; zero silent fallback | 422 Unprocessable | Capability Test |
| **24** | Checkpoint Cryptographic Tampering | Streaming SHA-256 CAS verification returns `verified=False` | 200 OK | Integrity Test |
| **25** | OpenAPI Information Disclosure | Public OpenAPI schema sanitized of internal metadata | 200 OK | Schema Test |
| **26** | Null Byte Injection in Names | Regex filter and null-byte check reject injection | 422 Unprocessable | Validation Test |
| **27** | Gzip / Zip Bomb Upload | Streaming uncompressed byte counter terminates early | 413 Payload Too Large| Upload Test |
| **28** | Concurrent Duplicate Submission | Row lock and partial unique index serialize claims | 200 / 201 | Concurrency Test |
| **29** | Broken Content-Type Assumption | Validates `Content-Type: multipart/form-data` | 400 Bad Request | Validation Test |
| **30** | Stale Lease Fencing Bypass | 4-tuple fence rejects mutations from expired worker | N/A | Fencing Test |

---

## 9. Concurrency & Race Design

1. **Submission Concurrency:**
   - 10 concurrent requests with identical `Idempotency-Key` and configuration: Exactly 1 executes DB insert; 9 receive existing record via unique constraint.
2. **Cancellation Concurrency:**
   - 10 concurrent cancel requests on active job: Atomically updates status to `CANCELLED` and sets event. All 10 receive `HTTP 200 OK (cancelled=True)`.
3. **Cancel vs Completion Race:**
   - If worker finishes before cancel request reaches DB: Status is already `COMPLETED`. Cancel is safely ignored and returns `HTTP 200 OK (cancelled=False, status="COMPLETED")`.

---

## 10. Database Policy & Schema Verification

- **Policy:** **Zero schema migrations.** Phase 8.7 uses existing Migrations `0011` and `0012`.
- **Verified Compatibility:**
  - `TrainingDataset` & `TrainingDatasetVersion` $\to$ Schema `0011`
  - `TrainingJob` & `TrainingJobEvent` $\to$ Schema `0011`
  - `TrainingCheckpoint`, `TrainingArtifactPublication`, `TrainingArtifactFile` $\to$ Schema `0012`
