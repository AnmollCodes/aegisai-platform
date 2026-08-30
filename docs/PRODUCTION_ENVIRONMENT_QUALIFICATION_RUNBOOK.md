# Phase 8.7Q — AegisAI Production Environment Qualification Runbook

**Document Version:** 1.0.0  
**Classification:** OPERATIONAL RUNBOOK  
**Phase:** 8.7Q (Post-Audit Environment Qualification)  
**Predecessor:** Phase 8.7R Final TrainingOps Audit (CONDITIONALLY PRODUCTION READY)  
**Commit Baseline:** `87b5db586a8abed08c630ea4ce2628dee8cdb00f`  
**SEC-01 Status:** ✅ CLOSED — `llmops_capture_raw_payloads` hard-locked in production  
**Author Role:** Platform Engineering / SRE  
**Target Outcome:** PRODUCTION READY / GA QUALIFIED  

---

> [!IMPORTANT]
> This runbook closes environmental qualification gates only.
> **No product features are added. No TrainingOps architecture is changed. Phase 9 does not start here.**
> Every gate result must be recorded in `PRODUCTION_ENVIRONMENT_QUALIFICATION_REPORT.md`.

---

## Evidence Classification System

Use exactly these labels throughout this runbook and the companion report. Do not substitute.

| Label | Meaning |
|---|---|
| `VALIDATED` | Actually executed on representative infrastructure; evidence recorded |
| `IMPLEMENTED` | Code/configuration exists but not yet run on representative infrastructure |
| `GATED` | Cannot execute without specific infrastructure (hardware, service, network) |
| `BLOCKED` | Execution attempted; a failure prevents progress |
| `NOT EXECUTED` | Deliberate decision not to execute (e.g., XPU Option B) or infrastructure absent |
| `TARGET ONLY` | Sizing/performance target set before evidence exists; must not be promoted |

**Critical substitution rules — violations are audit findings:**

| Never substitute | For |
|---|---|
| SQLite | PostgreSQL |
| CPU PyTorch | CUDA training |
| simulation | GPU execution |
| internal adversarial tests | Strix |
| Windows process behavior | Linux process semantics |

---

## § 1. STAGING TOPOLOGY

### 1.1 Recommended Environment

All qualification work must be performed on a **Linux container host**, not on the development Windows machine.

| Component | Specification | Classification |
|---|---|---|
| **OS** | Ubuntu 22.04 LTS or RHEL 9 (containerized preferred) | TARGET ONLY |
| **Container runtime** | Docker 24+ or containerd 1.7+ with rootless recommended | TARGET ONLY |
| **Orchestration** | Docker Compose (staging) or Kubernetes (production preview) | TARGET ONLY |
| **AegisAI API** | 2× replicas minimum; 4 vCPU / 8 GB RAM each | TARGET ONLY |
| **Training worker** | Separate container; 4 vCPU / 16 GB RAM (CPU-only baseline) | TARGET ONLY |
| **PostgreSQL 16** | 4 vCPU / 16 GB RAM; `pgvector` and `pgcrypto` extensions required | TARGET ONLY |
| **Redis 7** | 2 vCPU / 4 GB RAM; persistence enabled (`AOF + RDB`) | TARGET ONLY |
| **Artifact filesystem** | Local NFS or object-store mount; minimum 100 GB available | TARGET ONLY |
| **Network** | All containers on isolated staging VLAN; no internet except OpenRouter | TARGET ONLY |

### 1.2 GPU Worker (Conditional on CUDA gate)

| Component | Specification | Classification |
|---|---|---|
| **GPU** | NVIDIA GPU with ≥ 16 GB VRAM (A10, RTX 4090, A100 class) | TARGET ONLY |
| **CUDA** | 12.1+ driver; `nvidia-container-toolkit` | TARGET ONLY |
| **VRAM (QLoRA 4-bit NF4)** | Minimum 16 GB VRAM for 7B-class model | TARGET ONLY |
| **bitsandbytes** | ≥ 0.41.0 with CUDA 12.x support | TARGET ONLY |

> Only attach GPU worker if CUDA qualification (§ 5) is in GA scope.
> Document the actual hardware found; do not assume the target is met.

### 1.3 Intel XPU Worker (Conditional on XPU product decision)

Attach only if **Option A** (§ 6) is chosen.

| Component | Specification | Classification |
|---|---|---|
| **Hardware** | Intel Arc A-series or Intel Data Center GPU Flex/Max | TARGET ONLY |
| **Driver** | Intel GPU driver + Intel Extension for PyTorch (IPEX) 2.1+ | TARGET ONLY |

### 1.4 Staging Isolation Requirements

- Staging must use **separate secrets** from production (separate `SECRET_KEY`, `OPENROUTER_API_KEY`, staging DB credentials).
- Staging `DATABASE_URL` must point to the staging PostgreSQL cluster only.
- `app_env=staging` is acceptable; `app_env=production` may also be used to exercise production validators.
- No real user data. Use synthetic datasets generated for qualification only.
- Network egress to OpenRouter is permitted for live LLM calls only.
- Strix target must be an **isolated staging instance**, not a shared development instance.

---

## § 2. CLEAN STAGING DEPLOYMENT

### 2.1 Release Candidate Preparation

```bash
# 1. Verify baseline commit
git rev-parse HEAD
# Expected: 87b5db586a8abed08c630ea4ce2628dee8cdb00f

# 2. Verify clean working tree
git diff --check
git status --short
# Expected: exit 0; no uncommitted changes

# 3. Tag release candidate
git tag -a v1.0.0-rc1 -m "AegisAI TrainingOps RC1 — Pre-GA Qualification"
git push origin v1.0.0-rc1

# 4. Verify tag
git describe --exact-match HEAD
# Expected: v1.0.0-rc1
```

**Record:** actual commit SHA, tag name, timestamp in Report § 2.

### 2.2 Configuration Verification

```bash
# Verify no secrets in repository
git grep -r "SECRET_KEY\s*=" -- "*.py" "*.toml" "*.env"
# Expected: no matches with literal values

git grep -r "postgres://\|postgresql://" -- "*.py" "*.toml"
# Expected: only example/placeholder strings, no live credentials

# Verify .env is not tracked
git ls-files services/api/.env
# Expected: empty (untracked)
```

### 2.3 Container Build

```bash
# Build API image from RC1 tag
docker build -t aegisai-api:v1.0.0-rc1 ./services/api

# Verify image SHA
docker inspect --format='{{.Id}}' aegisai-api:v1.0.0-rc1
# Record image digest in Report § 2
```

### 2.4 Secret Injection (Staging)

All secrets injected via environment variables or secret store. **Never baked into image.**

Required staging secrets:

```
SECRET_KEY             # minimum 32 random bytes (openssl rand -hex 32)
DATABASE_URL           # postgresql+asyncpg://aegisai:PASS@pg-staging:5432/aegisai_staging
REDIS_URL              # redis://redis-staging:6379/0
OPENROUTER_API_KEY     # staging key or production key (scoped)
```

Verify that starting the container with `app_env=production` and `llmops_capture_raw_payloads=True` results in the setting being forced to `False`:

```bash
docker run --rm -e APP_ENV=production -e LLMOPS_CAPTURE_RAW_PAYLOADS=true \
  -e SECRET_KEY=$(openssl rand -hex 32) \
  -e DATABASE_URL=... -e OPENROUTER_API_KEY=... \
  aegisai-api:v1.0.0-rc1 \
  python -c "from aegisai.config import get_settings; s=get_settings(); assert s.llmops_capture_raw_payloads == False; print('SEC-01 OK')"
# Expected: SEC-01 OK
```

### 2.5 Database Migration

```bash
# Apply all migrations against staging PostgreSQL
docker run --rm --env-file staging.env aegisai-api:v1.0.0-rc1 \
  alembic upgrade head

# Verify migration head
docker run --rm --env-file staging.env aegisai-api:v1.0.0-rc1 \
  alembic current
# Expected: 0012_phase8_artifact_publication_tables (head)

# Verify schemas exist
psql $STAGING_DATABASE_URL -c "\dn"
# Expected: public, llmops schemas

# Verify all training tables
psql $STAGING_DATABASE_URL -c "\dt llmops.*"
# Expected: training_datasets, training_dataset_versions, training_jobs,
#           training_job_events, training_checkpoints,
#           training_artifact_publications

# Verify pgvector
psql $STAGING_DATABASE_URL -c "SELECT extname, extversion FROM pg_extension WHERE extname IN ('vector', 'pgcrypto');"
# Expected: both rows present
```

**Acceptance criteria:** All tables created; migration head matches; both extensions present.

---

## § 3. POSTGRESQL QUALIFICATION

### 3.1 Acceptance Criteria (Define Before Execution)

> [!IMPORTANT]
> Acceptance criteria must be agreed and recorded **before** any test is executed. Changing criteria after results are known is an audit violation.

| Criterion | Threshold | Rationale |
|---|---|---|
| Zero duplicate job claims across 20+ concurrent workers | 0 duplicates | `SKIP LOCKED` must be exactly-once |
| Zero fenced writes accepted by zombie workers | 0 accepted | 4-predicate fence must hold |
| Idempotent submission: 100 identical requests → 1 job | 1 job created | Idempotency hash + UNIQUE constraint |
| Cancellation does not resurrect terminal jobs | 0 resurrections | Terminal state immutability |
| p99 job claim latency | < 500ms at 20 concurrent | Baseline queue throughput |
| Zero deadlocks during concurrent claim | 0 deadlocks | `SKIP LOCKED` is deadlock-free by design |
| Reconnect after PG restart | Reconnect within 30s | Pool resilience |
| Connection pool does not exhaust at 50 concurrent | 0 pool timeout errors | `db_pool_size + db_max_overflow` must be sufficient |

### 3.2 Test Execution

```bash
# Run PostgreSQL-backed test suite (requires live PG)
pytest tests/training -q --tb=short \
  -m "not skip_postgres" \
  --database-url "$STAGING_DATABASE_URL"

# Run parallel concurrency test (20 workers)
pytest tests/training/test_job_concurrency_pg.py \
  -n 20 \
  --database-url "$STAGING_DATABASE_URL"
```

#### 3.2.1 Concurrent Claim Test

Spawn 20+ concurrent coroutines, each calling `claim_job_for_worker`. Pre-seed exactly N jobs (where N < 20). Verify:

- Exactly N jobs claimed (no duplicates, no under-claim)
- Workers that find no job return `None` cleanly
- `lease_epoch` incremented exactly once per claim
- `lease_token` is unique per claim

**Record:** N jobs seeded, claims attempted, claims successful, duplicates detected.

#### 3.2.2 Zombie Fencing Test

1. Worker A claims job → `lease_epoch=1, lease_token=A`
2. Reconciler marks job FAILED (simulated stale threshold)
3. Worker B claims job → `lease_epoch=2, lease_token=B`
4. Worker A attempts `fenced_update_job` with epoch=1, token=A
5. Assert: `TrainingLeaseLostError` raised; job row unchanged

**Record:** result of each step; any unexpected mutation.

#### 3.2.3 Idempotency Test

Submit 100 concurrent `POST /jobs` requests with identical payload (same `idempotency_key`). Assert:

- Exactly 1 job row created
- All 100 requests return HTTP 200 or 201 with the same `job_id`
- 0 duplicate rows in `llmops.training_jobs`

**Record:** rows created, response status distribution.

#### 3.2.4 Connection Pool Saturation Test

Ramp concurrent requests to 50. Verify:
- Pool configuration (`db_pool_size=5, db_max_overflow=10`) handles burst via queuing
- No `TimeoutError` or `ConnectionRefusedError` propagates to API response
- If pool is exhausted, API returns HTTP 503 gracefully, not a 500 with stack trace

**Record:** concurrent load, pool metrics, error count and type.

#### 3.2.5 PostgreSQL Restart / Reconnect Test

1. Run 10 background workers heartbeating
2. Restart PostgreSQL container
3. Measure time to reconnect
4. Verify heartbeats resume; no orphan lease held

**Record:** restart time, reconnect time, lease state post-reconnect.

### 3.3 SQLite vs PostgreSQL Evidence Comparison

| Test | SQLite (8.7R) | PostgreSQL (8.7Q) |
|---|---|---|
| Concurrent claim | N/A (serial) | Record actual result |
| `SKIP LOCKED` | Simulated | Live PG behavior |
| `lease_epoch` fencing | ✅ (unit) | Record actual result |
| Idempotency | ✅ (unit) | Record actual result |
| Reconnect | N/A | Record actual result |

---

## § 4. LINUX PROCESS CONTROL

### 4.1 Acceptance Criteria

| Criterion | Expected |
|---|---|
| SIGTERM delivered to training subprocess | Subprocess begins graceful shutdown |
| SIGKILL issued after grace period if SIGTERM not honored | Process terminated unconditionally |
| Child processes of training subprocess terminated | No orphan GPU processes |
| Grandchild processes (e.g., data loader workers) terminated | No orphan workers |
| Staging directory cleaned on lease loss | `shutil.rmtree` confirmed |
| Zombie lease worker cannot write checkpoint | `TrainingLeaseLostError` raised before write |
| Process-tree kill verified via `pstree` / `ps` before and after | 0 residual processes |

### 4.2 Test Procedure

```bash
# All tests must run on Linux container host

# 1. Start training job (use StandardLoRA with synthetic dataset)
#    Record PID of training subprocess

# 2. Simulate lease loss by advancing DB clock or manually expiring lease
#    Observe supervisor.terminate(force=True) called

# 3. Capture process tree before termination
pstree -p $TRAINING_PID

# 4. Wait for termination (grace period + SIGKILL)
#    Capture process tree after termination
sleep $((GRACE_PERIOD + 5))
pstree -p $TRAINING_PID 2>&1
# Expected: pstree reports no process (PID not found)

# 5. Check for any orphan processes
ps aux | grep -E "python|torch" | grep -v grep
# Expected: no training-related processes from the killed job

# 6. Verify staging directory cleaned
ls /tmp/stage_${JOB_ID}_*
# Expected: no such directory
```

### 4.3 Edge Cases

| Case | Procedure | Expected Result |
|---|---|---|
| Subprocess ignores SIGTERM | Block SIGTERM in test subprocess; wait for SIGKILL | Killed unconditionally after grace period |
| Subprocess spawns detached child | Child calls `os.setsid()` before grandchild spawn | Record whether grandchild survives; document finding |
| OOM killer terminates worker | Simulate OOM via `stress-ng` | Reconciler marks job FAILED; no data corruption |
| Disk full during checkpoint write | Fill staging filesystem | `ArtifactPublicationError`; staging cleaned |

> [!WARNING]
> If detached grandchild processes survive SIGKILL on Linux, this is a **ENV-DEF-001** blocker.
> Do not claim VALIDATED if orphan processes are observed. Record as BLOCKED and create an ENV-DEF issue.

---

## § 5. CUDA QUALIFICATION

### 5.1 Prerequisites

```bash
# Verify hardware before executing any CUDA tests
nvidia-smi
# Record: GPU model, VRAM, driver version

python -c "import torch; print(torch.cuda.is_available(), torch.version.cuda)"
# Expected: True, 12.x

python -c "import bitsandbytes as bnb; print(bnb.__version__)"
# Record version

python -c "import peft; print(peft.__version__)"
# Record version
```

**If `torch.cuda.is_available()` returns `False` on the GPU node: STOP. Document as GATED. Do not proceed with CUDA qualification.**

### 5.2 Zero Silent Downgrade Verification

```bash
# Verify that on a host WITHOUT a GPU, the resolver rejects cleanly
python -c "
from aegisai.training.execution.capability import TrainingCapabilityResolver
from aegisai.training.execution.enums import BackendStatus
report = TrainingCapabilityResolver.detect_capabilities()
assert report.status == BackendStatus.BLOCKED or report.selected_backend.name == 'STANDARD_LORA'
print('Zero silent downgrade: OK')
"
```

On the **GPU node**, verify CUDA backend is selected:

```bash
python -c "
from aegisai.training.execution.capability import TrainingCapabilityResolver
report = TrainingCapabilityResolver.detect_capabilities()
print(f'Selected backend: {report.selected_backend}')
print(f'Status: {report.status}')
# Expected on GPU node: selected_backend = CUDA_QLORA (or STANDARD_LORA with GPU available)
"
```

### 5.3 CUDA LoRA / QLoRA Training Lifecycle

Execute the full TrainingOps lifecycle on real CUDA hardware with a real (small) base model:

```bash
# Use a small base model (e.g., TinyLlama/TinyLlama-1.1B or facebook/opt-125m)
# to minimize VRAM and time requirements on staging hardware

# Run the same lifecycle test as Phase 8.7.6 but on CUDA backend
pytest tests/training/test_cuda_lifecycle_e2e.py \
  -v --tb=short \
  --gpu-model="<record actual model>" \
  --backend=cuda_qlora
```

**Required evidence per CUDA run:**

| Evidence | CUDA LoRA | CUDA QLoRA (NF4) |
|---|---|---|
| `torch.cuda.is_available()` | Record | Record |
| Forward pass completes | Record | Record |
| Backward pass completes | Record | Record |
| Loss decreases over steps | Record | Record |
| Adapter gradients isolated (base frozen) | Record | Record |
| GPU memory peak (MB) | Record | Record |
| Checkpoint written as SafeTensors | Record | Record |
| SafeTensors header validated | Record | Record |
| SHA-256 manifest computed | Record | Record |
| Artifact publication completes | Record | Record |
| Artifact verification (verify_checkpoint) | Record | Record |
| Job transitions QUEUED→COMPLETED | Record | Record |
| `trust_remote_code=False` enforced | Record | Record |

### 5.4 GPU OOM Recovery

```bash
# Trigger OOM by intentionally setting batch_size and max_seq_length beyond VRAM
# Expected: TrainingCUDAMemoryError raised
# Expected: operator_action = REDUCE_BATCH_OR_SEQ_LEN
# Expected: Job transitions to FAILED with error_code=GPU_OOM
# Expected: No GPU memory leak (nvidia-smi shows VRAM released)
```

**Record:** VRAM at OOM, error class, operator_action, job final state, VRAM after recovery.

---

## § 6. INTEL XPU PRODUCT DECISION

### 6.1 Decision Gate

This section requires a **product decision** before any engineering work. Two options:

---

#### Option A — XPU is a GA-Supported Optional Backend

**Choose Option A if:** AegisAI will operate Intel GPU workers in production within the GA scope.

If Option A is chosen, execute:

```bash
# Verify XPU hardware
python -c "import torch; import intel_extension_for_pytorch as ipex; print(torch.xpu.is_available())"
# Expected: True

# Run XPU LoRA lifecycle (analogous to § 5.3, but on XPU)
pytest tests/training/test_xpu_lifecycle_e2e.py -v --backend=intel_xpu_lora
```

Required evidence: identical matrix to § 5.3, replacing CUDA with XPU.

---

#### Option B — XPU is Roadmap-Only; Not in GA Scope

**Choose Option B if:** No Intel GPU workers will be operated in production at GA.

If Option B is chosen:

1. Record the decision explicitly: `"Intel XPU LoRA backend: NOT IN GA SCOPE — roadmap-only"`
2. Do **not** remove the working code (the architecture is correct; the gate is hardware absence, not a software defect)
3. Add a note in `PRODUCTION_ENVIRONMENT_QUALIFICATION_REPORT.md` § 6: `NOT EXECUTED — product decision`
4. RISK-04 is closed with classification `NOT EXECUTED (PRODUCT DECISION)`

---

**Record the chosen option in Report § 6 before proceeding.**

---

## § 7. LARGE DATA QUALIFICATION

### 7.1 Acceptance Criteria

| Test | Threshold |
|---|---|
| 500 MB JSONL upload: validation completes | No OOM; process does not crash |
| 500 MB JSONL upload: memory peak | < 2× file size held in RAM at any moment |
| 500 MB JSONL upload: temporary file cleaned on success | Confirmed by `ls` after completion |
| 500 MB JSONL upload: temporary file cleaned on validation failure | Confirmed by `ls` after failure |
| 500 MB JSONL upload: temporary file cleaned on network disconnect | Confirmed by `ls` after disconnect simulation |
| 100 MB+ artifact publication: completes | No error; SHA-256 matches |
| 100 MB+ artifact publication: atomic (no partial artifact visible) | Confirmed by checking final_dir only after complete rename |
| Database transaction for artifact registration: completes | No timeout under default pool settings |

### 7.2 Dataset Generation

```python
# Generate a synthetic 500 MB JSONL dataset for qualification
# No real PII or secrets — synthetic data only
import json, random, string, pathlib

def random_text(length):
    return ''.join(random.choices(string.ascii_letters + ' ', k=length))

output = pathlib.Path("qualification_500mb.jsonl")
target_bytes = 500 * 1024 * 1024
with output.open("w") as f:
    written = 0
    while written < target_bytes:
        sample = {
            "messages": [
                {"role": "system",  "content": "You are a helpful assistant."},
                {"role": "user",    "content": random_text(200)},
                {"role": "assistant","content": random_text(300)},
            ]
        }
        line = json.dumps(sample) + "\n"
        f.write(line)
        written += len(line.encode())

print(f"Generated: {output.stat().st_size / 1024**2:.1f} MB")
```

### 7.3 Upload Test Procedure

```bash
# 1. Measure RAM before upload
free -h

# 2. Submit 500 MB dataset via API
time curl -X POST \
  "http://staging-api:8000/api/v1/training/datasets/qual-ds-001/versions" \
  -H "Authorization: Bearer $STAGING_JWT" \
  -F "version=v1.0" \
  -F "file=@qualification_500mb.jsonl"

# 3. Measure RAM during upload (separate terminal)
watch -n 1 'free -h && ps aux --sort=-%mem | head -5'

# 4. Measure RAM after upload
free -h

# 5. Verify no spool file remains
ls /tmp/spool_* 2>/dev/null
# Expected: No files
```

**Record:** upload duration, peak RAM, RAM after, spool file cleanup confirmed.

### 7.4 Large Artifact Test Procedure

```bash
# Generate 100 MB+ synthetic safetensors artifact for publication
python -c "
import numpy as np
from safetensors.numpy import save_file
# ~100 MB of weights
data = {'layer.weight': np.random.randn(5000, 5000).astype(np.float32)}
save_file(data, '/tmp/qual_adapter.safetensors')
import os; print(f'Artifact size: {os.path.getsize(\"/tmp/qual_adapter.safetensors\") / 1024**2:.1f} MB')
"

# Publish via ArtifactPublisher
python -c "
from pathlib import Path
from aegisai.training.artifacts.publisher import ArtifactPublisher
from aegisai.training.artifacts.store import LocalFilesystemArtifactStore
from aegisai.training.enums import ArtifactType
import time, shutil

store = LocalFilesystemArtifactStore(root=Path('/tmp/qual_artifacts'))
publisher = ArtifactPublisher(store)

tmp = publisher.begin_publication('qual_art_001', 'test-tenant-001', 'job_qual_001')
shutil.copy('/tmp/qual_adapter.safetensors', tmp / 'adapter.safetensors')

start = time.time()
result = publisher.publish(
    artifact_id='qual_art_001',
    tenant_id='test-tenant-001',
    job_id='job_qual_001',
    artifact_type=ArtifactType.LORA_ADAPTER,
    tmp_dir=tmp,
)
elapsed = time.time() - start
print(f'Publication: {elapsed:.2f}s')
print(f'Manifest SHA: {result.manifest_checksum}')
print(f'File count: {result.file_count}')
print(f'Total bytes: {result.total_size_bytes / 1024**2:.1f} MB')
"
```

**Record:** artifact size, publication duration, SHA-256 computation time, manifest checksum.

---

## § 8. STRIX EXTERNAL PENETRATION TEST

### 8.1 Prerequisites

- Isolated staging API instance (not shared dev or production)
- Strix scanner version recorded before execution
- Target build SHA: `87b5db586a8abed08c630ea4ce2628dee8cdb00f` (or RC1 tag)
- Staging API accessible to Strix scanner

### 8.2 Scope

Strix must cover all 14 TrainingOps endpoints plus all pre-existing AegisAI endpoints:

| Attack Category | Specific Targets |
|---|---|
| Authentication bypass | JWT `alg=none`, expired token, malformed token, no token |
| Tenant isolation (IDOR) | Cross-tenant dataset/job/checkpoint reads and mutations |
| RBAC escalation | viewer → member mutation, member → operator approval |
| SQL injection | All `dataset_id`, `job_id`, `checkpoint_id` path parameters |
| Path traversal | Upload filenames, version identifiers, artifact IDs |
| Null byte injection | All string path parameters |
| Mass assignment | Extra fields in `JobCreateRequest`, `DatasetCreateRequest` |
| Upload abuse | Oversized upload, malformed JSONL, binary payloads |
| Resource exhaustion | Concurrent upload flood, concurrent job submission |
| API enumeration | Sequential ID probing on tenant-scoped resources |
| Artifact endpoint abuse | Invalid checkpoint IDs, tampered manifest submission |
| Checkpoint verify abuse | Verify on another tenant's checkpoint |
| Job cancel abuse | Cancel a job owned by another tenant |
| X-Tenant-ID header spoofing | Attempt `X-Tenant-ID` override in production config |

### 8.3 Required Strix Output Fields

Record exactly in Report § 8:

```
Scanner: Strix <version>
Scan date: <ISO 8601>
Target: https://staging-api.<domain>
Target SHA: 87b5db586a8abed08c630ea4ce2628dee8cdb00f
Target tag: v1.0.0-rc1

Findings:
  Critical: <count>
  High: <count>
  Medium: <count>
  Low: <count>
  Informational: <count>

For each finding:
  ID:
  Title:
  Severity:
  Endpoint:
  Description:
  Reproduction:
  Remediation:
  Re-test result:
```

### 8.4 Acceptance Criteria

| Severity | Acceptance Threshold |
|---|---|
| Critical | 0 — any Critical finding blocks GA |
| High | 0 open — must be remediated and re-tested before GA |
| Medium | ≤ 2 open with documented risk acceptance |
| Low | Documented; remediation schedule agreed |
| Informational | Documented; no GA block |

> [!CAUTION]
> If Strix finds a Critical or High finding, **STOP**. Create `ENV-DEF-XXX` per § 18.
> Do not proceed to GA until re-test passes.

### 8.5 Internal vs Strix Evidence

The 130 internal adversarial vectors from Phase 8.7R **do not substitute for Strix**. They remain in the record as complementary internal evidence only.

---

## § 9. SECRETS / IDENTITY / CONFIGURATION

### 9.1 OIDC / JWKS Verification

```bash
# Verify JWKS endpoint is reachable and returns valid keys
curl -s "$JWT_JWKS_URL" | python -m json.tool | grep -c '"kty"'
# Expected: ≥ 1 (at least one key)

# Verify RS256 token issued by real OIDC provider is accepted
# Issue a test token via staging OIDC provider
# Verify: successful authentication, correct tenant_id extracted

# Verify expired token is rejected
# Use a token with exp = now-1s
# Expected: HTTP 401

# Verify token with wrong issuer is rejected
# Expected: HTTP 401

# Verify token with wrong audience is rejected
# Expected: HTTP 401

# Verify `alg=none` token is rejected
# Create a token with algorithm header set to "none"
# Expected: HTTP 401
```

### 9.2 X-Tenant-ID Spoofing

```bash
# With app_env=production and auth_enabled=True:
curl -X GET "http://staging-api:8000/api/v1/training/jobs" \
  -H "X-Tenant-ID: 00000000-0000-0000-0000-000000000001" \
  -H "X-User-Role: admin"
# Expected: HTTP 401 (no JWT provided) or HTTP 403
# Must NOT return data for the spoofed tenant
```

### 9.3 Production Configuration Guards

```bash
# Verify both guards fire in production mode
docker run --rm \
  -e APP_ENV=production \
  -e AUTH_ALLOW_DEV_HEADERS=true \
  -e LLMOPS_CAPTURE_RAW_PAYLOADS=true \
  -e SECRET_KEY=$(openssl rand -hex 32) \
  -e DATABASE_URL=postgresql+asyncpg://... \
  -e OPENROUTER_API_KEY=sk-test \
  aegisai-api:v1.0.0-rc1 \
  python -c "
from aegisai.config import get_settings
s = get_settings()
assert s.auth_allow_dev_headers == False, 'dev header guard FAILED'
assert s.llmops_capture_raw_payloads == False, 'SEC-01 guard FAILED'
print('Both production guards: PASS')
"
```

**Record:** both assertion results in Report § 9.

---

## § 10. FAILURE INJECTION

For each failure scenario, record: **expected behavior**, **observed behavior**, **data integrity outcome**, **operator action**, **recovery time**.

| # | Failure | Injection Method | Expected Behavior |
|---|---|---|---|
| F-01 | PostgreSQL loss (mid-training) | Stop PG container | Heartbeat fails → lease lost → job FAILED via reconciler |
| F-02 | PostgreSQL loss (during dataset upload) | Stop PG container | Transaction rolls back; no partial version record |
| F-03 | Redis loss | Stop Redis container | Non-blocking; training continues; telemetry may buffer |
| F-04 | Network loss (OpenRouter) | Block egress via iptables | Inference calls fail; training unaffected |
| F-05 | OpenRouter 429 | Mock with Toxiproxy | Retry with backoff; eventual success or graceful error |
| F-06 | OpenRouter 5xx | Mock with Toxiproxy | Retry with backoff; eventual circuit break |
| F-07 | GPU OOM | Intentional batch_size overflow | `TrainingCUDAMemoryError` → FAILED; VRAM released |
| F-08 | Worker crash (SIGKILL) | `kill -9 $WORKER_PID` | Reconciler marks job FAILED after stale threshold |
| F-09 | Lease expiry (natural) | Set stale_threshold to 10s; do not heartbeat | Reconciler → FAILED |
| F-10 | Artifact corruption (pre-publish) | Corrupt SafeTensors header in tmp_dir | `ArtifactPublicationError` → FAILED; tmp_dir cleaned |
| F-11 | Artifact corruption (post-publish) | Flip 1 byte in final artifact | `verify_checkpoint` → HTTP 409 |
| F-12 | Disk full (staging filesystem) | Fill staging filesystem to 99% | `ArtifactPublicationError`; no partial artifact |
| F-13 | Subprocess hang | `time.sleep(9999)` in test backend | SIGTERM → SIGKILL after grace; lease lost |
| F-14 | Evaluation failure | Mock eval runner returns `passed=False` | Job → FAILED with evaluation error |
| F-15 | Cancellation race (QUEUED → RUNNING) | Cancel immediately after claim | Winner: terminal state preserved; no resurrection |

> Record actual observed behavior for each. If observed ≠ expected, create `ENV-DEF-XXX`.

---

## § 11. BACKUP AND RESTORE

### 11.1 Backup Procedure

```bash
# 1. Take consistent PostgreSQL backup
pg_dump -Fc --clean --if-exists \
  -h pg-staging -U aegisai aegisai_staging \
  > backup_$(date +%Y%m%d_%H%M%S).pgdump

# 2. Compute backup integrity hash
sha256sum backup_*.pgdump > backup_sha256.txt

# 3. Verify hash
sha256sum -c backup_sha256.txt
# Expected: OK
```

### 11.2 Restore Procedure

```bash
# 1. Provision fresh PostgreSQL instance (restore target)

# 2. Apply extensions
psql -c "CREATE EXTENSION IF NOT EXISTS vector;"
psql -c "CREATE EXTENSION IF NOT EXISTS pgcrypto;"

# 3. Restore from backup
pg_restore -Fc -d aegisai_restored backup_*.pgdump

# 4. Verify schema
psql -d aegisai_restored -c "\dt llmops.*"
# Expected: all 6 training tables present

# 5. Verify foreign keys
psql -d aegisai_restored -c "
SELECT tc.table_name, kcu.column_name, ccu.table_name AS foreign_table
FROM information_schema.table_constraints tc
JOIN information_schema.key_column_usage kcu ON tc.constraint_name = kcu.constraint_name
JOIN information_schema.constraint_column_usage ccu ON ccu.constraint_name = tc.constraint_name
WHERE tc.constraint_type = 'FOREIGN KEY' AND tc.table_schema = 'llmops';
"
# Expected: all FK relationships restored

# 6. Row count reconciliation
psql -d aegisai_restored -c "
SELECT 'training_jobs' AS tbl, COUNT(*) FROM llmops.training_jobs
UNION ALL
SELECT 'training_checkpoints', COUNT(*) FROM llmops.training_checkpoints;
"
# Compare with pre-backup counts

# 7. Boot application against restored DB
docker run --rm -e DATABASE_URL=postgresql+asyncpg://.../aegisai_restored \
  aegisai-api:v1.0.0-rc1 \
  python -m aegisai.health
# Expected: health check passes
```

**Record:** backup size, backup duration, restore duration, row count reconciliation, schema verification, application boot result.

> [!NOTE]
> Do not publish formal RPO/RTO guarantees from a single staging drill. Document observed timings labeled as `TARGET ONLY` until repeated measurements validate them.

---

## § 12. OBSERVABILITY VERIFICATION

### 12.1 Correlation Field Verification

For a complete training lifecycle run, verify the following fields are present and consistent across all log entries and telemetry records:

| Field | Must Appear In |
|---|---|
| `request_id` | Every HTTP request log entry |
| `trace_id` | Correlated across service boundaries |
| `job_id` | All training job events, all telemetry records |
| `checkpoint_id` | All checkpoint and artifact events |
| `tenant_id` | All log entries, all telemetry records, all DB rows |

### 12.2 Telemetry Cleanliness Verification

Capture all telemetry emitted during a training run. Verify:

```bash
# After a training run, dump all StepMetrics records for the job
# Scan for any prompt text, dataset content, secrets, or credentials

python -c "
import json, sys

records = [json.loads(line) for line in open('telemetry_dump.jsonl')]
FORBIDDEN = ['password', 'secret', 'api_key', 'Bearer', 'messages', 'content', 'system', 'user', 'assistant']

for rec in records:
    rec_str = json.dumps(rec).lower()
    for word in FORBIDDEN:
        if word.lower() in rec_str:
            print(f'VIOLATION: {word!r} found in telemetry record: {rec}')
            sys.exit(1)

print(f'Telemetry cleanliness: PASS ({len(records)} records checked)')
"
```

**Record:** record count checked, any violations found.

---

## § 13. PERFORMANCE BASELINE

### 13.1 API Admission Latency

```bash
# Run against staging PostgreSQL (not SQLite)
# Tool: k6 or wrk or hey

# 10 concurrent API clients, 60 seconds
k6 run --vus 10 --duration 60s scripts/k6_training_api.js

# 25 concurrent
k6 run --vus 25 --duration 60s scripts/k6_training_api.js

# 50 concurrent
k6 run --vus 50 --duration 60s scripts/k6_training_api.js

# 100 concurrent (where infrastructure permits)
k6 run --vus 100 --duration 60s scripts/k6_training_api.js
```

### 13.2 Metrics to Record

For each concurrency level:

| Metric | Record |
|---|---|
| Requests per second | Record |
| p50 latency | Record |
| p95 latency | Record |
| p99 latency | Record |
| Error rate (5xx) | Record |
| Connection pool saturation events | Record |

### 13.3 Training Throughput (GPU)

If CUDA gate passes:

| Metric | Record |
|---|---|
| Tokens per second (StandardLoRA, GPU) | Record |
| Tokens per second (QLoRA 4-bit, GPU) | Record |
| GPU utilization (%) | Record |
| VRAM peak (MB) | Record |
| Steps per second | Record |

> All performance numbers from staging must be labeled `STAGING BASELINE` until validated
> on production-representative hardware. Do not publish as SLAs.

---

## § 14. SOAK TEST

### 14.1 Duration

**Minimum:** 24 hours  
**Preferred:** 48 hours (when infrastructure permits)

### 14.2 Load Profile

- 2 concurrent training jobs (CPU or GPU, whichever is qualified)
- 5 concurrent API clients submitting requests continuously
- Heartbeat interval: default (10s)
- Reconciler sweep: every 60s
- Artifact publication: at each job completion

### 14.3 Stop Conditions (Define Before Execution)

Stop and escalate as `ENV-DEF-XXX` if any of the following are observed:

| Condition | Threshold |
|---|---|
| API error rate (5xx) | > 1% over any 5-minute window |
| Memory growth (API process) | > 500 MB over 24 hours (unchecked growth) |
| Memory growth (worker process) | > 200 MB over a single training run |
| DB connection pool exhaustion | Any event |
| Orphan artifact files | Any detected |
| Stale job not reconciled within 2× threshold | Any detected |
| Data corruption (SHA mismatch) | Any detected |
| Zombie worker write accepted | Any detected |

### 14.4 Metrics to Record

| Metric | Frequency | Record |
|---|---|---|
| API 5xx count | Hourly | Record |
| API p99 latency | Hourly | Record |
| RSS memory (API) | Hourly | Record |
| RSS memory (worker) | Per job | Record |
| DB connection count | Hourly | Record |
| Redis connection count | Hourly | Record |
| Telemetry queue depth | Hourly | Record |
| Active worker leases | Hourly | Record |
| Stale jobs reconciled | Per sweep | Record |
| Orphan artifacts detected | Per sweep | Record |
| Disk usage (artifact root) | Hourly | Record |
| Alert count | Per hour | Record |

---

## § 15. RELEASE ACCEPTANCE MATRIX

Complete this matrix after all qualification gates are executed. All rows must reach VALIDATED or explicit product decision (NOT EXECUTED) before GA.

| Gate | RISK | Current State | Required Evidence | Owner | Acceptance Criteria | Result |
|---|---|---|---|---|---|---|
| PostgreSQL concurrency | RISK-01 | GATED | 20+ concurrent claims, zero duplicates, PG-native SKIP LOCKED | Platform Eng | See § 3.1 | ☐ |
| Linux process tree | RISK-06 | GATED | SIGTERM → SIGKILL; zero orphan processes confirmed by `ps` | Platform Eng | See § 4.1 | ☐ |
| CUDA LoRA / QLoRA | RISK-03 | GATED | Real GPU; forward/backward; adapter gradient isolation; artifact publication | ML Infra | See § 5.2–5.3 | ☐ |
| Intel XPU LoRA | RISK-04 | GATED | Option A: real XPU validation. Option B: product decision = NOT IN GA SCOPE | Product + ML Infra | See § 6 | ☐ |
| 500 MB dataset upload | RISK-07 | GATED | Memory bounded; spool cleaned; validation completes | Platform Eng | See § 7.1 | ☐ |
| 100 MB+ artifact | RISK-07 | GATED | Atomic publication; SHA verified; no memory spike | Platform Eng | See § 7.1 | ☐ |
| Strix penetration test | RISK-05 | NOT EXECUTED | Zero Critical, Zero High, Strix report filed | Security | See § 8.4 | ☐ |
| Secrets / identity | — | IMPLEMENTED | OIDC RS256 validated; both production guards verified | Platform Eng | See § 9 | ☐ |
| Failure injection | — | NOT EXECUTED | All 15 scenarios F-01 through F-15 recorded | Platform Eng | See § 10 | ☐ |
| Backup / restore | — | NOT EXECUTED | Full cycle: dump → SHA → restore → schema → app boot | Platform Eng | See § 11 | ☐ |
| Observability | — | IMPLEMENTED | Correlation fields present; telemetry cleanliness verified | Platform Eng | See § 12 | ☐ |
| Performance baseline | — | NOT EXECUTED | p99 < 500ms at 25 concurrent (TARGET ONLY until measured) | Platform Eng | See § 13.2 | ☐ |
| 24-hour soak | — | NOT EXECUTED | Zero stop conditions triggered; metrics recorded | Platform Eng | See § 14.3 | ☐ |

---

## § 16. FINAL RELEASE CLASSIFICATION

At the conclusion of all qualification gates, choose exactly one:

```
┌─────────────────────────────────────────────────────┐
│ PRODUCTION READY                                    │
│                                                     │
│ All gates: VALIDATED or NOT EXECUTED (product       │
│ decision). Zero Critical/High Strix findings.       │
│ 24-hour soak passed. No ENV-DEF issues open.        │
└─────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────┐
│ CONDITIONALLY PRODUCTION READY                      │
│                                                     │
│ One or more gates remain GATED or have accepted     │
│ risk. Open ENV-DEF issues exist. Conditions must    │
│ be documented explicitly.                           │
└─────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────┐
│ NOT PRODUCTION READY                                │
│                                                     │
│ One or more BLOCKED gates. Critical/High Strix      │
│ findings unresolved. Stop conditions triggered      │
│ during soak. Data integrity failure observed.       │
└─────────────────────────────────────────────────────┘
```

**Do NOT automatically upgrade the status.** The result must follow observed evidence.

The current classification entering this runbook is: **CONDITIONALLY PRODUCTION READY** (from Phase 8.7R, SEC-01 now closed).

---

## § 17. REQUIRED DOCUMENTS

| Document | Purpose | Status |
|---|---|---|
| `docs/PRODUCTION_ENVIRONMENT_QUALIFICATION_RUNBOOK.md` | This document — operational instructions | ✅ Created |
| `docs/PRODUCTION_ENVIRONMENT_QUALIFICATION_MANIFEST.json` | Machine-readable gate tracking | ✅ Created |
| `docs/PRODUCTION_ENVIRONMENT_QUALIFICATION_REPORT.md` | Results template — fill in after execution | ✅ Created (template) |
| `docs/finetuning_phase_8_7R_final_audit.md` | Source Phase 8.7R audit (reference) | ✅ Exists |

---

## § 18. CHANGE CONTROL

No features are added during environment qualification. If a blocker is discovered:

1. **STOP** the qualification process for the affected gate
2. Create an `ENV-DEF-XXX` issue with:

```markdown
## ENV-DEF-XXX: <short title>

**Gate:** <e.g., PostgreSQL concurrency / Linux process tree>
**Discovered during:** Phase 8.7Q § <section>
**Date:** <ISO 8601>

### Symptom
<exact observed behavior>

### Root Cause
<analysis>

### Severity
CRITICAL / HIGH / MEDIUM / LOW

### Impact
<what is blocked>

### Minimal Remediation
<smallest change required>

### Verification Plan
<how to confirm fix>

### Code Change Required?
YES / NO
```

3. Only write code if the root cause is a **software defect**. If it is an infrastructure or configuration issue, resolve at that layer.

4. After remediation, re-run the affected qualification gate from scratch.

---

## § 19. FINAL OUTPUT CHECKLIST

The qualification is complete when the following are all true:

- [ ] § 2: RC1 tag applied; deployment verified; migrations applied
- [ ] § 3: PostgreSQL evidence recorded; all acceptance criteria evaluated
- [ ] § 4: Linux process control evidence recorded on Linux host
- [ ] § 5: CUDA evidence recorded (or gate documented as GATED with infrastructure reason)
- [ ] § 6: XPU product decision recorded (Option A or Option B)
- [ ] § 7: Large data qualification evidence recorded
- [ ] § 8: Strix report filed; findings remediated or risk-accepted
- [ ] § 9: Identity / secrets verified on staging
- [ ] § 10: All 15 failure injection scenarios recorded
- [ ] § 11: Backup and restore drill completed
- [ ] § 12: Observability and telemetry cleanliness verified
- [ ] § 13: Performance baseline recorded at ≥ 3 concurrency levels
- [ ] § 14: 24-hour soak test completed; no stop conditions triggered
- [ ] § 15: Release acceptance matrix fully completed
- [ ] § 16: Final classification chosen and recorded in Report
- [ ] `PRODUCTION_ENVIRONMENT_QUALIFICATION_REPORT.md` fully populated
- [ ] `PRODUCTION_ENVIRONMENT_QUALIFICATION_MANIFEST.json` updated to final state

**STOP. DO NOT START PHASE 9 UNTIL THIS CHECKLIST IS COMPLETE AND CLASSIFICATION IS PRODUCTION READY.**
