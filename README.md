# AegisAI

## Production-Oriented AI Platform for Agentic Workloads, RAG, LLMOps, Guardrails, and TrainingOps

> AegisAI is a modular, security-first AI platform designed to cover the full lifecycle of modern AI applications: model access, retrieval-augmented generation, tool-using agents, guardrails, observability, evaluation, governance, dataset validation, parameter-efficient fine-tuning, artifact management, and controlled deployment.

---

## Table of Contents

- [1. What is AegisAI?](#1-what-is-aegisai)
- [2. The Problem](#2-the-problem)
- [3. The Core Idea](#3-the-core-idea)
- [4. Product Capabilities](#4-product-capabilities)
- [5. End-to-End Platform](#5-end-to-end-platform)
- [6. System Architecture](#6-system-architecture)
- [7. Request Lifecycle](#7-request-lifecycle)
- [8. Agent Execution Flow](#8-agent-execution-flow)
- [9. RAG Pipeline](#9-rag-pipeline)
- [10. Tool Calling and Agent Safety](#10-tool-calling-and-agent-safety)
- [11. Guardrails Architecture](#11-guardrails-architecture)
- [12. Model Gateway](#12-model-gateway)
- [13. LLMOps](#13-llmops)
- [14. Evaluation and Governance](#14-evaluation-and-governance)
- [15. TrainingOps](#15-trainingops)
- [16. Dataset Lifecycle](#16-dataset-lifecycle)
- [17. Training Job Lifecycle](#17-training-job-lifecycle)
- [18. Artifact and Checkpoint Architecture](#18-artifact-and-checkpoint-architecture)
- [19. Worker Fencing and Zombie Protection](#19-worker-fencing-and-zombie-protection)
- [20. Cancellation and Recovery](#20-cancellation-and-recovery)
- [21. Public Training API](#21-public-training-api)
- [22. Multi-Tenancy and Authority Model](#22-multi-tenancy-and-authority-model)
- [23. Security Architecture](#23-security-architecture)
- [24. Data and Secret Handling](#24-data-and-secret-handling)
- [25. Observability](#25-observability)
- [26. Database Architecture](#26-database-architecture)
- [27. Storage Architecture](#27-storage-architecture)
- [28. Frontend and Backend](#28-frontend-and-backend)
- [29. DevOps and CI/CD](#29-devops-and-cicd)
- [30. Container Architecture](#30-container-architecture)
- [31. Production Qualification](#31-production-qualification)
- [32. Engineering Methodology](#32-engineering-methodology)
- [33. Repository Structure](#33-repository-structure)
- [34. Local Development](#34-local-development)
- [35. Testing Strategy](#35-testing-strategy)
- [36. Performance Engineering](#36-performance-engineering)
- [37. Release Process](#37-release-process)
- [38. Design Decisions](#38-design-decisions)
- [39. Current Support Matrix](#39-current-support-matrix)
- [40. What Is Actually Proven](#40-what-is-actually-proven)
- [41. Known Limitations](#41-known-limitations)
- [42. Roadmap](#42-roadmap)
- [43. Why This Project Is Interesting](#43-why-this-project-is-interesting)
- [44. Engineering Highlights](#44-engineering-highlights)
- [45. Documentation Map](#45-documentation-map)
- [46. License and Contact](#46-license-and-contact)

---

# 1. What is AegisAI?

AegisAI is a production-oriented AI platform built around a simple principle:

> **AI execution should be observable, bounded, secure, reproducible, and governable.**

Instead of treating an AI application as:

```text
User → LLM → Response
```

AegisAI treats it as a complete systems problem:

```text
                    ┌─────────────────────┐
                    │       User          │
                    └──────────┬──────────┘
                               │
                               ▼
                    ┌─────────────────────┐
                    │  Frontend / SDK     │
                    └──────────┬──────────┘
                               │
                               ▼
                    ┌─────────────────────┐
                    │   FastAPI Gateway   │
                    │ Auth / RBAC /       │
                    │ Validation / Limits │
                    └──────────┬──────────┘
                               │
              ┌────────────────┼────────────────┐
              │                │                │
              ▼                ▼                ▼
        ┌──────────┐     ┌──────────┐     ┌──────────┐
        │  Agent   │     │ Training │     │  LLMOps  │
        │   + RAG  │     │   Ops    │     │ + Evals  │
        └────┬─────┘     └────┬─────┘     └────┬─────┘
             │                │                │
             └────────────────┼────────────────┘
                              │
                              ▼
                    ┌─────────────────────┐
                    │ PostgreSQL + Redis  │
                    │ + pgvector          │
                    └──────────┬──────────┘
                               │
                  ┌────────────┼─────────────┐
                  │            │             │
                  ▼            ▼             ▼
               Models       Artifacts     Telemetry
                  │            │             │
                  ▼            ▼             ▼
               Provider      CAS Store     OTel / LLMOps
```

The architecture was intentionally evolved through design gates, implementation gates, adversarial audits, and environmental qualification rather than treating “code written” as equivalent to “production proven.”

---

# 2. The Problem

Modern AI systems fail in places that a basic demo does not show.

A model can generate a plausible answer while the platform still has serious problems:

- tenant isolation can be bypassed
- tools can be executed outside authorization boundaries
- prompts or secrets can leak into telemetry
- a worker can continue writing after it has lost ownership of a job
- a corrupted model artifact can be registered as valid
- an approved training dataset can be accidentally modified
- an API can silently downgrade from a requested accelerator to CPU
- duplicate requests can create multiple active jobs
- cancellation can leave orphaned subprocesses
- infrastructure outages can produce inconsistent state
- model promotion can happen without independent evaluation or approval
- “production readiness” can be declared without representative infrastructure evidence

AegisAI addresses these as explicit architecture and invariants rather than informal conventions.

---

# 3. The Core Idea

The platform is built around **separation of concerns and separation of authority**.

```text
Model Gateway
    owns model access

Agent Runtime
    owns bounded reasoning/tool orchestration

Guardrails
    own safety and data-policy enforcement

PostgreSQL
    owns transactional state

Redis
    owns caching / rate limiting / short-lived coordination

LLMOps
    owns observability, analytics, evaluation metadata, SLOs, alerts

TrainingOps
    owns datasets, jobs, workers, checkpoints, artifacts

Governance
    owns production activation / promotion authority
```

The most important boundary is:

```text
TRAINING COMPLETE
        ≠
QUALITY APPROVED
        ≠
PRODUCTION ACTIVE
```

TrainingOps can create and evaluate a candidate.

TrainingOps cannot make that candidate the production model.

That authority remains outside the training subsystem.

---

# 4. Product Capabilities

AegisAI combines several platform capabilities.

## AI application runtime

- Model gateway abstraction
- Agent execution engine
- Deterministic agent state machine
- Tool registry and authorization
- Tool execution boundary
- Execution limits
- Cancellation
- Structured execution telemetry
- No hidden chain-of-thought persistence

## RAG

- Document ingestion
- Embeddings
- PostgreSQL + pgvector
- Hybrid retrieval
- Reciprocal Rank Fusion (RRF)
- Reranking
- Citation-oriented evidence flow
- Retrieval guardrails
- Retrieval evaluation

## Safety

- Input guards
- Retrieval guards
- DLP controls
- Tool guards
- Context guards
- Output guards
- Secret detection
- Credential detection
- PII detection
- Prompt/injection defenses
- OFF / SHADOW / ENFORCE modes

## LLMOps

- Request telemetry
- Traces
- Metrics
- Model/provider metadata
- Usage and cost analytics
- SLOs
- Alerting
- Evaluation results
- Promotion workflows
- Rollback workflows
- Audit records

## TrainingOps

- Dataset collections
- Immutable dataset versions
- Dataset quality validation
- Training job control plane
- Worker leases
- Universal fencing
- Multi-backend training runtime
- LoRA / QLoRA support boundaries
- SafeTensors artifact storage
- Cryptographic verification
- Checkpoints
- Artifact reconciliation
- Job cancellation
- Recovery / stale worker handling
- Public REST APIs

## Platform Engineering

- Docker
- Production container hardening
- CI/CD
- Static analysis
- Dependency/security scanning
- Secret scanning
- SBOM generation
- Immutable release artifacts
- Staging qualification
- Performance benchmarking
- Failure injection
- Backup/restore verification
- Soak testing

---

# 5. End-to-End Platform

The platform can be viewed as four cooperating planes.

```text
┌──────────────────────────────────────────────────────────────────────┐
│                         AegisAI Platform                             │
├───────────────────────┬───────────────────────┬──────────────────────┤
│ Application Plane     │ AI Runtime Plane      │ Control Plane        │
│                       │                       │                      │
│ Next.js               │ Model Gateway         │ PostgreSQL           │
│ FastAPI               │ Agent Engine          │ Redis                │
│ Public APIs           │ RAG                   │ Jobs                 │
│ Authentication        │ Tools                 │ Dataset versions     │
│ RBAC                   │ Guardrails            │ Leases               │
│                       │ Evaluation            │ Artifact metadata    │
└───────────────────────┴───────────────────────┴──────────────────────┘
                              │
                              ▼
                 ┌────────────────────────┐
                 │ Governance / Delivery  │
                 │                        │
                 │ CI/CD                  │
                 │ Security               │
                 │ Release qualification  │
                 │ Promotion / rollback   │
                 └────────────────────────┘
```

---

# 6. System Architecture

```mermaid
flowchart TB
    U[User / SDK / Client]

    FE[Next.js Frontend]
    API[FastAPI API Gateway]
    AUTH[JWT / JWKS Authentication]
    RBAC[RBAC + Tenant Context]
    RL[Redis Rate Limiting]

    AGENT[Agent Execution Engine]
    RAG[RAG Pipeline]
    TOOLS[Tool Registry + Tool Executor]
    GUARD[Guardrails]
    MODEL[Model Gateway]

    TRAIN[TrainingOps]
    DATA[Dataset Validation]
    JOBS[Training Job Control Plane]
    WORKER[Training Worker]
    ART[Artifact Store / Checkpoints]

    LLMOPS[LLMOps]
    EVAL[Evaluation]
    GOV[Governance]

    DB[(PostgreSQL)]
    VEC[(pgvector)]
    REDIS[(Redis)]

    U --> FE --> API
    API --> AUTH
    AUTH --> RBAC
    API --> RL

    API --> AGENT
    AGENT --> RAG
    AGENT --> TOOLS
    AGENT --> GUARD
    AGENT --> MODEL

    API --> TRAIN
    TRAIN --> DATA
    TRAIN --> JOBS
    JOBS --> WORKER
    WORKER --> ART
    TRAIN --> EVAL

    AGENT --> LLMOPS
    TRAIN --> LLMOPS
    EVAL --> GOV

    RAG --> DB
    RAG --> VEC
    JOBS --> DB
    DATA --> DB
    LLMOPS --> DB

    RL --> REDIS
    WORKER --> REDIS
```

---

# 7. Request Lifecycle

A normal request follows this pattern:

```text
1. Client request
       │
       ▼
2. FastAPI transport boundary
       │
       ▼
3. JWT verification
       │
       ▼
4. AuthenticatedIdentity
       │
       ▼
5. Tenant context + role
       │
       ▼
6. Request schema validation
       │
       ▼
7. Rate limiting / resource bounds
       │
       ▼
8. Service layer
       │
       ├──────────────► Agent
       │
       ├──────────────► RAG
       │
       ├──────────────► TrainingOps
       │
       └──────────────► LLMOps
       │
       ▼
9. Domain execution
       │
       ▼
10. Sanitized response DTO
       │
       ▼
11. Correlated telemetry
       │
       ▼
12. Client response
```

The router is intentionally thin.

It does not own:

- raw SQL
- hashing
- training logic
- lease fencing
- evaluation mathematics
- artifact byte parsing
- authorization policy

---

# 8. Agent Execution Flow

AegisAI's agent runtime is application-controlled.

```mermaid
flowchart TD
    A[Task / User Request]
    B[Authenticated Context]
    C[Agent State Machine]
    D[Model Gateway]
    E{Model Decision}
    F[Final Answer]
    G[Tool Registry]
    H[Authorization]
    I[Limits Engine]
    J[Tool Executor]
    K[Tool Result]
    L[Guardrails]
    M[Telemetry]

    A --> B --> C --> D --> E

    E -->|Answer| L --> F
    E -->|Tool Call| G --> H --> I --> J --> K --> C

    C --> M
    D --> M
    J --> M
```

The model can propose:

```text
answer
tool call
```

The model cannot:

```text
change tenant_id
change authorization
change limits
select an arbitrary internal tool
execute a tool directly
change the application state machine
bypass guardrails
```

This distinction is foundational.

---

# 9. RAG Pipeline

AegisAI uses PostgreSQL + pgvector instead of immediately introducing a separate vector database.

```mermaid
flowchart LR
    DOC[Document]
    INGEST[Ingestion]
    CHUNK[Chunking]
    EMBED[Embedding]
    STORE[(PostgreSQL + pgvector)]
    LEX[Lexical Search]
    VEC[Vector Search]
    RRF[Hybrid RRF]
    RERANK[Reranker]
    VERIFY[Citation / Evidence Checks]
    CTX[Agent Context]

    DOC --> INGEST --> CHUNK --> EMBED --> STORE
    STORE --> VEC
    STORE --> LEX
    VEC --> RRF
    LEX --> RRF
    RRF --> RERANK --> VERIFY --> CTX
```

The retrieval path was validated in live integration work with real embeddings and PostgreSQL-backed retrieval rather than only mocked interfaces.

---

# 10. Tool Calling and Agent Safety

Tool execution is deliberately layered.

```text
Model proposes tool call
        │
        ▼
ToolRegistry
        │
        ▼
Authorization check
        │
        ▼
Limits check
        │
        ▼
ToolExecutor
        │
        ▼
Sanitized result
        │
        ▼
Agent state transition
```

A direct:

```text
Model → Tool
```

path does not exist architecturally.

The result is observable without persisting private reasoning traces.

---

# 11. Guardrails Architecture

The Guardrails subsystem consists of:

```text
InputGuard
RetrievalGuard
DLPGuard
ToolGuard
ContextGuard
OutputGuard
```

with explicit rollout modes:

```text
OFF
 │
 ├── no blocking
 └── passthrough baseline

SHADOW
 │
 ├── evaluate
 ├── capture policy telemetry
 └── do not alter normal execution

ENFORCE
 │
 ├── block
 ├── sanitize
 └── flag
```

Dataset ingestion also reuses security detectors such as:

```text
SecretDetector
CredentialDetector
PIIDetector
```

The training subsystem does not become the owner of global guardrail policy.

---

# 12. Model Gateway

The Model Gateway provides a replaceable model/provider boundary.

```text
Application
    │
    ▼
ModelGateway
    │
    ├── Provider A
    ├── Provider B
    ├── Open-weight model server
    └── Future provider
```

The architecture deliberately avoids hardcoding model-specific assumptions into higher layers.

The engineering baseline also established a configurable open-model strategy rather than tying the application architecture to one model. The original architecture notes called out model replacement as a first-class requirement.

---

# 13. LLMOps

LLMOps turns model execution into an operational system.

```mermaid
flowchart TD
    REQ[Request / Agent Run]
    TRACE[Trace + Span]
    METRIC[Numeric Metrics]
    COST[Usage / Cost]
    MODEL[Model / Provider Metadata]
    SLO[SLO Evaluation]
    ALERT[Alert Engine]
    EVAL[Evaluation]
    PROMO[Promotion]
    ROLLBACK[Rollback]

    REQ --> TRACE
    REQ --> METRIC
    REQ --> COST
    REQ --> MODEL

    TRACE --> SLO
    METRIC --> SLO
    SLO --> ALERT

    EVAL --> PROMO
    PROMO --> ROLLBACK
```

Live LLMOps integration evidence included:

- real PostgreSQL persistence
- tenant-aware execution
- analytics
- rollup reconciliation
- SLO evaluation
- alert generation
- promotion workflows
- rollback workflows
- multi-tenant concurrency checks
- secret-safety checks

---

# 14. Evaluation and Governance

The core rule is:

```text
Model produced artifact
        ↓
Evaluation
        ↓
PASS / FAIL / INSUFFICIENT_DATA
        ↓
Governance
        ↓
Human authorization
        ↓
Activation
```

Not:

```text
Training finished
        ↓
Production model
```

TrainingOps and EvaluationRunner are separate authority domains.

Governance remains responsible for activation and routing changes.

---

# 15. TrainingOps

TrainingOps was the largest later-stage subsystem.

Its architecture is:

```mermaid
flowchart TD
    CLIENT[Training API Client]
    API[Training REST Gateway]
    SVC[TrainingService]
    DATA[Dataset Repository]
    VALID[DatasetValidator]
    JOB[TrainingJobRepository]
    ORCH[TrainingOrchestrator]
    CAP[CapabilityResolver]
    EXEC[TrainingWorkerExecutor]
    SUP[Subprocess Supervisor]
    BACKEND[LoRA / QLoRA Backend]
    ART[ArtifactPublisher]
    STORE[Artifact Store]
    RECON[Artifact Reconciler]
    EVAL[EvaluationRunner]
    GOV[Governance]

    CLIENT --> API --> SVC
    SVC --> DATA
    SVC --> VALID
    SVC --> JOB
    JOB --> ORCH
    ORCH --> CAP
    ORCH --> EXEC
    EXEC --> SUP
    SUP --> BACKEND
    BACKEND --> ART
    ART --> STORE
    STORE --> RECON
    ART --> EVAL
    EVAL --> GOV
```

---

# 16. Dataset Lifecycle

The dataset lifecycle is designed around immutable approved versions.

```mermaid
stateDiagram-v2
    [*] --> DRAFT
    DRAFT --> VALIDATING
    VALIDATING --> APPROVED
    VALIDATING --> REJECTED
    APPROVED --> [*]

    note right of APPROVED
      Approved versions are immutable.
      Content changes require a new version.
    end note
```

Validation includes the Phase 8.2 pipeline:

```text
streaming ingestion
       ↓
schema parsing
       ↓
normalization
       ↓
zero-width character handling
       ↓
special-token screening
       ↓
secret / DLP / PII checks
       ↓
duplicate checks
       ↓
train/test split checks
       ↓
contamination detection
       ↓
SHA-256 hashing
       ↓
dataset version
       ↓
approval
```

The contamination engine was also hardened with bounded candidate comparisons and early stopping to avoid pathological CPU exhaustion.

---

# 17. Training Job Lifecycle

A training job moves through an explicit state machine.

```mermaid
stateDiagram-v2
    [*] --> QUEUED
    QUEUED --> VALIDATING
    VALIDATING --> RUNNING
    RUNNING --> CHECKPOINTING
    CHECKPOINTING --> EVALUATING
    EVALUATING --> COMPLETED

    QUEUED --> CANCELLED
    VALIDATING --> CANCELLED
    RUNNING --> CANCELLED
    EVALUATING --> CANCELLED

    VALIDATING --> FAILED
    RUNNING --> FAILED
    CHECKPOINTING --> FAILED
    EVALUATING --> FAILED

    RUNNING --> LIMIT_EXCEEDED
    EVALUATING --> LIMIT_EXCEEDED
```

Terminal states are protected against unauthorized resurrection.

---

# 18. Artifact and Checkpoint Architecture

Training artifacts are not stored as arbitrary binary blobs.

The artifact pipeline is:

```mermaid
flowchart LR
    W[Training Worker]
    TMP[Ephemeral Publication Area]
    HASH[Streaming SHA-256]
    MAN[Deterministic Manifest]
    VERIFY[SafeTensors Verification]
    FS[Atomic Rename / Replace]
    DB[(PostgreSQL Metadata)]
    CAS[REGISTERED CAS Artifact]
    REC[Reconciler]

    W --> TMP
    TMP --> HASH
    HASH --> MAN
    MAN --> VERIFY
    VERIFY --> FS --> CAS
    DB --> CAS
    CAS --> REC
```

Important invariants:

- streaming hashing
- 8 MB hash chunks
- deterministic manifest
- SafeTensors header validation
- blocked unsafe extensions
- path traversal protection
- symlink escape protection
- atomic publication
- CAS-style immutability
- corruption detection
- reconciler support

`REGISTERED` is not merely a flag.

It represents an artifact whose physical contents have been verified against the recorded cryptographic metadata.

---

# 19. Worker Fencing and Zombie Protection

This is one of the most important systems-design pieces.

Every authoritative worker mutation is fenced by:

```text
(job_id,
 worker_id,
 lease_token,
 lease_epoch)
```

A stale worker cannot successfully mutate the job simply because it still has an old process.

Conceptually:

```sql
UPDATE training_jobs
SET ...
WHERE job_id = :job_id
  AND worker_id = :worker_id
  AND lease_token = :lease_token
  AND lease_epoch = :lease_epoch;
```

If:

```text
rowcount == 0
```

the worker receives:

```text
TrainingLeaseLostError
```

and must stop.

This protects against:

```text
worker crash
worker pause
network partition
lease takeover
process resurrection
split-brain execution
```

Atomic claiming uses PostgreSQL:

```sql
SELECT ...
FOR UPDATE SKIP LOCKED;
```

This is the database-level coordination mechanism for concurrent worker claims.

---

# 20. Cancellation and Recovery

Cancellation is not simply changing a status string.

The actual path is:

```text
API cancellation
      ↓
authoritative DB state = CANCELLED
      ↓
worker fence no longer matches
      ↓
worker mutation rejected
      ↓
subprocess termination
      ↓
SIGTERM
      ↓
grace period
      ↓
SIGKILL if necessary
      ↓
child/process-tree cleanup
      ↓
no stale completion
      ↓
no stale checkpoint registration
```

Linux qualification specifically validates process-group semantics with:

```text
start_new_session=True
os.killpg(...)
```

to ensure descendant processes do not survive cancellation.

---

# 21. Public Training API

The public TrainingOps API exposes 14 authoritative routes.

## Dataset endpoints

```text
POST   /api/v1/training/datasets
GET    /api/v1/training/datasets
GET    /api/v1/training/datasets/{dataset_id}

POST   /api/v1/training/datasets/{dataset_id}/versions
GET    /api/v1/training/datasets/{dataset_id}/versions
GET    /api/v1/training/datasets/{dataset_id}/versions/{version}

POST   /api/v1/training/datasets/{dataset_id}/versions/{version}/approve
```

## Job endpoints

```text
POST   /api/v1/training/jobs
GET    /api/v1/training/jobs
GET    /api/v1/training/jobs/{job_id}
POST   /api/v1/training/jobs/{job_id}/cancel
```

## Checkpoint endpoints

```text
GET    /api/v1/training/jobs/{job_id}/checkpoints
GET    /api/v1/training/checkpoints/{checkpoint_id}
POST   /api/v1/training/checkpoints/{checkpoint_id}/verify
```

The public API intentionally excludes internal details such as:

```text
storage_uri
absolute_path
worker_id
worker_pid
lease_token
lease_epoch
hostnames
database connection metadata
```

---

# 22. Multi-Tenancy and Authority Model

Tenant identity is server-owned.

```text
JWT
 │
 ▼
AuthenticatedIdentity
 │
 ├── user_id
 ├── tenant_id
 └── roles
```

Client-provided:

```text
X-Tenant-ID
X-User-Role
body.tenant_id
```

does not override authenticated identity.

The system uses the same tenant context across:

```text
API
datasets
jobs
worker claims
artifacts
tool execution
RAG access
telemetry
governance records
```

Foreign-tenant resource access is intentionally normalized to:

```text
404 Not Found
```

to avoid existence leakage.

---

# 23. Security Architecture

AegisAI uses defense in depth.

```mermaid
flowchart TB
    A[Internet / Client]
    B[TLS / Reverse Proxy]
    C[JWT / JWKS Verification]
    D[RBAC]
    E[Tenant Boundary]
    F[Request Validation]
    G[Rate Limiting]
    H[Guardrails / DLP]
    I[Domain Services]
    J[Database Constraints]
    K[Worker Fencing]
    L[Artifact Integrity]
    M[Audit / Telemetry]

    A --> B --> C --> D --> E --> F --> G --> H --> I
    I --> J
    I --> K
    I --> L
    I --> M
```

Hardening includes:

- RS256 JWT verification
- `alg=none` rejection
- issuer/audience validation
- secure tenant resolution
- strict Pydantic models
- `extra="forbid"`
- mass-assignment defenses
- path traversal defenses
- null-byte defenses
- symlink defenses
- serialization extension blocking
- SafeTensors validation
- SHA-256 integrity checks
- universal worker fencing
- production config hardlocks
- security response headers
- Redis-backed rate limiting
- secret scanning
- SAST
- dependency scanning
- container scanning
- SBOM generation

---

# 24. Data and Secret Handling

The project follows an explicit data-classification mindset.

Sensitive values should be represented using secure configuration mechanisms such as:

```text
SecretStr
environment injection
secret stores
```

Never place production credentials inside:

```text
Git
Docker images
logs
telemetry
public API DTOs
README examples
test fixtures
```

A production hardening invariant was added so raw LLM payload capture cannot remain enabled in production even if a caller passes a permissive environment override.

The same concept is used for development-only authentication headers.

---

# 25. Observability

Observability is designed around correlation rather than raw payload capture.

Typical context:

```text
request_id
trace_id
job_id
tenant_id
user_id
```

Training telemetry is numeric-only.

Example:

```json
{
  "step": 120,
  "epoch": 2,
  "loss": 0.84,
  "learning_rate": 0.0002,
  "grad_norm": 1.07,
  "tokens_per_sec": 912.4
}
```

It must not contain:

```text
prompt text
dataset examples
credentials
PII
raw model reasoning
arbitrary serialized payloads
```

Telemetry failure is designed to be non-fatal to the core execution path where appropriate.

---

# 26. Database Architecture

PostgreSQL is the primary consistency authority.

The schema grew incrementally through Alembic migrations.

Key areas include:

```text
Core identity
    tenants
    users
    request traces

RAG
    documents
    document chunks
    retrieval records
    generation traces

Agents
    agent runs
    agent steps
    tool executions

LLMOps
    telemetry
    analytics
    evaluation
    SLOs
    alerts
    governance

TrainingOps
    datasets
    dataset versions
    training jobs
    job events
    checkpoints
    artifact publications
    artifact files
```

TrainingOps additions were deliberately additive and reversible.

The Phase 8.4 migration introduced three artifact-focused tables, bringing the physical table count to 39 including Alembic metadata in the documented staging schema.

---

# 27. Storage Architecture

The design separates:

```text
PostgreSQL
    metadata / control state

Filesystem CAS
    binary artifacts
```

This is useful because relational metadata and large binary payloads have different operational characteristics.

The current concrete TrainingOps artifact implementation is a local filesystem CAS.

The abstraction boundary allows future object storage implementations without rewriting the control-plane service layer.

---

# 28. Frontend and Backend

## Frontend

The broader platform baseline uses:

```text
Next.js
TypeScript
Tailwind CSS
accessible UI primitives
```

The frontend was hardened to support a hermetic build without relying on build-time Google Fonts network access.

Frontend verification included:

```text
ESLint
TypeScript
Next.js production build
```

## Backend

The backend is:

```text
Python
FastAPI
Pydantic
SQLAlchemy
Alembic
pytest
```

The API architecture intentionally keeps transport concerns separate from domain logic.

---

# 29. DevOps and CI/CD

The project includes a production-oriented engineering pipeline.

```mermaid
flowchart LR
    DEV[Developer Commit]
    PR[Pull Request]
    LINT[Ruff]
    TYPE[Mypy]
    TEST[Pytest]
    SAST[Bandit]
    CVE[Dependency Scan]
    SECRET[Secret Scan]
    IMAGE[Docker Build]
    TRIVY[Container Scan]
    SBOM[SBOM]
    REG[Artifact Registry]
    STAGE[Staging]
    QUAL[Qualification]
    PROD[Manual Production Gate]

    DEV --> PR
    PR --> LINT
    PR --> TYPE
    PR --> TEST
    PR --> SAST
    PR --> CVE
    PR --> SECRET
    TEST --> IMAGE
    IMAGE --> TRIVY
    IMAGE --> SBOM
    SBOM --> REG
    TRIVY --> STAGE
    REG --> STAGE
    STAGE --> QUAL
    QUAL --> PROD
```

The hardening work explicitly added CI/CD quality and security controls covering static analysis, dependency/security checks, secret scanning, container verification, SBOM generation, and controlled release flow.

---

# 30. Container Architecture

The production API image uses a hardened multi-stage strategy.

Principles:

```text
build stage
    ↓
runtime stage
```

Runtime is:

- non-root
- minimal
- free of development test assets
- free of build toolchains where unnecessary
- healthchecked
- configurable for worker concurrency
- deployable by immutable image identity

The production Compose topology separates application networking from exposed infrastructure ports and adds stronger Redis/runtime defaults.

---

# 31. Production Qualification

AegisAI introduced a formal qualification framework rather than relying on local developer tests.

Evidence labels:

```text
VALIDATED
IMPLEMENTED
GATED
BLOCKED
NOT EXECUTED
TARGET ONLY
```

Critical rule:

```text
SQLite ≠ PostgreSQL
CPU PyTorch ≠ CUDA
Simulation ≠ hardware validation
Internal security tests ≠ external DAST
Windows process behavior ≠ Linux process semantics
```

This distinction is important because a serious production claim must be tied to representative infrastructure.

---

# 32. Engineering Methodology

The project was developed through a sequence of design, implementation, and audit gates.

Representative phases:

```text
8.2       Dataset ingestion and validation
8.2R      Dataset security/integrity audit

8.3       Training persistence/control plane
8.3R      DB/lease/fencing audit

8.4       Artifact store / SafeTensors
8.4R      Artifact security/integrity audit

8.5A      Hardware feasibility
8.5B      Multi-backend architecture
8.5C      Training runtime
8.5C-R    Adversarial runtime audit

8.6.0     Integration architecture
8.6.0S    Low-level design
8.6.1     Orchestration
8.6.1R    Adversarial orchestration audit

8.7.0     API Gateway HLD
8.7.0S    API Gateway LLD
8.7.1     Dataset APIs
8.7.1R    Dataset API audit
8.7.2     Job APIs
8.7.2R    Job API audit
8.7.3     Checkpoint APIs
8.7.3R    Checkpoint audit
8.7.4     Cancellation / operational controls
8.7.4R    Cancellation audit
8.7.5     API-wide integration closure
8.7.6     Live E2E regression
8.7R      Final TrainingOps audit

8.7Q      Production environment qualification
8.7Q-H    Security / DevOps hardening
8.7Q-RC2  Hardened release-candidate qualification
```

The central engineering loop was:

```text
Understand
   ↓
Design
   ↓
Challenge assumptions
   ↓
Implement
   ↓
Test
   ↓
Measure
   ↓
Audit
   ↓
Document
   ↓
Promote
```

---

# 33. Repository Structure

A representative high-level layout is:

```text
AegisAI/
├── apps/
│   └── web/                       # Next.js frontend
│
├── services/
│   ├── api/
│   │   ├── aegisai/
│   │   │   ├── auth/
│   │   │   ├── guardrails/
│   │   │   ├── llmops/
│   │   │   ├── routers/
│   │   │   ├── training/
│   │   │   │   ├── api_contracts.py
│   │   │   │   ├── datasets/
│   │   │   │   ├── jobs/
│   │   │   │   ├── artifacts/
│   │   │   │   ├── execution/
│   │   │   │   └── orchestration/
│   │   │   └── ...
│   │   ├── alembic/
│   │   ├── tests/
│   │   │   ├── training/
│   │   │   ├── llmops/
│   │   │   ├── guardrails/
│   │   │   └── ...
│   │   └── pyproject.toml
│   │
│   └── training-runtime/
│       └── isolated ML runtime
│
├── infrastructure/
│   └── docker/
│       └── api/
│           └── Dockerfile
│
├── docs/
│   ├── architecture/
│   ├── adr/
│   ├── security/
│   ├── performance/
│   ├── evaluation/
│   ├── operations/
│   └── finetuning_*.md
│
├── staging/
│   ├── qualification scripts
│   ├── performance tooling
│   └── environment-specific evidence
│
├── .github/
│   └── workflows/
│       ├── ci.yml
│       └── cd.yml
│
├── docker-compose.yml
├── docker-compose.prod.yml
├── .env.example
└── README.md
```

---

# 34. Local Development

The exact project environment may evolve, but the intended workflow is:

```bash
# Backend
cd services/api

# create/activate virtual environment
python -m venv .venv

# install dependencies
pip install -e .

# run migrations
alembic upgrade head

# run tests
pytest

# lint
ruff check .

# format
ruff format .

# typing
mypy aegisai
```

Frontend:

```bash
cd apps/web

npm install
npm run lint
npx tsc --noEmit
npm run build
npm run dev
```

Docker:

```bash
docker compose up --build
```

Production topology:

```bash
docker compose \
  -f docker-compose.yml \
  -f docker-compose.prod.yml \
  up -d
```

> Always use project-provided environment examples and secret injection mechanisms. Never commit real credentials.

---

# 35. Testing Strategy

AegisAI uses multiple levels of verification.

## Unit tests

Fast tests for:

- contracts
- state machines
- validation
- hashing
- fencing conditions
- error mapping
- rate limiting
- telemetry
- configuration

## Integration tests

Representative tests for:

- PostgreSQL
- Redis
- dataset lifecycle
- worker claim races
- artifact publication
- evaluation linkage

## Adversarial tests

Examples include:

```text
JWT forgery
alg=none
header spoofing
mass assignment
tenant traversal
SQL injection
path traversal
null-byte injection
symlink escape
rogue artifact files
checksum tampering
lease takeover
split-brain workers
concurrent idempotency
cancellation races
```

## E2E tests

The qualification work validated complete lifecycle traces such as:

```text
Dataset
  ↓
Version
  ↓
APPROVED
  ↓
Job
  ↓
Worker Claim
  ↓
Capability Check
  ↓
Training
  ↓
Checkpoint
  ↓
CAS Verification
  ↓
Evaluation
  ↓
COMPLETED
```

## External qualification

Where required, the project distinguishes internal evidence from external infrastructure checks such as:

```text
real NVIDIA GPU
Linux process semantics
external DAST
long-duration soak
```

---

# 36. Performance Engineering

Performance is measured where performance is part of the contract.

Representative documented staging results include:

```text
GATE-01
25 concurrent PostgreSQL worker claims
p99 ≈ 169.95 ms

GATE-12
25 concurrent API load
p99 ≈ 144.77 ms
≈ 307 RPS
0% recorded errors
```

Large data measurements included:

```text
500 MB dataset stream
~806.90 MB/s ingestion throughput

120 MB SafeTensors publication
~273.14 MB/s publication throughput
```

Training artifact hashing is streaming rather than whole-file loading.

The principle is:

```text
Measure → record → compare against pre-approved target
```

not:

```text
Observe result → change threshold → declare pass
```

---

# 37. Release Process

AegisAI uses explicit release-candidate separation.

```mermaid
flowchart TD
    DEV[Development]
    RC1[RC1]
    QUAL1[Qualification]
    HARDEN[Security / DevOps Hardening]
    RC2[RC2]
    QUAL2[RC2 Qualification]
    FINAL[Final Evidence Merge]
    AUDIT[Principal Engineer Review]
    GA[v1.0.0]

    DEV --> RC1 --> QUAL1
    QUAL1 --> HARDEN --> RC2 --> QUAL2
    QUAL2 --> FINAL --> AUDIT --> GA
```

The important release principle is:

> Historical evidence for one candidate is never silently reused to certify a different binary.

---

# 38. Design Decisions

## PostgreSQL + pgvector

Chosen instead of introducing a standalone vector database for the initial architecture.

Benefits:

- fewer moving parts
- transactional consistency
- one primary operational database
- easier local development
- sufficient retrieval capability for the intended scope

## Redis

Used for:

- caching
- rate limiting
- short-lived coordination

It is not treated as the authoritative source of business state.

## Local filesystem CAS

Used initially for artifact persistence to keep the system simple.

The store is abstracted so object storage can be introduced later without changing the service-level contract.

## Thin routers

FastAPI routers are intentionally kept free of domain logic.

## Explicit capability gating

Requested acceleration cannot silently fall back to another execution mode.

## No hidden chain-of-thought persistence

Observability focuses on operational metadata:

```text
tool calls
latency
usage
state transitions
errors
final outputs
```

rather than private reasoning traces.

---

# 39. Current Support Matrix

| Area | Status |
|---|---|
| CPU StandardLoRA | Validated |
| NVIDIA CUDA LoRA | Implemented / hardware-gated |
| NVIDIA CUDA QLoRA | Implemented / hardware-gated |
| Intel XPU LoRA | Roadmap / outside current GA scope |
| Intel XPU QLoRA | Unsupported / unproven |
| PostgreSQL concurrency | Validated in staging evidence |
| Linux process-tree semantics | Validated in qualification evidence |
| 500 MB dataset streaming | Validated in staging |
| Large SafeTensors publication | Validated in staging |
| Identity / secret isolation | Validated |
| Failure injection | Validated |
| Backup / restore | Validated |
| Observability / privacy | Validated |
| Performance baseline | Validated |
| External Strix DAST | External dependency / separate evidence gate |
| 24-hour hardened RC2 soak | Qualification gate / must use the exact candidate artifact |

---

# 40. What Is Actually Proven

The strongest evidence in the project is at the software and staging layers.

## Proven strongly

- API contract integrity
- tenant isolation
- RBAC boundaries
- dataset approval and immutability
- job idempotency
- PostgreSQL worker claiming
- universal lease fencing
- stale-worker rejection
- cancellation lifecycle
- subprocess cleanup on Linux staging
- artifact cryptographic verification
- SafeTensors validation
- artifact tamper detection
- API response privacy
- numeric-only training telemetry
- evaluation/governance separation
- production configuration hardlocks
- security header enforcement
- rate limiting behavior
- static analysis
- frontend build quality
- container hardening
- CI/CD security controls
- staging performance
- backup/restore
- failure-injection handling

---

# 41. Known Limitations

A serious README should state what is not proven.

## Hardware-dependent

Real CUDA execution requires actual NVIDIA hardware and a compatible CUDA/bitsandbytes environment.

CPU tests do not substitute for this.

## Intel XPU

Intel XPU is intentionally outside the current GA support scope.

The implementation exists as a gated backend, but it is not a GA claim.

## External DAST

Internal penetration suites are not equivalent to an independently executed external dynamic security assessment.

## Long-duration qualification

A short smoke test is not a 24-hour soak.

The final hardened release candidate requires qualification against the exact released artifact.

## Scaling

Distributed multi-node training orchestration remains a later-stage capability rather than part of the current single-node TrainingOps scope.

## Local artifact storage

Current concrete artifact storage is filesystem-based.

Object storage is an architectural extension, not the current implementation.

---

# 42. Roadmap

## Near term

```text
Operational production deployment
Production observability dashboards
Managed object storage
Infrastructure-as-code
Expanded external security assessment
```

## Future training scale

```text
Multi-node training
Ray / Slurm integration
Distributed workers
GPU fleet scheduling
Object-storage-native checkpointing
Artifact lifecycle policies
```

## Future model infrastructure

```text
Broader GPU support
Model serving cluster
Automatic capacity selection
Canary model deployments
Advanced model registry integrations
```

---

# 43. Why This Project Is Interesting

AegisAI is interesting because the difficult part is not “calling an LLM.”

The project demonstrates engineering across the boundaries where real AI systems become difficult:

```text
AI
+
Backend Engineering
+
Distributed Systems
+
Database Concurrency
+
Security
+
MLOps
+
LLMOps
+
Observability
+
DevOps
+
Release Engineering
```

A recruiter can look at the architecture and see examples of:

```text
database-backed distributed locking
lease fencing
idempotency
state machines
artifact integrity
RBAC
multi-tenancy
streaming
fault injection
CI/CD
container security
API design
agent systems
RAG
model evaluation
AI governance
```

That is much more representative of production engineering than a single chatbot demo.

---

# 44. Engineering Highlights

### 1. Universal lease fencing

A stale worker is not trusted merely because it has a valid historical identity.

Ownership is a versioned capability:

```text
job_id
worker_id
lease_token
lease_epoch
```

### 2. Immutable approved data

Approved datasets are treated as immutable snapshots.

### 3. Cryptographically verified artifacts

A checkpoint can only be considered physically valid when the artifact on disk matches its expected cryptographic representation.

### 4. Zero silent downgrade

A requested GPU/quantization capability must either be genuinely available or fail explicitly.

### 5. Thin orchestration

The orchestrator coordinates specialized authorities rather than becoming a second implementation of every subsystem.

### 6. Independent governance

Training does not automatically activate production.

### 7. Evidence-driven qualification

“Implemented” and “validated” are separate classifications.

---

# 45. Documentation Map

Recommended key documentation areas:

```text
docs/
├── architecture/
│   └── system-level design
│
├── adr/
│   └── architectural decision records
│
├── security/
│   └── security controls and threat models
│
├── performance/
│   └── benchmark evidence
│
├── evaluation/
│   └── model / system evaluation
│
├── operations/
│   └── deployment and runbooks
│
├── finetuning_phase_8_2_*.md
├── finetuning_phase_8_3_*.md
├── finetuning_phase_8_4_*.md
├── finetuning_phase_8_5_*.md
├── finetuning_phase_8_6_*.md
├── finetuning_phase_8_7_*.md
└── PRODUCTION_ENVIRONMENT_QUALIFICATION_*.*
```

The most important operational qualification artifacts are:

```text
PRODUCTION_ENVIRONMENT_QUALIFICATION_RUNBOOK.md
PRODUCTION_ENVIRONMENT_QUALIFICATION_MANIFEST.json
PRODUCTION_ENVIRONMENT_QUALIFICATION_REPORT.md
```

---

# 46. License and Contact

Add the repository's actual license and project contact information here.

Do not invent a license, benchmark badge, production badge, security certification, cloud deployment, or customer claim that is not actually present in the repository.

---

# Engineering Philosophy

AegisAI follows five rules:

```text
1. Make authority explicit.
2. Make failure states explicit.
3. Make security boundaries enforceable.
4. Make evidence reproducible.
5. Never claim more than has been demonstrated.
```

The result is not intended to be a claim of mathematical perfection.

It is intended to demonstrate something more useful:

> **A disciplined approach to building AI systems that can be reasoned about, tested, operated, and governed.**

---

## AegisAI at a Glance

```text
┌─────────────────────────────────────────────────────────────────────┐
│                           A E G I S A I                             │
├─────────────────────────────────────────────────────────────────────┤
│                                                                     │
│  Agentic AI        RAG              Guardrails        LLMOps        │
│  ───────────       ───              ─────────         ──────        │
│  State machine     pgvector         DLP              Tracing        │
│  Tool registry     Hybrid RRF       PII              SLOs           │
│  Tool executor     Reranking        Injection        Alerts         │
│  Limits            Citations        Policy           Cost           │
│                                                                     │
│  TrainingOps       Artifact CAS      Governance       DevOps         │
│  ───────────       ───────────       ──────────       ──────         │
│  Datasets          SafeTensors      Evaluation       Docker         │
│  Jobs              SHA-256          Promotion        CI/CD           │
│  Leases            Atomic publish   Rollback         SAST            │
│  LoRA / QLoRA      Reconciliation   Audit            SBOM            │
│                                                                     │
├─────────────────────────────────────────────────────────────────────┤
│ PostgreSQL + pgvector | Redis | FastAPI | Next.js | Python | Docker │
└─────────────────────────────────────────────────────────────────────┘
```

---

## Final Note

This README deliberately emphasizes architecture, engineering controls, and evidence.

It does not claim that a software project is literally “100% secure,” “bug free,” or universally production-ready under every deployment topology. Those are not credible engineering claims.

Instead, it documents:

- what the system is
- what it does
- how it works
- where authority lives
- what has been tested
- what has been measured
- what is validated
- what remains environment-dependent
- how the project should be extended safely
