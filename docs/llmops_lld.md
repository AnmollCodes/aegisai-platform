# AegisAI Phase 7.0S: LLMOps Low-Level Design & PostgreSQL Schema Specification

**Document Version:** `1.0.0`  
**Phase:** Phase 7.0S — Low-Level Design (LLD)  
**Status:** `APPROVED FOR PHASE 7.1 IMPLEMENTATION`  
**Authors:** AegisAI Core Architecture & Platform Engineering Team  
**Date:** August 26, 2026  
**System Target Baseline:** AegisAI v0.1.0-beta.1  
**Deliverable Path:** `docs/llmops_lld.md`  

---

## 1. Executive Summary & Architectural Invariants

Phase 7.0S establishes the concrete **Low-Level Design (LLD)**, data contracts, asynchronous ingestion pipeline, and PostgreSQL database schema for the **AegisAI LLMOps & Observability subsystem**.

### 1.1 Core Architectural Invariants

The design strictly enforces the following engineering principles:
1. **Separation of Subsystem Concerns:**
   - `AgentLimitsEngine`: Exclusively **ENFORCES** runtime resource budgets (tokens, steps, characters, execution time).
   - `Guardrails`: Exclusively **ENFORCES** security policies at request boundaries (`ALLOW`, `FLAG`, `SANITIZE`, `BLOCK`).
   - `ModelGateway`: Exclusively **EXECUTES** upstream model requests, retries, and provider fallbacks.
   - `LLMOps`: Exclusively **OBSERVES, RECORDS, CATALOGS, EVALUATES & GOVERNS RELEASES**. It never executes models, never blocks client inference for non-security reasons, and never acts as a runtime enforcement engine.
2. **Observability Availability Isolation (Fail-Open):**
   - Ordinary observability telemetry failures (span buffer full, database insert timeout, metrics write error) **must never crash or block active client AI inference**.
3. **Security Audit Integrity (Fail-Closed):**
   - Registry activation integrity and security violation audit records enforce fail-closed or transactional retry semantics.
4. **Secret-Safe Telemetry by Default:**
   - Raw customer prompts, proprietary retrieved documents, API keys, database URLs, and `Authorization` headers are strictly excluded from persistent telemetry.
5. **Deterministic Configuration & Experiment Reproducibility:**
   - Every model execution, experiment run, and benchmark binds to an immutable 7-tuple: `(requested_model, actual_model, provider, prompt_version, rag_config_version, guardrail_policy_version, runtime_commit_sha)`.
6. **Authoritative Concurrency Controls:**
   - Entity activation and rollback rely on PostgreSQL row-level locks (`SELECT ... FOR UPDATE`) and partial unique indexes, guaranteeing zero race conditions during concurrent administrative operations.

---

## 2. Package Architecture & Module Structure

All LLMOps components reside under `services/api/aegisai/llmops/` organized by single responsibility:

```
services/api/aegisai/llmops/
├── __init__.py               # Package public API exports
├── contracts.py              # Core Pydantic domain contracts (Spans, Traces, Events)
├── errors.py                 # LLMOps exception hierarchy
├── privacy.py                # Telemetry field classifier & Keyed HMAC hasher
├── collector.py              # Async non-blocking queue & batch buffer (AsyncSpanBuffer)
├── registry/
│   ├── __init__.py
│   ├── models.py             # ModelRegistry service & lifecycle management
│   ├── prompts.py            # PromptRegistry service & YAML loader
│   ├── retrieval.py          # RetrievalConfigRegistry service
│   └── guardrails.py         # GuardrailPolicyRegistry service
├── eval/
│   ├── __init__.py
│   ├── gates.py              # Versioned EvaluationGatePolicy validator
│   ├── experiments.py        # Experiment & ExperimentRun management
│   └── comparison.py         # Multi-variant statistical comparison engine
├── cost/
│   ├── __init__.py
│   ├── calculator.py         # Multi-tier token & USD cost accounting
│   └── snapshots.py          # Pricing snapshot repository & reconciliation
├── metrics/
│   ├── __init__.py
│   ├── latency.py            # Latency breakdown & min-sample percentile tracker
│   └── reliability.py        # Error rate, 429, fallback, and SLO tracker
├── alerts/
│   ├── __init__.py
│   ├── engine.py             # 7-day EMA anomaly detector & deduplication engine
│   └── rules.py              # Alert rule definitions & severity mapping
└── governance/
    ├── __init__.py
    └── promotion.py          # Transactional activation & atomic rollback controller
```

---

## 3. Core Domain Objects & Data Contracts

### 3.1 Trace, Span & Telemetry Hierarchy

```python
from datetime import UTC, datetime
from enum import StrEnum
from typing import Any, Literal
import uuid
from pydantic import BaseModel, Field


class SpanType(StrEnum):
    HTTP_INGRESS = "http_ingress"
    INPUT_GUARDRAIL = "input_guardrail"
    AGENT_RUN = "agent_run"
    AGENT_STEP = "agent_step"
    LLM_INVOCATION = "llm_invocation"
    TOOL_GOVERNANCE = "tool_governance"
    TOOL_EXECUTION = "tool_execution"
    RAG_RETRIEVAL = "rag_retrieval"
    EMBEDDING = "embedding"
    RERANKING = "reranking"
    CONTEXT_GUARDRAIL = "context_guardrail"
    OUTPUT_GUARDRAIL = "output_guardrail"
    CITATION_VERIFICATION = "citation_verification"
    PERSISTENCE = "persistence"


class SpanStatus(StrEnum):
    OK = "ok"
    ERROR = "error"
    BLOCKED = "blocked"
    FALLBACK = "fallback"


class LLMOpsSpan(BaseModel):
    span_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    trace_id: str
    parent_span_id: str | None = None
    request_id: str
    run_id: str | None = None
    tenant_id: str | None = None  # None for global/system spans
    span_name: str
    span_type: SpanType
    start_time: datetime
    end_time: datetime
    duration_ms: int
    status: SpanStatus = SpanStatus.OK
    error_code: str | None = None
    attributes: dict[str, Any] = Field(default_factory=dict)
```

### 3.2 Correlation IDs Invariant Matrix

| Span Type | `request_id` | `trace_id` | `run_id` | `tenant_id` | `parent_span_id` |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`HTTP_INGRESS`** | Required | Required | Optional | Optional (if unauth) | `None` (Root) |
| **`INPUT_GUARDRAIL`** | Required | Required | Optional | Required | Ingress Span |
| **`AGENT_RUN`** | Required | Required | Required | Required | Ingress Span |
| **`AGENT_STEP`** | Required | Required | Required | Required | Agent Run Span |
| **`LLM_INVOCATION`** | Required | Required | Required | Required | Agent Step Span |
| **`TOOL_EXECUTION`** | Required | Required | Required | Required | Agent Step Span |
| **`RAG_RETRIEVAL`** | Required | Required | Required | Required | Tool Span |
| **`OUTPUT_GUARDRAIL`**| Required | Required | Required | Required | Agent Run Span |

---

## 4. Telemetry Privacy & Cryptographic Hashing Design

### 4.1 Telemetry Classification

Fields traversing the telemetry pipeline are classified into four privacy tiers:

```python
class TelemetryDataClassification(StrEnum):
    SAFE_METADATA = "safe_metadata"        # Token counts, latency, status codes, error types
    HASHED_IDENTIFIER = "hashed_identifier"# User IDs, tool argument strings, query terms
    SENSITIVE = "sensitive"                # PII, prompt content (Masked / Discarded)
    SECRET = "secret"                      # API keys, passwords, bearer tokens (Stripped)
```

### 4.2 Dual Hashing Engine (`aegisai.llmops.privacy`)

```python
import hashlib
import hmac


class TelemetryPrivacyHasher:
    """Cryptographic hashing utility for secret-safe telemetry."""

    def __init__(self, platform_hmac_secret: bytes, salt_version: str = "v1") -> None:
        self._secret = platform_hmac_secret
        self._salt_version = salt_version

    @staticmethod
    def canonical_sha256(content: str | bytes) -> str:
        """Deterministic SHA-256 for static artifacts, YAML configs, and dataset checksums."""
        data = content.encode("utf-8") if isinstance(content, str) else content
        return hashlib.sha256(data).hexdigest()

    def tenant_hmac_sha256(self, tenant_id: str, value: str, truncate_len: int = 16) -> str:
        """Keyed HMAC-SHA256 for semi-structured arguments and low-entropy strings.
        
        Prevents offline rainbow table attacks and cross-tenant correlation.
        """
        scoped_key = hmac.new(self._secret, f"{tenant_id}:{self._salt_version}".encode("utf-8"), hashlib.sha256).digest()
        digest = hmac.new(scoped_key, value.encode("utf-8"), hashlib.sha256).hexdigest()
        return digest[:truncate_len]
```

---

## 5. Model Identity & Multi-Tier Cost Accounting

### 5.1 Model Identity Contract

```python
class ModelInvocationRecord(BaseModel):
    request_id: str
    trace_id: str
    run_id: str | None = None
    tenant_id: str
    
    # Model Identity Dimensions
    requested_model: str        # e.g. 'meta-llama/llama-3.1-8b-instruct:free'
    actual_model: str           # e.g. 'meta-llama/llama-3.1-8b-instruct'
    provider: str               # e.g. 'openrouter'
    provider_route: str = "default"
    fallback_used: bool = False
    fallback_model: str | None = None
    
    # Token Accounting
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    cached_tokens: int = 0
    
    # Financial Cost Accounting
    cost_status: Literal["KNOWN", "UNKNOWN", "ESTIMATED", "ACTUAL_RECONCILED"] = "ESTIMATED"
    unit_price_prompt_1m: float | None = None
    unit_price_completion_1m: float | None = None
    total_cost_usd: float | None = None
    pricing_snapshot_id: str | None = None
    pricing_available: bool = True
```

- **Unknown Pricing Rule:** If `pricing_available = False`, `total_cost_usd` is explicitly set to `None` with `cost_status = "UNKNOWN"`. It is **never recorded as 0.00**.

---

## 6. Operational Registries & Lifecycle Governance

### 6.1 State Machine

All registered entities (`Model`, `Prompt`, `RetrievalConfig`, `GuardrailPolicy`) traverse the lifecycle:

```
[ DRAFT ] ──► [ EVALUATING ] ──► [ APPROVED ] ──► [ ACTIVE ] ──► [ DEPRECATED ] ──► [ RETIRED ]
                     │                 │
                     ▼                 ▼
             [ FAILED EVAL ]    [ REJECTED ]
```

### 6.2 Transactional Promotion & Rollback Controller (`aegisai.llmops.governance.promotion`)

```python
from sqlalchemy import select, update
from sqlalchemy.ext.asyncio import AsyncSession


class ConfigurationPromotionController:
    """Atomic promotion and rollback controller backed by PostgreSQL transactions."""

    async def promote_prompt_version(
        self,
        session: AsyncSession,
        prompt_id: str,
        target_version: str,
        gate_policy_id: str,
        evaluation_run_id: str,
        approved_by: str,
    ) -> None:
        async with session.begin_nested():
            # 1. Lock existing active row with FOR UPDATE
            stmt_current = (
                select(PromptRegistryModel)
                .where(PromptRegistryModel.prompt_id == prompt_id, PromptRegistryModel.status == "ACTIVE")
                .with_for_update()
            )
            current = (await session.execute(stmt_current)).scalar_one_or_none()

            # 2. Lock and validate candidate version
            stmt_target = (
                select(PromptRegistryModel)
                .where(PromptRegistryModel.prompt_id == prompt_id, PromptRegistryModel.version == target_version)
                .with_for_update()
            )
            candidate = (await session.execute(stmt_target)).scalar_one_or_none()
            if not candidate:
                raise ConfigurationNotFoundError(f"Prompt {prompt_id} version {target_version} not found.")
            if candidate.status not in ("APPROVED", "DEPRECATED"):
                raise InvalidPromotionStateError(f"Cannot activate prompt in state: {candidate.status}")

            # 3. Transition active pointers atomically
            if current:
                current.status = "DEPRECATED"
                candidate.previous_active_version = current.version

            candidate.status = "ACTIVE"
            candidate.activated_at = datetime.now(UTC)
            candidate.approved_by = approved_by
            candidate.gate_policy_id = gate_policy_id
            candidate.evaluation_run_id = evaluation_run_id

    async def rollback_prompt_version(
        self,
        session: AsyncSession,
        prompt_id: str,
        reason: str,
        actor: str,
    ) -> str:
        async with session.begin_nested():
            stmt_active = (
                select(PromptRegistryModel)
                .where(PromptRegistryModel.prompt_id == prompt_id, PromptRegistryModel.status == "ACTIVE")
                .with_for_update()
            )
            active = (await session.execute(stmt_active)).scalar_one_or_none()
            if not active or not active.previous_active_version:
                raise RollbackUnavailableError(f"No previous active version recorded for prompt {prompt_id}.")

            target_version = active.previous_active_version
            stmt_prev = (
                select(PromptRegistryModel)
                .where(PromptRegistryModel.prompt_id == prompt_id, PromptRegistryModel.version == target_version)
                .with_for_update()
            )
            previous = (await session.execute(stmt_prev)).scalar_one()

            active.status = "DEPRECATED"
            previous.status = "ACTIVE"
            previous.activated_at = datetime.now(UTC)
            return target_version
```

---

## 7. Immutable Experimentation & Evaluation Gates

### 7.1 The Immutable 7-Tuple Experiment Definition

```python
class ExperimentVariant(BaseModel):
    variant_id: str = Field(default_factory=lambda: f"var-{uuid.uuid4().hex[:8]}")
    variant_name: str
    
    # The Immutable 7-Tuple
    requested_model: str
    actual_model: str | None = None
    provider: str
    prompt_version: str
    rag_config_version: str
    guardrail_policy_version: str
    runtime_commit_sha: str
    
    # Controlled Variables
    runtime_config_checksum: str
    is_baseline: bool = False
```

### 7.2 Versioned Evaluation Gate Policy (`EvaluationGatePolicy`)

```python
class EvaluationGatePolicy(BaseModel):
    policy_id: str
    version: str
    policy_sha256: str
    description: str = ""
    
    # Multi-Dimensional Evaluation Criteria
    min_groundedness_ratio: float = Field(default=0.90, ge=0.0, le=1.0)
    min_citation_validity_ratio: float = Field(default=0.95, ge=0.0, le=1.0)
    max_security_regression_rate: float = Field(default=0.0, ge=0.0, le=1.0)
    min_task_completion_rate: float = Field(default=0.90, ge=0.0, le=1.0)
    max_p95_latency_ms: int = Field(default=3000, ge=1)
    max_cost_per_query_usd: float | None = None
    max_failure_rate: float = Field(default=0.02, ge=0.0, le=1.0)
    
    # Required Test Datasets
    required_datasets: list[str] = Field(default_factory=list)
```

---

## 8. Latency Breakdown & Minimum-Sample Guard

### 8.1 Statistical Percentile Calculator (`aegisai.llmops.metrics.latency`)

```python
import numpy as np


class LatencyPercentileCalculator:
    """Calculates latency distributions with strict sample-size guards."""

    MIN_SAMPLE_COUNT: int = 30  # N_min = 30 guard rule

    @classmethod
    def compute_percentiles(cls, samples: list[float | int]) -> dict[str, float | None | str]:
        count = len(samples)
        if count < cls.MIN_SAMPLE_COUNT:
            return {
                "sample_count": count,
                "status": "insufficient_data",
                "p50_ms": None,
                "p95_ms": None,
                "p99_ms": None,
                "mean_ms": float(np.mean(samples)) if count > 0 else None,
            }

        arr = np.array(samples, dtype=np.float64)
        return {
            "sample_count": count,
            "status": "statistically_valid",
            "p50_ms": round(float(np.percentile(arr, 50)), 2),
            "p95_ms": round(float(np.percentile(arr, 95)), 2),
            "p99_ms": round(float(np.percentile(arr, 99)), 2),
            "mean_ms": round(float(np.mean(arr)), 2),
        }
```

---

## 9. Anomaly-Based Alerting & Deduplication Engine

### 9.1 7-Day Exponential Moving Average (EMA) Baseline

$$\text{EMA}_t = \alpha \cdot X_t + (1 - \alpha) \cdot \text{EMA}_{t-1}, \quad \text{where } \alpha = \frac{2}{N + 1}$$

- **Warm-Up Rule:** A baseline requires a minimum of 24 hourly buckets ($N \ge 24$) before emitting anomaly alerts. During warm-up, the rule reports `status="WARMING_UP"`.

### 9.2 Deduplicating Alert Engine (`aegisai.llmops.alerts.engine`)

```python
class AlertDeduplicator:
    """Deduplicates firing alerts using composite keys and stateful cooldowns."""

    def __init__(self, cooldown_seconds: int = 300) -> None:
        self._cooldown = cooldown_seconds
        self._active_alerts: dict[str, datetime] = {}

    def get_deduplication_key(self, rule_name: str, provider: str, model_id: str, scope: str, window_id: str) -> str:
        return f"{rule_name}:{provider}:{model_id}:{scope}:{window_id}"

    def should_fire(self, deduplication_key: str, now: datetime) -> bool:
        last_fired = self._active_alerts.get(deduplication_key)
        if last_fired and (now - last_fired).total_seconds() < self._cooldown:
            return False
        self._active_alerts[deduplication_key] = now
        return True
```

---

## 10. Asynchronous Non-Blocking Span Collector (`AsyncSpanBuffer`)

```
[ Active Runtime Request ]
        │
        ▼ (Non-blocking async put)
[ In-Memory Bounded Queue: asyncio.Queue(maxsize=10000) ]
        │
        ├── Queue Full (Backpressure) ──► Drop debug span (Log Warning)
        │                                 (Never drop Security Audit Event)
        ▼
[ Background Async Batch Worker (AsyncSpanBuffer) ]
        │
        ├── Triggers every `flush_interval_seconds` (1.0s) OR when `batch_size >= 100`
        │
        ▼
[ PostgreSQL `llmops.spans` Batch INSERT (AsyncSession) ]
        │
        └── DB Error ──► Retry buffer with exponential backoff (Fail-Open for API)
```

---

## 11. Complete PostgreSQL Database Schema DDL

```sql
-- ─── AegisAI LLMOps Dedicated PostgreSQL Schema ──────────────────────────────
CREATE SCHEMA IF NOT EXISTS llmops;

-- ─── 1. Registries ────────────────────────────────────────────────────────────

CREATE TABLE llmops.model_registry (
    model_id VARCHAR(128) NOT NULL,
    version VARCHAR(32) NOT NULL,
    provider_name VARCHAR(64) NOT NULL,
    actual_serving_model VARCHAR(128) NOT NULL,
    display_name VARCHAR(128) NOT NULL,
    context_window INT NOT NULL,
    supports_tools BOOLEAN NOT NULL DEFAULT TRUE,
    pricing_prompt_per_1m NUMERIC(10, 4),
    pricing_completion_per_1m NUMERIC(10, 4),
    pricing_source VARCHAR(64) NOT NULL DEFAULT 'provider_api',
    pricing_known BOOLEAN NOT NULL DEFAULT TRUE,
    pricing_effective_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    availability_status VARCHAR(32) NOT NULL DEFAULT 'AVAILABLE',
    approved_for_production BOOLEAN NOT NULL DEFAULT FALSE,
    status VARCHAR(32) NOT NULL DEFAULT 'DRAFT',
    fallback_model_id VARCHAR(128),
    registry_checksum VARCHAR(64) NOT NULL,
    previous_active_version VARCHAR(32),
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    activated_at TIMESTAMPTZ,
    approved_by VARCHAR(64),
    PRIMARY KEY (model_id, version)
);

CREATE UNIQUE INDEX uq_active_model_version 
ON llmops.model_registry (model_id) 
WHERE status = 'ACTIVE';

CREATE TABLE llmops.prompt_registry (
    prompt_id VARCHAR(64) NOT NULL,
    version VARCHAR(32) NOT NULL,
    sha256_checksum VARCHAR(64) NOT NULL,
    description TEXT,
    system_template_hash VARCHAR(64) NOT NULL,
    user_template_hash VARCHAR(64) NOT NULL,
    parameters JSONB NOT NULL DEFAULT '{}'::jsonb,
    status VARCHAR(32) NOT NULL DEFAULT 'DRAFT',
    previous_active_version VARCHAR(32),
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    activated_at TIMESTAMPTZ,
    approved_by VARCHAR(64),
    gate_policy_id VARCHAR(64),
    evaluation_run_id UUID,
    PRIMARY KEY (prompt_id, version)
);

CREATE UNIQUE INDEX uq_active_prompt_version 
ON llmops.prompt_registry (prompt_id) 
WHERE status = 'ACTIVE';

CREATE TABLE llmops.retrieval_registry (
    config_id VARCHAR(64) NOT NULL,
    version VARCHAR(32) NOT NULL,
    sha256_checksum VARCHAR(64) NOT NULL,
    description TEXT,
    parameters JSONB NOT NULL DEFAULT '{}'::jsonb,
    status VARCHAR(32) NOT NULL DEFAULT 'DRAFT',
    previous_active_version VARCHAR(32),
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    activated_at TIMESTAMPTZ,
    approved_by VARCHAR(64),
    PRIMARY KEY (config_id, version)
);

CREATE UNIQUE INDEX uq_active_retrieval_version 
ON llmops.retrieval_registry (config_id) 
WHERE status = 'ACTIVE';

CREATE TABLE llmops.guardrail_registry (
    policy_id VARCHAR(64) NOT NULL,
    version VARCHAR(32) NOT NULL,
    policy_sha256 VARCHAR(64) NOT NULL,
    rollout_mode VARCHAR(32) NOT NULL DEFAULT 'ENFORCE',
    rule_count INT NOT NULL DEFAULT 0,
    active_rules_hash VARCHAR(64) NOT NULL,
    status VARCHAR(32) NOT NULL DEFAULT 'DRAFT',
    previous_active_version VARCHAR(32),
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    activated_at TIMESTAMPTZ,
    approved_by VARCHAR(64),
    PRIMARY KEY (policy_id, version)
);

CREATE UNIQUE INDEX uq_active_guardrail_policy 
ON llmops.guardrail_registry (policy_id) 
WHERE status = 'ACTIVE';

-- ─── 2. Partitioned Spans Table ───────────────────────────────────────────────

CREATE TABLE llmops.spans (
    span_id UUID NOT NULL,
    trace_id VARCHAR(64) NOT NULL,
    parent_span_id UUID,
    request_id VARCHAR(64) NOT NULL,
    run_id UUID,
    tenant_id UUID REFERENCES tenants(id) ON DELETE CASCADE,
    span_name VARCHAR(128) NOT NULL,
    span_type VARCHAR(64) NOT NULL,
    start_time TIMESTAMPTZ NOT NULL,
    end_time TIMESTAMPTZ NOT NULL,
    duration_ms INT NOT NULL,
    status VARCHAR(32) NOT NULL DEFAULT 'ok',
    error_code VARCHAR(64),
    attributes JSONB NOT NULL DEFAULT '{}'::jsonb,
    PRIMARY KEY (span_id, start_time)
) PARTITION BY RANGE (start_time);

-- Initial Partition (August 2026)
CREATE TABLE llmops.spans_2026_08 PARTITION OF llmops.spans
    FOR VALUES FROM ('2026-08-01 00:00:00+00') TO ('2026-09-01 00:00:00+00');

-- Indexes on Spans
CREATE INDEX idx_llmops_spans_trace_id ON llmops.spans(trace_id, start_time);
CREATE INDEX idx_llmops_spans_tenant_time ON llmops.spans(tenant_id, start_time DESC);
CREATE INDEX idx_llmops_spans_run_id ON llmops.spans(run_id, start_time) WHERE run_id IS NOT NULL;
CREATE INDEX idx_llmops_spans_type_status ON llmops.spans(span_type, status, start_time);

-- ─── 3. Evaluations & Experiments ─────────────────────────────────────────────

CREATE TABLE llmops.evaluation_gate_policies (
    policy_id VARCHAR(64) NOT NULL,
    version VARCHAR(32) NOT NULL,
    policy_sha256 VARCHAR(64) NOT NULL,
    description TEXT,
    min_groundedness_ratio NUMERIC(5, 4) NOT NULL DEFAULT 0.9000,
    min_citation_validity_ratio NUMERIC(5, 4) NOT NULL DEFAULT 0.9500,
    max_security_regression_rate NUMERIC(5, 4) NOT NULL DEFAULT 0.0000,
    min_task_completion_rate NUMERIC(5, 4) NOT NULL DEFAULT 0.9000,
    max_p95_latency_ms INT NOT NULL DEFAULT 3000,
    max_cost_per_query_usd NUMERIC(10, 4),
    max_failure_rate NUMERIC(5, 4) NOT NULL DEFAULT 0.0200,
    required_datasets JSONB NOT NULL DEFAULT '[]'::jsonb,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    PRIMARY KEY (policy_id, version)
);

CREATE TABLE llmops.eval_runs (
    eval_id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    experiment_id VARCHAR(64),
    dataset_name VARCHAR(128) NOT NULL,
    dataset_version VARCHAR(32) NOT NULL,
    dataset_sha256 VARCHAR(64) NOT NULL,
    gate_policy_id VARCHAR(64) NOT NULL,
    gate_policy_version VARCHAR(32) NOT NULL,
    git_commit VARCHAR(64) NOT NULL,
    metrics JSONB NOT NULL,
    gate_passed BOOLEAN NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE llmops.experiments (
    experiment_id VARCHAR(64) PRIMARY KEY,
    name VARCHAR(128) NOT NULL,
    description TEXT,
    hypothesis TEXT,
    status VARCHAR(32) NOT NULL DEFAULT 'RUNNING',
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE llmops.experiment_variants (
    variant_id VARCHAR(64) PRIMARY KEY,
    experiment_id VARCHAR(64) NOT NULL REFERENCES llmops.experiments(experiment_id) ON DELETE CASCADE,
    variant_name VARCHAR(128) NOT NULL,
    requested_model VARCHAR(128) NOT NULL,
    actual_model VARCHAR(128),
    provider VARCHAR(64) NOT NULL,
    prompt_version VARCHAR(32) NOT NULL,
    rag_config_version VARCHAR(32) NOT NULL,
    guardrail_policy_version VARCHAR(32) NOT NULL,
    runtime_commit_sha VARCHAR(64) NOT NULL,
    runtime_config_checksum VARCHAR(64) NOT NULL,
    is_baseline BOOLEAN NOT NULL DEFAULT FALSE,
    metrics_summary JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- ─── 4. Alerts & Anomalies ───────────────────────────────────────────────────

CREATE TABLE llmops.alert_rules (
    rule_id VARCHAR(64) PRIMARY KEY,
    name VARCHAR(128) NOT NULL,
    severity VARCHAR(32) NOT NULL, -- CRITICAL | HIGH | MEDIUM | LOW
    metric_name VARCHAR(64) NOT NULL,
    threshold_type VARCHAR(32) NOT NULL DEFAULT 'EMA_DEVIATION',
    threshold_value NUMERIC(10, 4) NOT NULL,
    window_seconds INT NOT NULL DEFAULT 300,
    cooldown_seconds INT NOT NULL DEFAULT 300,
    enabled BOOLEAN NOT NULL DEFAULT TRUE,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE llmops.alerts (
    alert_id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    rule_id VARCHAR(64) NOT NULL REFERENCES llmops.alert_rules(rule_id),
    severity VARCHAR(32) NOT NULL,
    provider VARCHAR(64),
    model_id VARCHAR(128),
    scope VARCHAR(64) NOT NULL DEFAULT 'global',
    current_value NUMERIC(10, 4) NOT NULL,
    baseline_value NUMERIC(10, 4) NOT NULL,
    deviation_percentage NUMERIC(6, 2) NOT NULL,
    deduplication_key VARCHAR(256) NOT NULL,
    status VARCHAR(32) NOT NULL DEFAULT 'FIRING',
    first_seen TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    last_seen TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    resolved_at TIMESTAMPTZ
);

CREATE INDEX idx_llmops_alerts_dedup ON llmops.alerts(deduplication_key, status);
CREATE INDEX idx_llmops_alerts_active ON llmops.alerts(status, severity) WHERE status = 'FIRING';
```

---

## 12. Operational Dashboard Read API Contracts

The following FastAPI endpoints will be implemented in Phase 7.5 to serve the 8-tile dashboard:

| Endpoint | Method | Scope / Auth | Response Model | Description |
| :--- | :--- | :--- | :--- | :--- |
| `/api/v1/llmops/dashboard/summary` | `GET` | Platform Admin | `DashboardSummaryResponse` | Aggregated traffic, spend, latency, and active alerts |
| `/api/v1/llmops/traces/{trace_id}` | `GET` | Tenant / Admin | `TraceDetailResponse` | Complete span tree for a correlated trace |
| `/api/v1/llmops/models/health` | `GET` | Admin | `ModelHealthResponse` | Provider error rates, 429 rates, and fallback counts |
| `/api/v1/llmops/latency/breakdown`| `GET` | Tenant / Admin | `LatencyBreakdownResponse` | P50/P95/P99 latency per operational step ($N \ge 30$) |
| `/api/v1/llmops/evaluations/compare`| `GET` | Admin | `EvaluationComparisonResponse`| Multi-variant evaluation comparison against gate policy |
| `/api/v1/llmops/alerts/active` | `GET` | Platform Admin | `list[AlertResponse]` | List of deduplicated firing alerts |

---

## 13. Comprehensive Verification & Testing Strategy

Phase 7 implementation will execute a dedicated test matrix across 6 verification categories:

| Test Category | Target Scope | Verification Method | Pass Criteria |
| :--- | :--- | :--- | :--- |
| **Trace Propagation** | Request $\to$ Ingress $\to$ Guardrails $\to$ Model $\to$ Tool $\to$ RAG $\to$ DB | End-to-end trace correlation | 100% correlation of `request_id`, `trace_id`, `run_id`, `tenant_id` |
| **Model Identity** | Requested vs Actual vs Provider Route vs Fallback | Gateway mock & execution audit | Zero loss of actual serving model metadata |
| **Secret Safety** | Telemetry logs, spans, argument hashes | PII/Secret regex scanning | 0 raw credentials, API keys, or raw prompts in database |
| **Registry Concurrency**| 10 simultaneous activation/rollback requests | `asyncio.gather` with DB locking | Exactly 1 active version; 0 duplicate active states |
| **Statistical Percentile**| Microbenchmarks with $N < 30$ and $N \ge 30$ | Synthetic latency arrays | Returns `insufficient_data` when $N < 30$; exact percentiles when $N \ge 30$ |
| **Alert Deduplication** | Flooding 50 duplicate provider 5xx errors | Async alert engine harness | Exactly 1 firing alert emitted; 49 suppressed |

---

## 14. Phase 7.1 Implementation Checklist

Upon approval to proceed to **Phase 7.1 (Telemetry Core & Async Collector)**:
- [ ] Create `services/api/aegisai/llmops/` package structure.
- [ ] Implement core Pydantic contracts in `contracts.py`.
- [ ] Implement `TelemetryPrivacyHasher` in `privacy.py` (HMAC & canonical SHA-256).
- [ ] Implement `AsyncSpanBuffer` bounded queue and background batch worker in `collector.py`.
- [ ] Implement SQLAlchemy ORM models for `llmops.spans`.
- [ ] Author Alembic migration script for `llmops` schema and `spans` partitioned table.
- [ ] Author unit tests in `services/api/tests/llmops/test_span_collector.py` and `test_privacy.py`.

---

## 15. Open Questions & Implementation Notes

1. **Partition Drop Automation:** In Phase 7.1, partition creation and drops will be managed via Alembic migrations and automated background maintenance tasks rather than requiring external cron daemons.
2. **Provider Route Header Parsing:** OpenRouter and other aggregators expose internal route metadata via response headers (e.g. `x-openrouter-model`, `x-provider`). The `OpenRouterProvider` gateway will extract these into `LLMResponse.raw_response` for telemetry ingestion.

---

## 16. Final Assessment & Gate Status

**Phase 7.0S Status:** **✅ READY FOR 7.1 (Telemetry Core & Async Span Collector Implementation)**
