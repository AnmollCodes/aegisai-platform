# AegisAI Phase 7.0: LLMOps & Observability High-Level Design (HLD)

**Document Version:** `2.0.0` (Revised post-Phase 7.0R Architecture Challenge)  
**Status:** `APPROVED & BASELINED FOR PHASE 7.0S LLD`  
**Authors:** AegisAI Core Architecture & Platform Engineering Team  
**Date:** August 26, 2026  
**System Target Baseline:** AegisAI v0.1.0-beta.1 (Post-Guardrails v1 Sign-Off)  
**Deliverable Path:** `docs/llmops_hld.md`  

---

## 1. Executive Summary & Problem Statement

With the completion and sign-off of the **AegisAI Guardrails Framework v1.0** (Phases 6.1–6.8) and foundational systems (Authentication, RAG, pgvector, BGE embeddings, Cross-Encoder reranking, Agent Runtime, and Tool Governance), AegisAI possesses robust, secure, and multi-tenant AI capabilities.

However, operating production LLM applications introduces unique operational and governance challenges:
1. **Model Identity & Upstream Provider Routing Drift:** External LLM aggregators and providers (e.g., OpenRouter) route requests dynamically. The requested model identifier, provider-routed model ID, and actual executing model may diverge.
2. **Configuration Drift & Reproducibility:** Prompt templates, retrieval hyperparameters, and guardrail policies evolve independently. Without a unified operational registry, it is impossible to determine precisely which prompt version, retrieval config, and guardrail policy produced a specific customer response or benchmark score.
3. **Cost, Latency, and Reliability Blind Spots:** AI workflows traverse complex multi-step graphs (Ingress → InputGuard → Agent reasoning → Tool execution → RAG vector search → Cross-Encoder reranking → RetrievalGuard → Model continuation → OutputGuard → Persistence). Pinpointing the exact latency bottleneck, token consumption, and financial cost across each step requires structured distributed tracing.
4. **Safety & Privacy in Telemetry:** Traditional APM and logging solutions blindly capture request/response payloads, creating severe data leakage risks for customer prompts, PII, proprietary documents, and API keys.
5. **Rigid Governance vs Dynamic Trade-Offs:** Hardcoding rigid promotion thresholds (e.g. fixed groundedness percentages) prevents intelligent trade-off optimization between cost, latency, task completion, and precision.

**Phase 7.0 defines the High-Level Design (HLD) for the AegisAI LLMOps & Observability subsystem.** It establishes an enterprise-grade, secret-safe operational layer built natively on top of AegisAI's existing telemetry and PostgreSQL foundation without introducing premature external distributed infrastructure.

---

## 2. Core Architecture & System Context

```
                                  AegisAI Runtime
                                         │
                 ┌───────────────────────┼───────────────────────┐
                 ▼                       ▼                       ▼
           Agent Engine             RAG Subsystem           Model Gateway
                 │                       │                       │
                 └───────────────────────┼───────────────────────┘
                                         ▼
                             Unified Telemetry Layer
                                         │
                 ┌───────────────────────┼───────────────────────┐
                 ▼                       ▼                       ▼
            Span Traces             Typed Metrics          Audit Events
                 │                       │                       │
                 └───────────────────────┼───────────────────────┘
                                         ▼
                             LLMOps PostgreSQL Layer
                                 (`llmops` Schema)
                                         │
       ┌─────────────────┬───────────────┴───────────────┬─────────────────┐
       ▼                 ▼                               ▼                 ▼
Configuration     Experimentation &                Reliability &       Cost & Latency
  Registries        Evaluations                     Monitoring           Analytics
(Model, Prompt,  (Datasets, Runs,                (SLOs, Alerts,       (Unit Costs,
 RAG, Policy)     Candidate Evals)                Provider Health)     Step Latency)
       │                 │                               │                 │
       └─────────────────┴───────────────┬───────────────┴─────────────────┘
                                         ▼
                           LLMOps Operational Services
                                         │
                 ┌───────────────────────┼───────────────────────┐
                 ▼                       ▼                       ▼
       Operational Dashboard         Alerting Engine      Promotion & Rollback
        (FastAPI Read API)        (Deduplicated Signals)   (Versioned Gate Policy)
```

---

## 3. Strict Architectural Separation of Concerns

To prevent architectural bloat and maintain clear subsystem boundaries, LLMOps operates strictly as an **observability, cataloging, and release-governance layer**. It does not duplicate or encroach upon runtime execution or enforcement subsystems:

| Subsystem | Sole Runtime Ownership Responsibility | Strictly Prohibited Responsibilities |
| :--- | :--- | :--- |
| **Authentication** | Cryptographic identity verification & claim decoding (`AuthenticatedIdentity`) | Policy decisions, authorization, rate limiting |
| **Guardrails** | Security policy evaluation (`ALLOW`, `FLAG`, `SANITIZE`, `BLOCK`) | Resource budgeting, tool execution, grounding calculation |
| **ToolAuthorizer** | Role-based capability checks (RBAC) | Input injection detection, argument transformation |
| **AgentLimitsEngine** | **ENFORCES** resource budgets (tokens, steps, characters, time) | Content inspection, prompt injection classification |
| **ToolExecutor** | Governed tool dispatch & execution isolation | Policy gating, role evaluation |
| **CitationVerifier** | Text grounding and citation index validation | Blocking prompt injection, redacting secrets |
| **ModelGateway** | **EXECUTES** upstream provider calls, fallbacks, and retries | Release approval, telemetry aggregation |
| **Persistence** | Audit history storage with sanitized hashes (`PostgresAgentRunRecorder`) | Real-time policy enforcement |
| **LLMOps** | **OBSERVES, RECORDS, CATALOGS & GOVERNS CONFIGURATIONS** | Active execution, per-request budget enforcement, request blocking |

---

## 4. Platform Telemetry Inventory

AegisAI already generates structured telemetry across its core modules. The LLMOps subsystem ingests and unifies these existing structures without duplicating metric calculations:

| Subsystem | Existing Source Module | Telemetry Elements & Artifacts | Target LLMOps Schema Entity |
| :--- | :--- | :--- | :--- |
| **Ingress / HTTP** | `aegisai.database.models.RequestTrace` | `request_id`, `trace_id`, `tenant_id`, `user_id`, `http_method`, `path`, `status_code`, `duration_ms`, `error_type` | `llmops.spans` (Ingress root span) |
| **Model Gateway** | `aegisai.models.types.LLMResponse`, `UsageMetadata`, `CostEstimate` | `model`, `actual_model`, `provider`, `prompt_tokens`, `completion_tokens`, `total_tokens`, `cost_usd`, `pricing_available`, `latency_ms`, `finish_reason`, `fallback_used` | `llmops.model_invocations`, `llmops.cost_records` |
| **Agent Engine** | `aegisai.database.models.AgentRun`, `AgentStep` | `run_id`, `tenant_id`, `user_id`, `status`, `termination_reason`, `total_iterations`, `total_tool_calls`, `total_tokens`, `total_cost_usd`, `execution_time_ms` | `llmops.agent_runs`, `llmops.agent_steps` |
| **Tool Execution** | `aegisai.database.models.ToolExecution` | `tool_name`, `tool_call_id`, `arguments_hash` (16-char SHA-256 / HMAC), `status`, `latency_ms`, `is_truncated`, `error_message` | `llmops.tool_spans` |
| **RAG Retrieval** | `aegisai.rag.types.RAGResponse`, `ScoredChunk` | `retrieval_mode`, `retrieved_count`, `vector_score`, `rrf_score`, `rerank_score`, `final_score`, `latency_ms`, `mean_overlap`, `grounding_status` | `llmops.retrieval_spans` |
| **Guardrails** | `aegisai.guardrails.decisions.BoundaryDecisionResult` | `boundary_name`, `final_decision`, `highest_severity`, `total_latency_ms`, `is_blocked`, `block_reason`, `rule_ids` | `llmops.guardrail_events` |
| **Evaluations** | `aegisai.guardrails.eval.runner`, `aegisai.rag.eval.runner` | `eval_id`, `dataset_name`, `dataset_version`, `dataset_sha256`, `precision`, `recall`, `f1`, `mean_reciprocal_rank`, `ndcg` | `llmops.eval_runs`, `llmops.eval_metrics` |

---

## 5. Model Identity, Routing & Execution Reproducibility

To prevent configuration drift and support rigorous post-mortem reproducibility, every model interaction records five distinct model identity dimensions:

| Field | Definition | Example Value |
| :--- | :--- | :--- |
| **`requested_model`** | The logical model identifier requested by the client or configured in settings | `meta-llama/llama-3.1-8b-instruct:free` |
| **`actual_model`** | The concrete model identifier returned by the provider that actually performed inference | `meta-llama/llama-3.1-8b-instruct` |
| **`provider`** | The upstream LLM provider or aggregator | `openrouter` |
| **`provider_route`** | The specific internal provider cluster or backend endpoint serving the generation | `cloudflare-ai-gateway` |
| **`fallback_used`** | Boolean indicating if the primary model failed and fallback was triggered | `True` / `False` |

### Production Call Reproducibility Tuple

Every production model execution is strictly reproducible against an immutable 8-element metadata tuple:
$$\text{Reproducibility Tuple} = \langle M_{\text{reg\_ver}}, P_{\text{name}}, M_{\text{actual}}, T_{\text{prompt\_ver}}, R_{\text{rag\_ver}}, G_{\text{policy\_ver}}, C_{\text{git\_sha}}, K_{\text{runtime\_cfg}} \rangle$$

---

## 6. Telemetry Privacy & Cryptographic Hashing Strategy

AegisAI enforces a **secret-safe telemetry standard by default**. Data is transformed at the boundary to prevent persistent storage of sensitive payloads while maintaining correlation capabilities:

```
[ Runtime Payload ]
        │
        ├── High-Entropy Static Configs (YAML, Prompts, Checksums) ──► Canonical SHA-256
        │
        ├── Semi-Structured User Inputs & Tool Arguments ──────────────► Keyed HMAC-SHA256 (Tenant/Platform Key)
        │
        ├── Sensitive Tokens, PII & API Keys ──────────────────────────► Masked / Redacted by DLP
        │
        └── Customer Raw Prompts & Documents ──────────────────────────► Discarded (Length & Token Counts Stored)
```

### 6.1 Cryptographic Hashing Rules

1. **Canonical SHA-256 (Unkeyed):**
   - **Scope:** Immutable configuration artifacts, prompt templates, system instructions, dataset contents, and compiled code files.
   - **Rationale:** High-entropy inputs that require deterministic global checksum verification across environments.
2. **Keyed HMAC-SHA256 (Tenant-Scoped Secret Key):**
   - **Scope:** User input parameter values, tool argument strings, query terms, and user identity tags.
   - **Rationale:** Prevents offline rainbow table, dictionary, and brute-force reconstruction of low-entropy fields (e.g. email addresses, names, small integer values) while enabling per-tenant trace correlation.
   - **Key Rotation:** HMAC keys are managed via platform secret rotation without invalidating historical trace primary keys.

---

## 7. Operational Registries & Lifecycle Governance

LLMOps introduces four deterministic, versioned configuration registries:

### 7.1 Model Registry (`llmops.model_registry`)

| Column | Type | Description |
| :--- | :--- | :--- |
| `model_id` | `VARCHAR(128) PK` | Logical model identifier (e.g. `meta-llama/llama-3.1-8b-instruct:free`) |
| `provider_name` | `VARCHAR(64)` | Upstream provider (e.g. `openrouter`) |
| `actual_serving_model` | `VARCHAR(128)` | Serving backend identifier |
| `version` | `VARCHAR(32)` | Registry entry semantic version |
| `context_window` | `INT` | Maximum supported context tokens |
| `supports_tools` | `BOOLEAN` | Function calling / tool support flag |
| `pricing_prompt_per_1m` | `NUMERIC(10, 4)` | Cost in USD per 1M prompt tokens |
| `pricing_completion_per_1m` | `NUMERIC(10, 4)` | Cost in USD per 1M completion tokens |
| `pricing_source` | `VARCHAR(64)` | Source of pricing data (`provider_api`, `manual_config`, `free_tier`) |
| `pricing_effective_at` | `TIMESTAMPTZ` | Timestamp when pricing snapshot was captured |
| `pricing_known` | `BOOLEAN` | False if upstream pricing is missing/unspecified |
| `availability_status` | `VARCHAR(32)` | `AVAILABLE`, `RATE_LIMITED_429`, `DEGRADED`, `OFFLINE` |
| `approved_for_production` | `BOOLEAN` | Production release gate flag |
| `status` | `VARCHAR(32)` | `ACTIVE`, `DEPRECATED`, `RETIRED` |
| `fallback_model_id` | `VARCHAR(128)` | Configured fallback model |
| `registry_checksum` | `VARCHAR(64)` | SHA-256 of canonical JSON metadata |

### 7.2 Prompt Registry (`llmops.prompt_registry`)

- **Primary Key:** `(prompt_id, version)`
- **Fields:** `sha256_checksum`, `description`, `system_template_hash`, `user_template_hash`, `parameters` (`temperature`, `top_p`, `max_tokens`), `status` (`DRAFT`, `EVALUATING`, `APPROVED`, `ACTIVE`, `DEPRECATED`, `RETIRED`), `created_at`, `approved_at`, `approved_by`.

### 7.3 Retrieval Config Registry (`llmops.retrieval_registry`)

- **Primary Key:** `(config_id, version)`
- **Fields:** `sha256_checksum`, `top_k`, `retrieval_mode` (`vector`, `fts`, `hybrid`), `vector_weight`, `fts_weight`, `rrf_k`, `enable_reranking`, `chunk_size`, `chunk_overlap`, `embedding_model`, `reranker_model`, `status`.

### 7.4 Guardrail Policy Registry (`llmops.guardrail_registry`)

- **Primary Key:** `(policy_id, version)`
- **Fields:** `policy_sha256`, `rollout_mode` (`OFF`, `SHADOW`, `ENFORCE`), `rule_count`, `active_rules_hash`, `precedence_ladder`, `status`.

---

## 8. Transactional Concurrency, Atomic Activation & Rollback

### 8.1 Atomic Registry Activation

To eliminate race conditions between concurrent administrative operations, entity activation enforces database-level transactional locking and PostgreSQL unique partial indexes:

```sql
-- Guarantees exactly one ACTIVE version per prompt_id
CREATE UNIQUE INDEX uq_active_prompt_version 
ON llmops.prompt_registry (prompt_id) 
WHERE status = 'ACTIVE';

-- Guarantees exactly one ACTIVE version per config_id
CREATE UNIQUE INDEX uq_active_retrieval_version 
ON llmops.retrieval_registry (config_id) 
WHERE status = 'ACTIVE';
```

### 8.2 Activation Transaction Protocol

```python
async def activate_prompt_version(session: AsyncSession, prompt_id: str, target_version: str) -> None:
    async with session.begin():
        # 1. Lock existing active row with FOR UPDATE
        current_active = await session.execute(
            select(PromptRegistry)
            .where(PromptRegistry.prompt_id == prompt_id, PromptRegistry.status == "ACTIVE")
            .with_for_update()
        )
        current = current_active.scalar_one_or_none()
        
        # 2. Lock and verify target version
        target = await session.execute(
            select(PromptRegistry)
            .where(PromptRegistry.prompt_id == prompt_id, PromptRegistry.version == target_version)
            .with_for_update()
        )
        candidate = target.scalar_one()
        if candidate.status not in ("APPROVED", "DEPRECATED"):
            raise InvalidPromotionStateError(f"Cannot activate prompt in state: {candidate.status}")
            
        # 3. Atomically transition states
        if current:
            current.status = "DEPRECATED"
            candidate.previous_active_version = current.version
            
        candidate.status = "ACTIVE"
        candidate.activated_at = datetime.now(UTC)
```

### 8.3 Atomic Rollback Semantics

Every active configuration maintains a foreign pointer to `previous_active_version`. A rollback is executed in a single atomic transaction by demoting the active version to `DEPRECATED` and restoring `previous_active_version` to `ACTIVE`.

---

## 9. Immutable Experimentation & Evaluation Framework

### 9.1 The Immutable 7-Tuple Experiment Contract

An experiment represents a controlled comparison between one or more baseline and candidate variants. Every experiment run binds to an immutable 7-tuple:

```
[ Experiment Run: EXP-RAG-2026-08 ]
   │
   ├── [ Controlled Variables ] (Held Constant)
   │    ├── Retrieval: config_v1 (1.0.0) [bge-reranker-v2-m3]
   │    ├── Guardrails: prod_default (1.0.0) [ENFORCE]
   │    ├── Dataset: rag_eval_bench_v1 (SHA-256: 4b68c...)
   │    └── Runtime Commit: 03d13b3
   │
   ├── [ Changed Variable ] (Candidate Variation)
   │    ├── Variant A (Baseline): meta-llama/llama-3.1-8b-instruct:free
   │    └── Variant B (Candidate): meta-llama/llama-3.1-70b-instruct
   │
   └── [ Observed Metric Variables ]
        ├── Groundedness Ratio
        ├── Citation Validity
        ├── P95 Latency (ms)
        ├── Total Token Cost ($)
        └── Task Failure Rate (%)
```

### 9.2 Versioned Evaluation Gate Policies (`EvaluationGatePolicy`)

Promotion decisions are governed by explicit, versioned gate policies rather than hardcoded platform numbers:

```python
class EvaluationGatePolicy(BaseModel):
    policy_id: str
    version: str
    policy_sha256: str
    description: str = ""
    # Quality Gates
    min_groundedness_ratio: float = Field(ge=0.0, le=1.0)
    min_citation_validity_ratio: float = Field(ge=0.0, le=1.0)
    max_security_regression_rate: float = Field(ge=0.0, le=1.0)
    min_task_completion_rate: float = Field(ge=0.0, le=1.0)
    # Performance & Cost Gates
    max_p95_latency_ms: int = Field(ge=1)
    max_cost_per_query_usd: float | None = None
    max_failure_rate: float = Field(ge=0.0, le=1.0)
    # Required Verification Suites
    required_datasets: list[str] = Field(default_factory=list)
```

Every promotion record stores: `gate_policy_id`, `gate_policy_version`, and `gate_policy_checksum`.

---

## 10. Multi-Dimensional Quality & Comparison Model

AegisAI explicitly avoids collapsing model evaluation into a single unweighted composite score. Quality is measured and compared across 8 orthogonal dimensions:

```
                      [ Groundedness Ratio ]
                                │
   [ Security Regressions ] ────┼──── [ Citation Validity ]
                                │
     [ Task Completion ]   ─────┼─────   [ Tool Success Rate ]
                                │
        [ P95 Latency ]    ─────┼─────    [ Token Cost USD ]
                                │
                      [ Failure / 429 Rate ]
```

---

## 11. Cost Accounting & Latency Modeling

### 11.1 Multi-Tier Financial Cost Accounting

```python
class CostRecord(BaseModel):
    request_id: str
    trace_id: str
    model_id: str
    provider: str
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    unit_price_prompt_1m: float | None = None
    unit_price_completion_1m: float | None = None
    total_cost_usd: float | None = None
    pricing_available: bool = True
    is_estimated: bool = True
    pricing_snapshot_timestamp: datetime
```

- **Unknown Pricing Semantics:** If an upstream model's pricing is unknown or unpublished, `pricing_available = False` and `total_cost_usd = None`. Unknown pricing is **never recorded as $0.00**.

### 11.2 Granular Latency Breakdown & Minimum-Sample Guard

$$\text{Total Duration} = t_{\text{ingress}} + t_{\text{guardrails}} + t_{\text{embedding}} + t_{\text{retrieval}} + t_{\text{reranking}} + t_{\text{tool}} + t_{\text{llm}} + t_{\text{persistence}}$$

- **Statistical Guard ($N_{\text{min}} = 30$):** Percentiles ($p_{50}, p_{95}, p_{99}$) are only computed for time buckets with at least 30 observations. Buckets with $N < 30$ emit `status="insufficient_data"` to prevent noisy, misleading outliers from distorting dashboards and SLOs.

---

## 12. Reliability Monitoring & Anomaly Alerting

### 12.1 Dynamic Baseline Anomaly Alerting

Alerts utilize rolling exponential moving averages (7-day window) combined with composite deduplication keys:

```python
class LLMOpsAlert(BaseModel):
    alert_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    severity: Literal["CRITICAL", "HIGH", "MEDIUM", "LOW"]
    rule_name: str
    provider: str | None = None
    model_id: str | None = None
    current_value: float
    baseline_value: float
    deviation_percentage: float
    deduplication_key: str  # Composite: f"{rule_name}:{provider}:{model_id}:{scope}:{window_id}"
    first_seen: datetime
    last_seen: datetime
    cooldown_seconds: int = 300
    status: Literal["FIRING", "RESOLVED", "SUPPRESSED"]
```

### 12.2 Alert Categories

1. **`PROVIDER_OUTAGE` (`CRITICAL`):** 3 consecutive 5xx or connection timeouts from upstream provider.
2. **`PROVIDER_429_SURGE` (`HIGH`):** Rate limit errors exceed 10% of calls in 5-minute rolling window.
3. **`LATENCY_ANOMALY` (`MEDIUM`):** $p_{95}$ latency exceeds $2.5\times$ rolling baseline.
4. **`SECURITY_SURGE` (`HIGH`):** Guardrail block rate increases $> 5\times$ baseline (potential adversarial attack).
5. **`EVAL_REGRESSION` (`HIGH`):** Candidate evaluation breaches approved `EvaluationGatePolicy`.

---

## 13. Multi-Tenant Analytics Security & Visibility Model

To ensure LLMOps never becomes a side-channel information leak across tenants:

```
┌─────────────────────────┬────────────────────────────────────────────────────────┐
│ Role Scope              │ Accessible Observability Data                          │
├─────────────────────────┼────────────────────────────────────────────────────────┤
│ **Tenant User**         │ Only own `user_id` execution runs, step traces, tokens │
│ **Tenant Administrator**│ Tenant-scoped runs, total spend, errors (`tenant_id`)  │
│ **Platform Admin**      │ Global system health, provider latencies (Anonymized)  │
└─────────────────────────┴────────────────────────────────────────────────────────┘
```

- **Tenant Isolation Enforcement:** All analytical queries for tenant dashboards enforce SQL parameterization (`WHERE tenant_id = :tenant_id`). Global platform metrics strip customer identifiers and apply $k$-anonymity ($k \ge 5$).

---

## 14. PostgreSQL Scale Architecture & Evidence-Based Escape Hatch

LLMOps uses PostgreSQL natively for Beta scale with a defined scale ladder:

```
[ Tier 1: Beta Baseline ] (< 500 RPS)
  └── Single PostgreSQL 16 instance + `llmops` schema + B-Tree indexes
        │
        ▼ (Storage > 50 GB or Writes > 200/sec)
[ Tier 2: Partitioned PostgreSQL ]
  └── Range partitioning on `llmops.spans` by (month, day) + Async batch buffer
        │
        ▼ (Sustained Writes > 1,000/sec or Query Latency on Rollups > 500ms)
[ Tier 3: High Scale Escape Hatch ]
  └── Raw spans offloaded to Columnar Telemetry Store (ClickHouse / TimescaleDB)
      (Registries, Evaluations, and Gate Policies remain in PostgreSQL)
```

---

## 15. Configurable Data Retention & Pruning

| Telemetry Tier | Default Retention | Pruning Mechanism | Rationale |
| :--- | :--- | :--- | :--- |
| **High-Volume Spans** | 14–30 Days (Configurable) | Automated partition drop ($O(1)$ DDL) | Fast operational troubleshooting without disk bloat |
| **Aggregated Metrics** | 180 Days (Configurable) | Scheduled rollup batch purge | Trend analysis and cost capacity planning |
| **Security Audit Logs** | 365 Days | Compliant archive storage | Compliance and security forensic audits |
| **Registries & Evals** | **Indefinite** | Never purged (Tombstones only) | Permanent reproducibility of historical runs |

---

## 16. Multi-Tier Telemetry Sampling Strategy

```
┌──────────────────────────────────┬───────────────────┬───────────────────────────┐
│ Telemetry Stream                 │ Sampling Rate     │ Strategy Rationale        │
├──────────────────────────────────┼───────────────────┼───────────────────────────┤
│ **Security Policy Events**       │ **100% (Never)**  │ Mandatory security audit  │
│ **Agent Run Audit Records**      │ **100% (Never)**  │ Financial and task audit  │
│ **Failed / Errored Spans**       │ **100% (Never)**  │ Debugging root causes     │
│ **Successful Normal Spans**      │ Tail-Sampled (10%)│ Volume & storage control  │
└──────────────────────────────────┴───────────────────┴───────────────────────────┘
```

---

## 17. Operational Dashboard MVP (8 Core Tiles)

```
┌──────────────────────────────────┬──────────────────────────────────┐
│ Tile 1: System Health & Traffic  │ Tile 2: Latency Breakdown        │
│ - Requests / Second (RPM)        │ - P50, P95, P99 (Min-Sample Guard)│
│ - Active Tenants & Run Volume    │ - Subsystem Duration Stacked Bar │
├──────────────────────────────────┼──────────────────────────────────┤
│ Tile 3: Model & Provider Status  │ Tile 4: Guardrail Security Events│
│ - Requested vs Actual Models     │ - Block Rate vs Allow Rate       │
│ - 429 Rate & Fallback Triggers   │ - Top Triggered Guardrail Rules  │
├──────────────────────────────────┼──────────────────────────────────┤
│ Tile 5: Cost Accounting & Spend  │ Tile 6: RAG Quality & Grounding  │
│ - Cumulative Daily / Weekly Spend│ - Citation Validity Ratio        │
│ - Token Volume by Model/Tenant   │ - Vector & Cross-Encoder Scores  │
├──────────────────────────────────┼──────────────────────────────────┤
│ Tile 7: Active Experimentation   │ Tile 8: Active Alerts & SLOs     │
│ - Running Variant Comparison     │ - Active Firing Deduplicated Alerts│
│ - Win-Rates vs Baseline          │ - 7-Day Rolling SLO Burn Rates   │
└──────────────────────────────────┴──────────────────────────────────┘
```

---

## 18. Failure Semantics & Reliability Guarantees

| Failure Mode | Policy Action | Rationale |
| :--- | :--- | :--- |
| **Span Collector / Buffer Timeout** | **Fail-Open (Log Warning)** | Observability telemetry must never block or crash core inference. |
| **Security Audit DB Write Failure** | **Fail-Closed (Retry Buffer / Reject)** | Immutable compliance audit requirement for blocked security violations. |
| **Registry Metadata Lookup Failure**| **Fail-Closed (Fallback to Pinned Local)**| Prevents unversioned or untrusted runtime configs from executing. |
| **Alert Engine Processing Error**  | **Fail-Open (Log Error)** | Alert processing errors must not impact API request processing. |

---

## 19. Comprehensive LLMOps Security Threat Model

| Threat ID | Threat Vector & Attack | Impact | Architectural Mitigation Control | Residual Risk |
| :--- | :--- | :--- | :--- | :--- |
| **TH-01** | **Trace Injection / Log Forgery:** Adversary submits crafted input to pollute telemetry fields | Distorted metrics; false alerts | Strict Pydantic parsing; string sanitization; typed span schemas | Low |
| **TH-02** | **Telemetry Secret Leakage:** Prompts containing API keys or PII serialized to telemetry | Data exposure in analytics | Ingress secret stripping; Keyed HMAC for arguments; DLP masking | Low |
| **TH-03** | **Cross-Tenant Telemetry Leak:** Tenant B observes Tenant A's usage, spend, or queries | Confidentiality breach | Parameterized SQL (`tenant_id`); Strict RBAC on API endpoints | Low |
| **TH-04** | **Model Identity Drift:** Upstream provider silently swaps model backend | Invalid benchmark conclusions | Logging `requested_model`, `actual_model`, and `provider_route` | Low |
| **TH-05** | **Unauthorized Activation:** Attacker activates unapproved prompt or model version | System compromise; degraded quality | State machine (`APPROVED` required); DB row locking; RBAC gate | Low |
| **TH-06** | **Pricing Manipulation:** Inaccurate pricing config leads to financial miscalculation | Underbilled usage | Multi-tier cost record (`pricing_known`, `pricing_snapshot_ts`) | Low |
| **TH-07** | **Rollback Abuse:** Malicious actor forces arbitrary rollback of security policy | Security degradation | Rollback restricted to `previous_active_version`; Audit logging | Low |
| **TH-08** | **Metric Poisoning:** Flooding synthetic errors to trigger false provider circuit breakers | Denial of service on provider | IP/Tenant rate limiting; Deduplicated anomaly alerting | Low |
| **TH-09** | **Offline Hash Cracking:** Attacker extracts short hashes of low-entropy arguments | PII de-anonymization | Keyed HMAC-SHA256 with rotatable server-side salt | Low |
| **TH-10** | **Unbounded Storage Growth:** Runaway telemetry volume exhausts database disk | Platform outage | Range partitioning; Configurable retention; $O(1)$ DDL drops | Low |

---

## 20. Comprehensive Verification & Testing Strategy

Phase 7 implementation will be validated by a dedicated test suite covering:
1. **Trace Correlation Tests:** Assert end-to-end propagation of `request_id`, `trace_id`, `run_id`, and `tenant_id`.
2. **Model Identity Tests:** Verify correct logging when `requested_model` differs from `actual_model` or fallback occurs.
3. **HMAC & Secret Safety Tests:** Assert zero raw secrets, passwords, or unkeyed PII in telemetry rows.
4. **Registry Concurrency Tests:** Verify atomic state transitions and zero race conditions under 10 concurrent activation requests.
5. **Evaluation Gate Policy Tests:** Assert promotion succeeds only when all `EvaluationGatePolicy` criteria pass.
6. **Percentile Guard Tests:** Assert `insufficient_data` emitted when $N < 30$.
7. **Alert Deduplication Tests:** Verify that 100 identical provider errors produce exactly 1 firing alert.
8. **Retention Pruning Tests:** Verify scheduled partition drop leaves active and registry data uncorrupted.

---

## 21. Repository Module Structure

```
services/api/aegisai/llmops/
├── __init__.py
├── contracts.py              # Pydantic schemas for spans, traces, and registries
├── collector.py              # Async non-blocking span collector & batch buffer
├── registry/
│   ├── __init__.py
│   ├── models.py             # ModelRegistry service
│   ├── prompts.py            # PromptRegistry service
│   ├── retrieval.py          # RetrievalConfigRegistry service
│   └── guardrails.py         # GuardrailPolicyRegistry service
├── cost/
│   ├── __init__.py
│   ├── calculator.py         # Multi-tier token and USD cost engine
│   └── bridge.py             # LimitsEngine integration bridge
├── metrics/
│   ├── __init__.py
│   ├── latency.py            # Latency breakdown & min-sample percentile tracker
│   └── reliability.py        # Error rate, 429, fallback, and SLO tracker
├── eval/
│   ├── __init__.py
│   ├── gates.py              # Versioned EvaluationGatePolicy engine
│   ├── tracker.py            # Experiment and evaluation run repository
│   └── comparison.py         # Multi-variant statistical comparison engine
└── alerts/
    ├── __init__.py
    ├── engine.py             # Baseline anomaly detector & deduplication engine
    └── rules.py              # Built-in alert rules and severity definitions
```

---

## 22. Explicit Non-Goals for Phase 7

- ❌ **No External Message Queues (Kafka / RabbitMQ)**
- ❌ **No Distributed Task Workers (Temporal / Celery)**
- ❌ **No Columnar Databases (ClickHouse / TimescaleDB) in initial Beta**
- ❌ **No Third-Party Telemetry SaaS Vendors (Datadog / LangSmith / W&B)**
- ❌ **No Model Fine-Tuning or Training (Phase 8)**

---

## 23. Sub-Phase Execution Roadmap (Phase 7.0 to 7.9)

```
7.0   LLMOps HLD & Architecture Requirements          ← [COMPLETED]
7.0R  Architecture Challenge & Corrections Review     ← [COMPLETED]
7.0S  Low-Level Design (LLD) & DB Schema Specs        ← [NEXT]
7.1   Telemetry Core & Async Span Collector
7.2   Registries (Model, Prompt, RAG, Guardrail)
7.3   Experimentation, Evals & Versioned Gate Policies
7.4   Cost, Latency & Reliability Analytics Engine
7.5   Operational Dashboard API Endpoints
7.6   Deduplicating Alerting Engine & SLO Tracking
7.7   Atomic Promotion & Rollback Governance Controls
7.8   Live End-to-End LLMOps Integration Suite
7.9   Final LLMOps Security & Reliability Sign-Off
```

---

## 24. Final Assessment & Gate Status

**Phase 7.0R Status:** **✅ READY FOR 7.0S (Low-Level Design & Schema Specification)**
