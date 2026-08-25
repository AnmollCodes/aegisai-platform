# AegisAI Phase 7.0: LLMOps & Observability High-Level Design (HLD)

**Document Version:** `1.0.0`  
**Status:** `DRAFT — SUBMITTED FOR 7.0R ARCHITECTURE CHALLENGE`  
**Authors:** AegisAI Core Architecture & Platform Engineering Team  
**Date:** August 26, 2026  
**System Target Baseline:** AegisAI v0.1.0-beta.1 (Post-Guardrails v1)  
**Deliverable Path:** `docs/llmops_hld.md`  

---

## 1. Executive Summary & Problem Statement

With the completion and sign-off of the **AegisAI Guardrails Framework v1.0** (Phases 6.1–6.8) and foundational systems (Authentication, RAG, pgvector, BGE embeddings, Cross-Encoder reranking, Agent Runtime, and Tool Governance), AegisAI possesses robust, secure, and multi-tenant AI capabilities.

However, operating production LLM applications introduces unique operational and governance challenges:
1. **Dynamic Provider & Model Behavior:** External LLM providers (e.g., OpenRouter, OpenAI, Anthropic) change upstream models, experience rate limits (e.g., HTTP 429 quota exhaustion), degrade latency, or suffer transient outages.
2. **Configuration Drift & Reproducibility:** Prompt templates, retrieval hyperparameters, and guardrail policies evolve independently. Without a unified operational registry, it is impossible to determine precisely which prompt version, retrieval config, and guardrail policy produced a specific customer response or benchmark score.
3. **Cost, Latency, and Reliability Blind Spots:** AI workflows traverse complex multi-step graphs (Ingress → InputGuard → Agent reasoning → Tool execution → RAG vector search → Cross-Encoder reranking → RetrievalGuard → Model continuation → OutputGuard → Persistence). Pinpointing the exact latency bottleneck, token consumption, and financial cost across each step requires structured distributed tracing.
4. **Safety & Privacy in Telemetry:** Traditional APM and logging solutions blindly capture request/response payloads, creating severe data leakage risks for customer prompts, PII, proprietary documents, and API keys.

**Phase 7.0 defines the High-Level Design (HLD) for the AegisAI LLMOps & Observability subsystem.** It establishes an enterprise-grade, secret-safe operational layer built natively on top of AegisAI's existing telemetry and PostgreSQL foundation without introducing premature external distributed infrastructure.

---

## 2. Core Architecture & System Context

The LLMOps subsystem observes, catalogs, evaluates, and governs AI execution across all runtime components without interfering with their primary execution responsibilities:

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
        (FastAPI Read API)        (Deduplicated Signals)   (Evidence-Based Gates)
```

---

## 3. Telemetry Inventory: Audit of Existing Platform Telemetry

AegisAI already generates structured telemetry across its core modules. The LLMOps subsystem ingests and unifies these existing structures without duplicating metric calculations or instrumenting redundant hooks:

| Subsystem | Existing Source Module | Telemetry Elements & Artifacts | Target LLMOps Schema Entity |
| :--- | :--- | :--- | :--- |
| **Ingress / HTTP** | `aegisai.database.models.RequestTrace` | `request_id`, `trace_id`, `tenant_id`, `user_id`, `http_method`, `path`, `status_code`, `duration_ms`, `error_type` | `llmops_traces`, `llmops_spans` (Ingress root span) |
| **Model Gateway** | `aegisai.models.types.LLMResponse`, `UsageMetadata`, `CostEstimate` | `model`, `actual_model`, `provider`, `prompt_tokens`, `completion_tokens`, `total_tokens`, `cost_usd`, `pricing_available`, `latency_ms`, `finish_reason`, `fallback_used` | `llmops_model_invocations`, `llmops_cost_records` |
| **Agent Engine** | `aegisai.database.models.AgentRun`, `AgentStep` | `run_id`, `tenant_id`, `user_id`, `status`, `termination_reason`, `total_iterations`, `total_tool_calls`, `total_tokens`, `total_cost_usd`, `execution_time_ms` | `llmops_agent_runs`, `llmops_agent_steps` |
| **Tool Execution** | `aegisai.database.models.ToolExecution` | `tool_name`, `tool_call_id`, `arguments_hash` (16-char SHA-256), `status`, `latency_ms`, `is_truncated`, `error_message` | `llmops_tool_spans` |
| **RAG Retrieval** | `aegisai.rag.types.RAGResponse`, `ScoredChunk` | `retrieval_mode`, `retrieved_count`, `vector_score`, `rrf_score`, `rerank_score`, `final_score`, `latency_ms`, `mean_overlap`, `grounding_status` | `llmops_retrieval_spans` |
| **Guardrails** | `aegisai.guardrails.decisions.BoundaryDecisionResult` | `boundary_name`, `final_decision`, `highest_severity`, `total_latency_ms`, `is_blocked`, `block_reason`, `rule_ids` | `llmops_guardrail_events` |
| **Evaluations** | `aegisai.guardrails.eval.runner`, `aegisai.rag.eval.runner` | `eval_id`, `dataset_name`, `dataset_version`, `dataset_sha256`, `precision`, `recall`, `f1`, `mean_reciprocal_rank`, `ndcg` | `llmops_eval_runs`, `llmops_eval_metrics` |

---

## 4. Unified End-to-End Trace & Span Model

### 4.1 Trace Hierarchy

An end-to-end execution generates a strictly correlated tree of spans:

```
[ Root Trace: request_id / trace_id ] (FastAPI Ingress)
   │
   ├── [ Span 1: input_guardrail_evaluation ] (InputGuard + DLP)
   │
   └── [ Span 2: agent_run_orchestration ] (run_id)
        │
        ├── [ Span 2.1: agent_step_0_planning ]
        │    │
        │    └── [ Span 2.1.1: llm_generation ] (Model: meta-llama/llama-3.1-8b-instruct:free)
        │
        ├── [ Span 2.2: tool_governance_and_execution ] (Tool: search_knowledge)
        │    │
        │    ├── [ Span 2.2.1: tool_guard_evaluation ]
        │    ├── [ Span 2.2.2: tool_authorizer_check ]
        │    └── [ Span 2.2.3: rag_subsystem_execution ]
        │         │
        │         ├── [ Span 2.2.3.1: dense_embedding ] (BAAI/bge-small-en-v1.5)
        │         ├── [ Span 2.2.3.2: pgvector_hybrid_query ] (PostgreSQL 16)
        │         ├── [ Span 2.2.3.3: cross_encoder_rerank ] (BAAI/bge-reranker-v2-m3)
        │         └── [ Span 2.2.3.4: retrieval_guard_evaluation ]
        │
        ├── [ Span 2.3: context_guard_evaluation ] (Delimiter & ChatML breakout check)
        │
        ├── [ Span 2.4: agent_step_1_synthesis ]
        │    │
        │    └── [ Span 2.4.1: llm_generation ] (Model continuation)
        │
        └── [ Span 2.5: output_guardrail_evaluation ] (OutputGuard + CitationVerifier)
```

### 4.2 Span Data Contract

```python
class LLMOpsSpan(BaseModel):
    span_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    trace_id: str
    parent_span_id: str | None = None
    request_id: str
    run_id: str | None = None
    tenant_id: str
    span_name: str
    span_type: Literal[
        "http_ingress",
        "guardrail",
        "agent_step",
        "llm_invocation",
        "tool_execution",
        "rag_retrieval",
        "embedding",
        "reranking",
        "citation_verification",
        "persistence"
    ]
    start_time: datetime
    end_time: datetime
    duration_ms: int
    status: Literal["ok", "error", "blocked", "fallback"]
    attributes: dict[str, Any] = Field(default_factory=dict)
    # Attributes explicitly exclude raw prompts, documents, or secrets
```

---

## 5. Configuration & Entity Registries

LLMOps introduces four deterministic, versioned configuration registries to eliminate configuration drift:

### 5.1 Model & Provider Registry (`ModelRegistry`)

Tracks all available and approved upstream LLMs:
- **Attributes:** `model_id`, `provider_name`, `display_name`, `context_window`, `max_output_tokens`, `supports_tools`, `supports_structured_output`, `pricing_prompt_per_1m`, `pricing_completion_per_1m`, `approved_for_production`, `status` (`ACTIVE`, `DEPRECATED`, `RETIRED`), `fallback_model_id`.
- **Health State:** Dynamic runtime tracking of provider error rates, rate limit flags (`HTTP 429`), latency, and circuit breaker status.

### 5.2 Prompt Registry (`PromptRegistry`)

Unifies versioned YAML prompt templates:
- **Attributes:** `prompt_id` (e.g. `answer_v1`), `version` (e.g. `1.0.0`), `sha256_checksum`, `system_template_hash`, `user_template_hash`, `parameters` (`temperature`, `top_p`, `max_tokens`), `status` (`DRAFT`, `EVALUATING`, `APPROVED`, `ACTIVE`, `RETIRED`), `created_at`, `approved_by`.

### 5.3 Retrieval Config Registry (`RetrievalConfigRegistry`)

Governs RAG search hyperparameters:
- **Attributes:** `config_id` (e.g. `config_v1`), `version` (e.g. `1.0.0`), `sha256_checksum`, `top_k`, `retrieval_mode` (`hybrid`), `vector_weight`, `fts_weight`, `rrf_k`, `chunk_size`, `chunk_overlap`, `embedding_model`, `reranker_model`, `status`.

### 5.4 Guardrail Policy Registry (`GuardrailPolicyRegistry`)

Governs active security policy definitions:
- **Attributes:** `policy_id` (e.g. `production_default`), `version` (e.g. `1.0.0`), `policy_sha256`, `rollout_mode` (`OFF`, `SHADOW`, `ENFORCE`), `rule_count`, `active_rules_hash`, `status`.

---

## 6. Experimentation & Evaluation Tracking

### 6.1 Experiment & Variant Architecture

An experiment tests one or more controlled variable changes against an evaluation dataset:

```
[ Experiment: EXP-2026-RERANK-EVAL ]
   │
   ├── [ Base Baseline Variant ]
   │    ├── Model: meta-llama/llama-3.1-8b-instruct:free
   │    ├── Prompt: answer_v1 (1.0.0)
   │    ├── Retrieval: config_v1 (1.0.0) [bge-reranker-v2-m3]
   │    └── Guardrails: production_default (1.0.0) [ENFORCE]
   │
   └── [ Candidate Variant B ]
        ├── Model: meta-llama/llama-3.1-8b-instruct:free
        ├── Prompt: answer_v2_cot (2.0.0)
        ├── Retrieval: config_v1 (1.0.0) [bge-reranker-v2-m3]
        └── Guardrails: production_default (1.0.0) [ENFORCE]
```

### 6.2 Evaluation Tracking Data Model

- **Dataset Metadata:** `dataset_id`, `dataset_version`, `sha256_checksum`, `sample_count`, `dataset_type` (`prompt_injection`, `dlp`, `rag_grounding`, `agent_eval`).
- **Benchmark Run:** `eval_run_id`, `experiment_id`, `variant_id`, `git_commit`, `timestamp`, `metrics_summary`.
- **Comparative Metrics:** Precision, Recall, F1 Score, Groundedness Ratio, Citation Validity, Latency ($p_{50}$, $p_{95}$), Total Cost (USD), Failure Rate.

---

## 7. Cost, Latency & Reliability Monitoring

### 7.1 Financial Cost Accounting

- **Standard Currency:** USD ($).
- **Unit Pricing:** Cost computed per million tokens (`prompt_tokens * unit_price_prompt + completion_tokens * unit_price_completion`).
- **Missing / Free Tier Pricing:** If upstream pricing is unknown or free-tier, `pricing_available = False` and `total_cost_usd = 0.0` with explicit flag `is_estimated = True`. Pricing is never falsely recorded as free if unknown.

### 7.2 Latency Breakdown & Percentile Tracking

Every request captures a complete duration breakdown:
$$\text{Total Latency} = t_{\text{ingress}} + t_{\text{guardrails}} + t_{\text{embedding}} + t_{\text{retrieval}} + t_{\text{reranking}} + t_{\text{tool\_exec}} + t_{\text{llm}} + t_{\text{persistence}}$$

Supported metrics:
- $p_{50}$ (Median user experience)
- $p_{95}$ (Tail latency boundary)
- $p_{99}$ (Outlier / timeout threshold)

### 7.3 Operational Reliability Metrics

1. **Request Success Rate:** $\frac{N_{\text{completed}}}{N_{\text{total}}}$
2. **Provider HTTP 429 Rate:** $\frac{N_{429}}{N_{\text{llm\_calls}}}$
3. **Fallback Invocation Rate:** $\frac{N_{\text{fallback}}}{N_{\text{llm\_calls}}}$
4. **Guardrail Block Rate:** $\frac{N_{\text{blocked}}}{N_{\text{requests}}}$
5. **Tool Failure Rate:** $\frac{N_{\text{tool\_errors}}}{N_{\text{tool\_calls}}}$
6. **Citation Validity Rate:** $\frac{N_{\text{valid\_citations}}}{N_{\text{total\_citations}}}$

---

## 8. Service Level Objectives (SLOs) & Alerting

### 8.1 Evidence-Based SLO Methodology

SLOs are derived from measured baseline beta telemetry rather than speculative assumptions:

| Service Boundary | Candidate SLO Indicator | Measurement Window | Target Objective (Beta Baseline) |
| :--- | :--- | :--- | :--- |
| **API Availability** | Successful non-5xx responses | Rolling 7-day window | $\ge 99.5\%$ |
| **P95 Latency (RAG Query)** | End-to-end question answering | Rolling 24-hour window | $\le 2500\text{ ms}$ (CPU local) |
| **Guardrail Overhead** | Combined Input + DLP boundary | Rolling 24-hour window | $p_{95} \le 5.0\text{ ms}$ |
| **Provider Fallback Rate** | Primary LLM fallback triggers | Rolling 1-hour window | $\le 5.0\%$ |
| **Grounding Validity** | Citations strictly verified to retrieved chunks | Rolling 24-hour window | $\ge 98.0\%$ |

### 8.2 Alerting Engine Architecture

Alerts are categorized by severity with deterministic deduplication:

| Alert Category | Trigger Condition | Severity | Action |
| :--- | :--- | :--- | :--- |
| **`PROVIDER_OUTAGE`** | 3 consecutive 5xx or connection errors from upstream model provider | `CRITICAL` | Trigger automatic circuit breaker; notify platform admin |
| **`PROVIDER_429_SPIKE`** | HTTP 429 rate $> 10\%$ in rolling 5-minute window | `HIGH` | Signal quota exhaustion / throttling warning |
| **`LATENCY_ANOMALY`** | $p_{95}$ latency exceeds $2\times$ baseline for 10 minutes | `MEDIUM` | Trigger bottleneck investigation |
| **`SECURITY_POLICY_SPIKE`** | Guardrail block rate increases $> 5\times$ over baseline | `HIGH` | Signal potential external adversarial probing |
| **`EVAL_REGRESSION`** | Candidate evaluation score drops $> 2.0\%$ below approved baseline | `HIGH` | Block automated promotion gate |

---

## 9. Operational Dashboard Specification

The initial Phase 7 dashboard delivers a single-pane operational view consisting of 8 purpose-built tiles:

```
┌──────────────────────────────────┬──────────────────────────────────┐
│ Tile 1: System Health & Traffic  │ Tile 2: Latency Percentiles      │
│ - Total RPM / Ingress Rate       │ - P50, P95, P99 Latency (ms)     │
│ - Active Tenants & Run Volume    │ - Subsystem Breakdown Bar Chart  │
├──────────────────────────────────┼──────────────────────────────────┤
│ Tile 3: Model & Provider Status  │ Tile 4: Guardrail Security Events│
│ - Primary vs Fallback Usage      │ - Block Rate vs Allow Rate       │
│ - Provider Error & 429 Rates     │ - Top Triggered Rules & DLP Types│
├──────────────────────────────────┼──────────────────────────────────┤
│ Tile 5: Financial Cost & Tokens  │ Tile 6: RAG & Grounding Quality  │
│ - Cumulative Daily / Weekly Spend│ - Citation Validity Ratio        │
│ - Token Volume by Model/Tenant   │ - Retrieval Vector & Rerank Mean │
├──────────────────────────────────┼──────────────────────────────────┤
│ Tile 7: Active Experimentation   │ Tile 8: Active Alerts & SLOs     │
│ - Running Variants Comparison    │ - Triggered Severity Alerts      │
│ - Win-Rate on Eval Metrics       │ - Current SLO Burn Rate          │
└──────────────────────────────────┴──────────────────────────────────┘
```

---

## 10. Privacy, Security & Data Protection in Telemetry

### 10.1 Secret-Safe Telemetry Contract

AegisAI enforces a strict privacy contract for all stored observability data:

1. **No Raw Customer Prompts:** Traces store character lengths, token counts, language tags, and 16-character SHA-256 prompt hashes. Raw prompt text is discarded after boundary evaluation.
2. **No Proprietary Documents:** Knowledge retrieval traces store `document_id`, `chunk_id`, `vector_score`, and `rerank_score`. Full document text is never duplicated into telemetry tables.
3. **No Raw Secrets / Credentials:** High-entropy tokens, passwords, and API keys are masked or discarded by DLP before any telemetry serialization.
4. **No Auth Headers or DB URLs:** Connection strings and `Authorization: Bearer ...` headers are stripped at ingress.

### 10.2 Opt-In Debug Mode (Controlled Sandbox Only)

For synthetic development and non-production staging environments, an explicit configuration flag `LLMOPS_CAPTURE_RAW_PAYLOADS=True` may be enabled. This flag is **hard-locked to `False`** when `APP_ENV=production`.

---

## 11. Data Architecture & Storage Design

### 11.1 PostgreSQL-Native Architecture

For AegisAI's Beta operational profile, all LLMOps records reside directly in PostgreSQL under a dedicated schema (`llmops`):

```sql
CREATE SCHEMA IF NOT EXISTS llmops;

-- Core Spans & Traces
CREATE TABLE llmops.spans (
    span_id UUID PRIMARY KEY,
    trace_id VARCHAR(64) NOT NULL,
    parent_span_id UUID REFERENCES llmops.spans(span_id) ON DELETE CASCADE,
    request_id VARCHAR(64) NOT NULL,
    run_id UUID,
    tenant_id UUID NOT NULL REFERENCES tenants(id) ON DELETE CASCADE,
    span_name VARCHAR(128) NOT NULL,
    span_type VARCHAR(64) NOT NULL,
    start_time TIMESTAMPTZ NOT NULL,
    end_time TIMESTAMPTZ NOT NULL,
    duration_ms INT NOT NULL,
    status VARCHAR(32) NOT NULL,
    attributes JSONB NOT NULL DEFAULT '{}'::jsonb
);

CREATE INDEX idx_llmops_spans_trace_id ON llmops.spans(trace_id);
CREATE INDEX idx_llmops_spans_tenant_time ON llmops.spans(tenant_id, start_time DESC);
CREATE INDEX idx_llmops_spans_type_status ON llmops.spans(span_type, status);

-- Registries
CREATE TABLE llmops.model_registry (
    model_id VARCHAR(128) PRIMARY KEY,
    provider_name VARCHAR(64) NOT NULL,
    display_name VARCHAR(128) NOT NULL,
    context_window INT NOT NULL,
    pricing_prompt_per_1m NUMERIC(10, 4),
    pricing_completion_per_1m NUMERIC(10, 4),
    approved_for_production BOOLEAN NOT NULL DEFAULT FALSE,
    status VARCHAR(32) NOT NULL DEFAULT 'ACTIVE',
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE llmops.prompt_registry (
    prompt_id VARCHAR(64) NOT NULL,
    version VARCHAR(32) NOT NULL,
    sha256_checksum VARCHAR(64) NOT NULL,
    status VARCHAR(32) NOT NULL DEFAULT 'DRAFT',
    config JSONB NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    approved_at TIMESTAMPTZ,
    PRIMARY KEY (prompt_id, version)
);

CREATE TABLE llmops.retrieval_registry (
    config_id VARCHAR(64) NOT NULL,
    version VARCHAR(32) NOT NULL,
    sha256_checksum VARCHAR(64) NOT NULL,
    status VARCHAR(32) NOT NULL DEFAULT 'DRAFT',
    parameters JSONB NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    approved_at TIMESTAMPTZ,
    PRIMARY KEY (config_id, version)
);

-- Evaluations & Experiments
CREATE TABLE llmops.eval_runs (
    eval_id UUID PRIMARY KEY,
    experiment_id VARCHAR(64),
    dataset_name VARCHAR(128) NOT NULL,
    dataset_version VARCHAR(32) NOT NULL,
    dataset_sha256 VARCHAR(64) NOT NULL,
    git_commit VARCHAR(64) NOT NULL,
    metrics JSONB NOT NULL,
    passed BOOLEAN NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
```

### 11.2 Retention & Data Lifecycle

- **Granular Spans:** Retained for 30 days (configurable via `LLMOPS_SPAN_RETENTION_DAYS`).
- **Aggregated Hourly Metrics:** Retained for 180 days.
- **Evaluation & Registry Records:** Retained indefinitely for audit compliance.

---

## 12. Model & Configuration Release Governance

### 12.1 Lifecycle State Machine

Every Model, Prompt, Retrieval Config, and Guardrail Policy traverses a strict state machine:

```
[ DRAFT ] ──► [ EVALUATING ] ──► [ APPROVED ] ──► [ ACTIVE ] ──► [ DEPRECATED ] ──► [ RETIRED ]
                     │                 │
                     ▼                 ▼
             [ FAILED EVAL ]    [ REJECTED ]
```

### 12.2 Promotion Requirements & Rollback Controls

1. **Promotion to `ACTIVE` requires:**
   - Benchmark evaluation executed with $\ge 95\%$ Grounding and $0.0\%$ Security regressions.
   - Exact Git commit and configuration SHA-256 checksum recorded.
   - Formal approval audit record.
2. **Instant Rollback Control:**
   - Every active entity references its `previous_active_version`.
   - Reverting to a known-good configuration requires an atomic pointer update without code deployment.

---

## 13. Failure Semantics & Reliability Guarantees

| Telemetry Class | Failure Mode | System Policy | Rationale |
| :--- | :--- | :--- | :--- |
| **Operational Spans & Metrics** | PostgreSQL insert timeout / buffer full | **Fail-Open (Log Warning)** | Observability telemetry must never crash active client AI inference. |
| **Security Audit Events** | DB persistence failure for blocked injection / DLP | **Fail-Closed (Retry Buffer / Reject)** | Security compliance requires immutable records of high-severity violations. |
| **Evaluations & Registry Reads** | Registry lookup failure | **Fail-Closed (Fallback to Hard Pinned Default)** | Prevents unversioned or untrusted runtime configurations from executing. |

---

## 14. Repository Structure Proposal

All Phase 7 code will be organized under a dedicated, modular package:

```
services/api/aegisai/llmops/
├── __init__.py
├── contracts.py              # Strongly-typed span, trace, and telemetry contracts
├── collector.py              # Non-blocking async span collector & buffer
├── registry/
│   ├── __init__.py
│   ├── models.py             # ModelRegistry implementation
│   ├── prompts.py            # PromptRegistry implementation
│   ├── retrieval.py          # RetrievalConfigRegistry implementation
│   └── guardrails.py         # GuardrailPolicyRegistry implementation
├── cost/
│   ├── __init__.py
│   ├── calculator.py         # Token & USD cost aggregation engine
│   └── budgets.py            # Cost tracking bridge to AgentLimitsEngine
├── metrics/
│   ├── __init__.py
│   ├── latency.py            # Multi-point percentile latency tracker
│   └── reliability.py        # Error rate, 429, fallback, and SLO tracker
├── eval/
│   ├── __init__.py
│   ├── tracker.py            # Experiment & evaluation run repository
│   └── comparison.py         # Multi-variant statistical comparison engine
└── alerts/
    ├── __init__.py
    ├── engine.py             # Anomaly detector & deduplicating alerting engine
    └── rules.py              # Defined alert triggers & severity mappings
```

---

## 15. Explicit Non-Goals for Phase 7

To maintain engineering discipline and prevent architectural over-engineering:
- ❌ **No Kafka / RabbitMQ:** PostgreSQL async batch insertion easily handles Beta transaction volumes ($< 500\text{ RPS}$).
- ❌ **No ClickHouse / TimeScaleDB:** Premature storage engines before multi-terabyte telemetry scale is demonstrated.
- ❌ **No Temporal / Celery:** LLMOps in Phase 7 is observation and metadata governance, not a distributed task worker.
- ❌ **No External Observability SaaS Dependencies:** No mandatory Datadog, LangSmith, Arize, or Weights & Biases dependencies. The platform is 100% self-hosted and privacy-compliant.
- ❌ **No Fine-Tuning or Model Training:** Reserved for future Phase 8 milestones.

---

## 16. Sub-Phase Execution Roadmap (Phase 7.0 to 7.10)

```
7.0   LLMOps HLD & Requirements                     ← [COMPLETED / NOW SUBMITTED]
7.0R  Architecture Challenge & Threat Review
7.0S  Low-Level Design (LLD) & DB Schema Specs
7.1   Unified Trace & Telemetry Core Engine
7.2   Model & Provider Registry Implementation
7.3   Prompt, Retrieval & Policy Registry Implementation
7.4   Experimentation & Evaluation Tracking Subsystem
7.5   Cost, Latency & Reliability Monitoring Subsystem
7.6   FastAPI Operational Dashboard Endpoints
7.7   SLO Tracking & Deduplicating Alerting Engine
7.8   Release, Promotion & Rollback Controls
7.9   Live End-to-End LLMOps Integration Suite
7.10  Final LLMOps Security & Reliability Audit Gate
```

---

## 17. Final Assessment & Gate Status

**Phase 7.0 Status:** **✅ READY FOR 7.0R (Architecture Challenge)**
