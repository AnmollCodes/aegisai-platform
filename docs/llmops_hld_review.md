# AegisAI Phase 7.0R: LLMOps HLD Challenge & Architecture Review

**Document Version:** `1.0.0`  
**Phase:** Phase 7.0R — Architecture Challenge & Corrections Gate  
**Status:** `APPROVED & INCORPORATED INTO REVISED HLD`  
**Target Baseline:** AegisAI v0.1.0-beta.1  
**Deliverable:** `docs/llmops_hld_review.md`  

---

## 1. Executive Summary & Challenge Rationale

Phase 7.0 produced a comprehensive initial High-Level Design for the **LLMOps & Observability** subsystem. During the Phase 7.0R architectural review, ten critical design challenges were identified to prevent:
- Premature hardcoding of promotion thresholds,
- Model identity and provider routing ambiguity,
- Cryptographic weaknesses in telemetry hashing,
- Cross-tenant visibility leaks in analytics,
- Unjustified retention schedules and PostgreSQL table bloat,
- Statistically invalid percentiles from small sample sizes,
- Alert storms caused by static thresholding, and
- Architectural blurring of LLMOps with runtime execution/enforcement engines.

This document records the formal resolutions, design corrections, and architectural contracts established during Phase 7.0R and incorporated into the revised [`docs/llmops_hld.md`](file:///e:/AegisAI/docs/llmops_hld.md).

---

## 2. Key Architecture Challenges & Resolutions

### Challenge 1: Hardcoded Promotion Thresholds vs. Versioned Gate Policies
- **Challenge:** The initial HLD hardcoded "$\ge 95\%$ Grounding and $0.0\%$ Security regressions" as universal platform constants. In production, trade-offs between cost, latency, task completion, and groundedness require dynamic, versioned policies depending on the deployment profile (e.g. high-throughput lightweight summary vs critical legal reasoning).
- **Resolution:** Introduced the `EvaluationGatePolicy` entity. Every promotion evaluates against an explicit `gate_policy_id` (with semantic version and SHA-256 checksum) specifying independent thresholds across quality, security, latency, cost, and reliability.

### Challenge 2: Requested Model vs. Actual Serving Model
- **Challenge:** Upstream provider routing (e.g., OpenRouter auto-routing, fallback chains) can cause the requested model identifier to differ from the actual serving model (as observed during Phase 6.8 model drift audits).
- **Resolution:** All telemetry entities, spans, model registry entries, and experiment records explicitly distinguish `requested_model`, `actual_model`, `provider`, `provider_route`, and `fallback_used`.

### Challenge 3: Telemetry Hashing — SHA-256 vs. Keyed HMAC
- **Challenge:** Short 16-character SHA-256 hashes of low-entropy fields (such as email addresses, short names, or predictable parameter strings) are vulnerable to offline rainbow table and dictionary attacks.
- **Resolution:** Defined a dual cryptographic hashing strategy:
  1. **Canonical SHA-256:** Used strictly for high-entropy or static artifacts (prompt templates, YAML configs, model checksums, compiled code).
  2. **Keyed HMAC-SHA256 (Tenant-Scoped / Platform Key):** Used for semi-structured runtime arguments, tool inputs, and user identifiers to prevent cross-tenant correlation and offline brute-force reconstruction.

### Challenge 4: Multi-Tenant LLMOps Analytics Security
- **Challenge:** Aggregating metrics and building centralized dashboards creates a potential cross-tenant side-channel attack surface.
- **Resolution:** Established three isolated visibility tiers:
  1. **Tenant User:** Views only their own execution runs and steps.
  2. **Tenant Administrator:** Views tenant-scoped aggregates, cost breakdowns, and error rates (`WHERE tenant_id = :tenant_id`).
  3. **Platform Administrator:** Views global infrastructure health, anonymized provider latency, and system-wide reliability without exposing raw customer identifiers.

### Challenge 5: Justified Data Retention & Table Pruning
- **Challenge:** Fixed 30-day span and 180-day metric retentions were proposed without volume modeling or database pruning strategies.
- **Resolution:** Formulated a configurable retention policy backed by automated PostgreSQL range partitioning by month/day. Granular high-volume spans default to 14–30 days; daily rollups retain for 180 days; evaluations and registries are retained indefinitely. Dropping old partitions is an $O(1)$ DDL operation avoiding slow row-by-row deletions.

### Challenge 6: Evidence-Based PostgreSQL Scaling Escape Hatch
- **Challenge:** Relying on PostgreSQL without an explicit growth escape hatch risks architectural deadlock if telemetry volume surges.
- **Resolution:** Defined an evidence-based scale ladder:
  - **Tier 1 (Current Beta):** Single PostgreSQL instance with indexed `llmops` schema ($< 500\text{ RPS}$).
  - **Tier 2 (Growth):** PostgreSQL table partitioning + asynchronous background worker batching.
  - **Tier 3 (High Scale Trigger):** Migration of raw high-cardinality spans to a dedicated columnar store (e.g., ClickHouse / TimescaleDB) **only if** sustained write throughput exceeds $1,000\text{ writes/sec}$ or query latency on rollups degrades beyond $500\text{ ms}$.

### Challenge 7: Statistical Reliability of Percentiles ($p_{95}, p_{99}$)
- **Challenge:** Calculating $p_{99}$ latency over small sample sizes (e.g. $N = 12$) produces statistical noise.
- **Resolution:** Enforced a `minimum_sample_count` guard ($N_{\text{min}} = 30$). If sample count in an aggregation bucket is below $N_{\text{min}}$, the analytics service emits `insufficient_data` instead of false percentile precision.

### Challenge 8: Baseline-Driven Anomaly Detection & Deduplication
- **Challenge:** Static alert thresholds generate alert storms during transient spikes or provider maintenance.
- **Resolution:** Implemented an alert model combining rolling baseline computation (Exponential Moving Average over 7 days) with composite deduplication keys `(rule_name, provider, model, scope, window_id)` and stateful cooldowns.

### Challenge 9: Immutable 7-Tuple Experiment Definition
- **Challenge:** Comparing models without controlling for prompt version, retrieval configuration, or guardrail policy invalidates experimental conclusions.
- **Resolution:** Formalized the immutable 7-tuple: `(requested_model, actual_model, provider, prompt_version, retrieval_config_version, guardrail_policy_version, runtime_commit_hash)`.

### Challenge 10: Strict Architectural Boundaries (No Second Enforcement Engine)
- **Challenge:** LLMOps risks encroaching on the runtime execution and enforcement boundaries.
- **Resolution:** Re-affirmed strict separation of concerns:
  - `AgentLimitsEngine` exclusively **enforces** token/step/cost budgets during execution.
  - `Guardrails` exclusively **enforces** security policies at request boundaries.
  - `ModelGateway` exclusively **executes** upstream provider requests.
  - `LLMOps` strictly **observes, records, analyzes, and governs release lifecycle**.

---

## 3. Explicit Non-Goals for Phase 7

The following technologies and features are strictly excluded from Phase 7:
1. **No External Streaming/Message Queues:** No Kafka, RabbitMQ, or AWS SQS.
2. **No Columnar Databases in Beta:** No ClickHouse, Snowflake, or TimescaleDB unless Tier 3 trigger conditions are met.
3. **No Distributed Orchestrators:** No Temporal, Celery, or Airflow.
4. **No External SaaS Telemetry Vendors:** No Datadog, LangSmith, Arize, or W&B runtime dependencies.
5. **No Model Fine-Tuning or Training:** Reserved for Phase 8.

---

## 4. Exact Prerequisites for Phase 7.0S (Low-Level Design)

Phase 7.0S must specify:
1. Exact SQLAlchemy ORM models and Alembic migration scripts for the `llmops` schema.
2. Exact Pydantic data contracts for all trace, span, event, registry, evaluation, and alert entities.
3. Concurrency control and transactional locking mechanics for registry promotions and rollbacks (`SELECT ... FOR UPDATE`).
4. Non-blocking asynchronous span collection and batching pipeline (`AsyncSpanBuffer`).
5. Mathematical formulations for percentile calculation and baseline anomaly detection.
6. API route specifications for the FastAPI operational dashboard and registry endpoints.

---

## 5. Phase 7.0R Gate Decision

**Verdict:** **✅ READY FOR 7.0S (Low-Level Design)**
