# AegisAI LLMOps Phase 7.6 — SLO Tracking, Alert Rules & Deduplicated Alerting Report

## Executive Summary

Phase 7.6 implements the **Deterministic SLO Tracking, Baseline Anomaly Detection, and Deduplicated Operational Alerting System** for AegisAI.
Building directly upon the rollup layer established in Phase 7.4 and the authenticated read APIs in Phase 7.5, Phase 7.6 provides high-fidelity operational visibility while strictly adhering to non-enforcement boundaries: alerting **OBSERVES, DETECTS, CLASSIFIES, DEDUPLICATES, and PERSISTS** operational signals without executing models, mutating registries, or modifying runtime routing.

---

## 1. Architectural Architecture & Data Flow

```
┌────────────────────────────────────────────────────────────────────────┐
│                   ROLLUP TELEMETRY (llmops.rollups)                    │
│      - Pre-aggregated 1-hour / 24-hour multi-dimensional metrics       │
│      - Counts, tokens, costs, p50/p90/p95/p99 latency percentiles       │
└───────────────────────────────────┬────────────────────────────────────┘
                                    │
                                    ▼
┌────────────────────────────────────────────────────────────────────────┐
│                      PURE EVALUATOR & STATS ENGINE                     │
│   ┌────────────────────────────────────────────────────────────────┐   │
│   │ 1. SLO Evaluator (HIGHER_IS_BETTER, LOWER_IS_BETTER, ZERO_TOL) │   │
│   │    - Error budget consumption accounting                       │   │
│   │    - Sample size discipline (N < 30 -> INSUFFICIENT_DATA)      │   │
│   ├────────────────────────────────────────────────────────────────┤   │
│   │ 2. 7-Day EMA Baseline Engine (24-Hour Warm-up Guard)           │   │
│   │    - alpha = 2 / (168 + 1) = 0.011834                          │   │
│   │    - Confidence gated until N >= 24 samples                    │   │
│   ├────────────────────────────────────────────────────────────────┤   │
│   │ 3. Rule Evaluator (GT, GTE, LT, LTE, BASELINE_DEVIATION_PCT)   │   │
│   │    - Zero DB writes inside pure evaluation                     │   │
│   └────────────────────────────────────────────────────────────────┘   │
└───────────────────────────────────┬────────────────────────────────────┘
                                    │
                                    ▼
┌────────────────────────────────────────────────────────────────────────┐
│                  DETERMINISTIC DEDUPLICATION IDENTITY                  │
│    dedup_key = (rule_id : provider : model : scope : tenant : window)  │
└───────────────────────────────────┬────────────────────────────────────┘
                                    │
                                    ▼
┌────────────────────────────────────────────────────────────────────────┐
│               POSTGRESQL CONCURRENCY AUTHORITY & ATOMIC UPSERT         │
│             INSERT INTO llmops.alerts ... ON CONFLICT (dedup_key)      │
│             DO UPDATE SET occurrence_count = count + 1, ...            │
│             - Prevents duplicate rows across concurrent workers        │
│             - Cooldown-aware occurrence tracking                       │
└───────────────────────────────────┬────────────────────────────────────┘
                                    │
                                    ▼
┌────────────────────────────────────────────────────────────────────────┐
│                    AUTHENTICATED API & AUDIT TRAIL                     │
│             - GET /api/v1/llmops/alerts                                │
│             - GET /api/v1/llmops/alerts/{id}                           │
│             - POST /api/v1/llmops/alerts/{id}/acknowledge              │
│             - POST /api/v1/llmops/alerts/{id}/resolve                  │
│             - GET /api/v1/llmops/slos                                  │
└────────────────────────────────────────────────────────────────────────┘
```

---

## 2. Core Subsystems

### 2.1 SLO Model & Error Budget Accounting

Service Level Objectives are defined configurationally with typed compliance directionalities:

1. **`HIGHER_IS_BETTER`** (e.g., Success Rate $\ge 99.5\%$):
   - $\text{Allowed Error} = 1.0 - \text{Target} = 0.005$
   - $\text{Actual Error} = 1.0 - \text{Observed}$
   - $\text{Consumed Error Budget} = \frac{\text{Actual Error}}{\text{Allowed Error}}$
   - $\text{Remaining Error Budget} = \max(0.0, 1.0 - \text{Consumed Error Budget})$
   - Status: $\text{Consumed} \le 0.8 \implies \text{HEALTHY}$, $0.8 < \text{Consumed} \le 1.0 \implies \text{AT\_RISK}$, $> 1.0 \implies \text{BREACHED}$.

2. **`LOWER_IS_BETTER`** (e.g., Latency p95 $\le 500\text{ms}$, Error Rate $\le 0.01$):
   - $\text{Allowed Error} = \text{Target}$
   - $\text{Consumed Error Budget} = \frac{\text{Observed}}{\text{Target}}$
   - $\text{Remaining Error Budget} = \max(0.0, 1.0 - \text{Consumed Error Budget})$

3. **`ZERO_TOLERANCE`** (e.g., Security Violations $= 0$):
   - $\text{Observed} = 0 \implies \text{HEALTHY}$, $\text{Observed} > 0 \implies \text{BREACHED}$.

4. **Sample Size Discipline ($N < 30$)**:
   - If sample size $< \text{minimum\_sample\_count}$ ($N < 30$), status is strictly set to `INSUFFICIENT_DATA`.
   - Error budget consumption is `None` to prevent fabricated health or false alarm signals.

---

### 2.2 Baseline Anomaly Detection (7-Day EMA with 24-Hour Warm-up)

- **Formula**: $EMA_t = \alpha \cdot x_t + (1 - \alpha) \cdot EMA_{t-1}$
- **Smoothing Factor**: $\alpha = \frac{2}{N + 1} = \frac{2}{168 + 1} \approx 0.011834$ (for 168 1-hour periods in 7 days).
- **24-Hour Warm-up Guard**:
  - Requires $N \ge 24$ continuous hourly points before the baseline state transitions to `is_warmed_up = True`.
  - When $N < 24$, baseline deviation checks evaluate to `triggered = False` with `decision_reason = "Baseline warm-up period not met (< 24 samples)"`, completely eliminating false positive anomalies during system boot/upgrade.

---

### 2.3 Alert Deduplication & Cooldown

- **Canonical Deduplication Key**:
  $$\text{dedup\_key} = \text{rule\_id} : \text{provider} : \text{model} : \text{scope} : \text{tenant\_id} : \text{window\_id}$$
- **PostgreSQL Atomic Concurrency**:
  - `llmops.alerts` enforces a `UNIQUE (dedup_key)` constraint.
  - Insertions use atomic `ON CONFLICT (dedup_key) DO UPDATE` to increment `occurrence_count` and update `last_seen` / `current_value` without duplicating rows.
- **Cooldown Semantics**:
  - `cooldown_until = first_seen + timedelta(seconds=cooldown_seconds)`.
  - Recurring signals within cooldown are aggregated into the existing alert instance.

---

### 2.4 Lifecycle State Machine

```
               ┌───────────────┐
               │     OPEN      │
               └───────┬───────┘
                       │
         ┌─────────────┼─────────────┐
         │             │             │
         ▼             ▼             ▼
  ┌──────────────┐ ┌─────────┐ ┌────────────┐
  │ ACKNOWLEDGED │ │RESOLVED │ │ SUPPRESSED │
  └──────┬───────┘ └─────────┘ └─────┬──────┘
         │                           │
         ▼                           ▼
  ┌──────────────┐             ┌────────────┐
  │   RESOLVED   │             │    OPEN    │
  └──────────────┘             └────────────┘
```

- **Legal Transitions**:
  - `OPEN` $\to$ `ACKNOWLEDGED`, `RESOLVED`, `SUPPRESSED`
  - `ACKNOWLEDGED` $\to$ `RESOLVED`, `SUPPRESSED`
  - `SUPPRESSED` $\to$ `OPEN`, `RESOLVED`
  - `RESOLVED` $\to$ **Terminal** (cannot transition to `OPEN` or `ACKNOWLEDGED`).
- **Audit Trails**:
  - Transition records `acknowledged_by`, `acknowledged_at`, `resolved_by`, `resolved_at`.

---

## 3. Database Schema (Alembic Migration 0009)

1. **`llmops.alert_rules`**:
   - `id` (UUID PK), `name`, `description`, `alert_type`, `severity`, `scope`, `tenant_id` (FK), `provider`, `model`, `metric`, `condition`, `threshold`, `baseline_deviation_pct`, `cooldown_seconds`, `enabled`, `created_at`, `updated_at`.
   - Indexes: `ix_alert_rules_tenant` on `(tenant_id, enabled)`, `ix_alert_rules_type` on `(alert_type, enabled)`.

2. **`llmops.alerts`**:
   - `id` (UUID PK), `rule_id` (FK), `dedup_key` (VARCHAR UNIQUE), `alert_type`, `severity`, `scope`, `tenant_id` (FK), `provider`, `model`, `window_id`, `current_value`, `baseline_value`, `threshold`, `deviation`, `status`, `first_seen`, `last_seen`, `occurrence_count`, `cooldown_until`, `acknowledged_at`, `acknowledged_by`, `resolved_at`, `resolved_by`, `details_json`, `created_at`, `updated_at`.
   - Indexes: `uq_alerts_dedup_key` UNIQUE, `ix_alerts_status_tenant` on `(status, tenant_id, created_at)`, `ix_alerts_rule_window` on `(rule_id, window_id)`.

3. **`llmops.slo_definitions`**:
   - `id` (UUID PK), `name`, `description`, `scope`, `tenant_id` (FK), `metric`, `target`, `window`, `measurement_direction`, `minimum_sample_count`, `enabled`, `created_at`, `updated_at`.

4. **`llmops.slo_evaluations`**:
   - `id` (UUID PK), `slo_id` (FK), `window_start`, `window_end`, `observed_value`, `target_value`, `sample_count`, `status`, `allowed_error`, `consumed_error_budget`, `remaining_error_budget`, `is_valid_sample`, `details_json`, `created_at`.
   - Constraints: `uq_slo_evaluations_window` UNIQUE on `(slo_id, window_start, window_end)`.

---

## 4. Operational API Endpoints

Mounted under `/api/v1/llmops`:

| Method | Endpoint | Role Gating | Description |
|---|---|---|---|
| `GET` | `/alerts` | Member / Admin | Paginated operational alerts with status/severity/tenant filters |
| `GET` | `/alerts/{alert_id}` | Member / Admin | Single alert retrieval with tenant isolation boundary |
| `POST` | `/alerts/{alert_id}/acknowledge` | Member / Admin | Acknowledge alert with authenticated audit trail |
| `POST` | `/alerts/{alert_id}/resolve` | Member / Admin | Resolve alert with authenticated audit trail |
| `GET` | `/slos` | Member / Admin | Evaluated SLO status, target compliance, and error budgets |

---

## 5. Security & Isolation Proofs

1. **Cross-Tenant Access Rejection**:
   - Tenant A users querying or mutating Tenant B alert records receive `404 Not Found` / `403 Forbidden`.
2. **Tenant Spoofing Prevention**:
   - `X-Tenant-ID` or query params targeting another tenant are rejected or overridden by the verified OAuth2/OIDC JWT claims.
3. **Secret Safety Audit**:
   - Verified that no API keys, JWT tokens, DB passwords, or raw prompts exist in `llmops.alerts`, `llmops.alert_rules`, `llmops.slo_evaluations`, or API responses.

---

## 6. Concurrency & Deduplication Proofs

- **Concurrent Worker Test**:
  - 10 concurrent asynchronous workers evaluated the exact same alert trigger in the same window against live PostgreSQL.
  - **Result**: Exactly **1 row** was inserted in `llmops.alerts` with `occurrence_count = 10`. Zero deadlock errors, zero duplicate key violations.

---

## 7. Verification Baseline & Test Results

### Test Execution Summary

```
============================= test session starts =============================
platform win32 -- Python 3.11.9, pytest-9.1.1, pluggy-1.6.0
rootdir: E:\AegisAI\services\api
configfile: pyproject.toml
plugins: anyio-4.14.2, Faker-40.37.0, asyncio-1.4.0, cov-7.1.0

collected 704 items

tests/agent/ ...                                                         [ 23%]
tests/guardrails/ ...                                                    [ 45%]
tests/llmops/test_alerting_api.py ......                                 [ 46%]
tests/llmops/test_alerting_contracts.py .......                          [ 47%]
tests/llmops/test_alerting_postgres.py ......                            [ 47%]
tests/llmops/test_analytics_api.py ...............                       [ 50%]
tests/llmops/test_analytics_contracts.py .........                       [ 51%]
tests/llmops/test_analytics_postgres.py ........                         [ 52%]
tests/llmops/test_collector.py ....                                      [ 52%]
tests/llmops/test_contracts.py .....                                     [ 53%]
tests/llmops/test_ema_baseline.py .....                                  [ 54%]
tests/llmops/test_evals_audit.py ...........................             [ 58%]
tests/llmops/test_evals_contracts.py .....                               [ 58%]
tests/llmops/test_evals_postgres.py .....                                [ 59%]
tests/llmops/test_postgres_integration.py .....                          [ 60%]
tests/llmops/test_privacy.py .......                                     [ 61%]
tests/llmops/test_registries.py .......                                  [ 62%]
tests/llmops/test_registry_postgres.py ......                            [ 63%]
tests/rag/ ...                                                           [ 79%]
tests/security/ ...                                                      [ 82%]
tests/test_auth_jwt.py ... test_ready.py                                 [100%]

====================== 681 passed, 23 skipped in 57.52s =======================
```

### Static Analysis & Type Checking

- **Ruff Linter**: `ruff check aegisai tests` $\to$ **All checks passed!**
- **Ruff Formatter**: `ruff format --check aegisai tests` $\to$ **244 files already formatted!**
- **Mypy Type Checker**: `mypy aegisai` $\to$ **Success: no issues found in 138 source files!**

---

## 8. Exact Test Metrics

- **New Tests Added in Phase 7.6**: **24 passed**
  - `test_alerting_contracts.py`: 7 passed
  - `test_ema_baseline.py`: 5 passed
  - `test_alerting_postgres.py`: 6 passed
  - `test_alerting_api.py`: 6 passed
- **Total LLMOps Test Count**: **127 passed** (103 from 7.1-7.5 + 24 from 7.6)
- **Total Repository Test Count**: **681 passed, 23 documented skips, 0 failed** (704 total collected)

---

## 9. Final Gate Verdict

```
================================================================================
                               FINAL GATE VERDICT
================================================================================
  [✅] Phase 7.6 Implementation: COMPLETE
  [✅] SLO Definition & Error Budget Accounting: IMPLEMENTED & VERIFIED
  [✅] 7-Day EMA with 24-Hour Warm-up Anomaly Detection: VERIFIED
  [✅] Atomic PostgreSQL Deduplication (ON CONFLICT): VERIFIED (10 workers -> 1 row)
  [✅] Sample Size Discipline (N < 30 -> INSUFFICIENT_DATA): ENFORCED
  [✅] Alert Lifecycle (OPEN -> ACK -> RESOLVED, No Illegal Rollback): ENFORCED
  [✅] Tenant Isolation & Anti-Spoofing: VERIFIED
  [✅] Database Secret Audit: 0 SECRETS FOUND
  [✅] LLMOps Test Suite: 127 PASSED, 0 FAILED
  [✅] Repository Regression Suite: 681 PASSED, 23 SKIPPED, 0 FAILED
  [✅] Static Analysis (Ruff & Mypy): 100% CLEAN
================================================================================

READY FOR 7.7
```
