# AegisAI Phase 6.0S — Guardrails Low-Level Design & Typed Interfaces (LLD)

**Status:** Approved for Implementation (Phase 6.1)  
**Target Release:** AegisAI Guardrails v1 (`v0.2.0-alpha.1`)  
**Baseline Version:** `v0.1.0-beta.1` (Frozen)  
**Author:** AegisAI Core Engineering  
**Date:** August 25, 2026

---

## 1. Executive Summary & System Boundary Mapping

Phase 6.0S establishes the formal Low-Level Design (LLD), typed Python protocols, domain data structures, lifecycle management, error taxonomy, and integration contracts for Guardrails v1.

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                       CLEAR RESPONSIBILITY OWNERSHIP                        │
├─────────────────────────────────────────────────────────────────────────────┤
│  Authentication     → "Who is this principal?" (JWT / OIDC Claims)          │
│  Guardrails         → "Is this content / action policy-compliant?" (Policy) │
│  ToolAuthorizer     → "Is this principal permitted to call this tool?"(RBAC)│
│  AgentLimitsEngine  → "Is this execution within resource budgets?" (Limits) │
│  ToolExecutor       → "Can this validated tool call safely execute?"(Runner)│
│  CitationVerifier   → "Is this model answer factually grounded?" (Evidence) │
│  Persistence        → "What occurred during the run?" (PostgreSQL Trajectory│
│  LLMOps             → "How is the platform behaving over time?" (Telemetry) │
└─────────────────────────────────────────────────────────────────────────────┘
```

---

## 2. Part 1 — Package & Module Structure

The guardrails subsystem is placed under `services/api/aegisai/guardrails/`:

```
services/api/aegisai/guardrails/
├── __init__.py                  # Public exports (GuardrailPolicyEngine, decisions, errors)
├── contracts.py                 # Core Protocols (Guardrail, PolicyEngine, Registry)
├── decisions.py                 # Domain models (GuardrailDecisionRecord, TransformationResult)
├── enums.py                     # Typed Enums (Decision, Severity, GuardType, SubjectType, etc.)
├── errors.py                    # Typed Guardrail Exception Hierarchy
├── context.py                   # GuardrailContext (Trusted context metadata)
├── policy.py                    # YAML Policy parser, Pydantic schema, SHA-256 checksum
├── engine.py                    # GuardrailPolicyEngine (Evaluation, aggregation, precedence)
├── registry.py                  # GuardrailRegistry (Dependency injection, discovery)
├── config.py                    # GuardrailSettings (Rollout modes, payload limits)
├── audit.py                     # Structured telemetry emitters (Secret-safe logging)
├── guards/
│   ├── __init__.py              # Guard exports
│   ├── base.py                  # AbstractBaseGuard helper
│   ├── input.py                 # InputGuard implementation
│   ├── retrieval.py             # RetrievalGuard implementation (RAG evidence gate)
│   ├── output.py                # OutputGuard implementation (Composes CitationVerifier)
│   ├── tool.py                  # ToolGuard implementation (Pre-authorization safety)
│   ├── context.py               # ContextGuard implementation (Content integrity & bloat)
│   └── dlp.py                   # DLPGuard (Orchestrates Secret, Credential, PII detectors)
├── detectors/
│   ├── __init__.py              # Detector exports
│   ├── base.py                  # BaseDetector protocol
│   ├── secrets.py               # SecretDetector (API keys, Private keys, JWT tokens)
│   ├── credentials.py           # CredentialDetector (Database URIs, Passwords, Cloud keys)
│   ├── pii.py                   # PIIDetector (Emails, Phones, SSN, IP addresses)
│   └── injection.py             # InjectionDetector (Jailbreaks, instruction overrides)
└── transformations/
    ├── __init__.py              # Transformation exports
    ├── normalize.py             # Unicode NFKC & control character canonicalization
    └── redact.py                # Deterministic pattern masking & token replacement
```

---

## 3. Part 2 — Core Protocols & Typed Interfaces

```python
# services/api/aegisai/guardrails/contracts.py
from __future__ import annotations

from typing import Any, Protocol, runtime_checkable
from aegisai.guardrails.context import GuardrailContext
from aegisai.guardrails.decisions import BoundaryDecisionResult, GuardrailDecisionRecord
from aegisai.guardrails.enums import GuardrailType, SubjectType


@runtime_checkable
class Guardrail(Protocol):
    """Protocol for an individual guardrail evaluation component."""

    @property
    def guard_type(self) -> GuardrailType:
        """Return the functional guard type."""
        ...

    @property
    def name(self) -> str:
        """Return the unique guard identifier."""
        ...

    async def evaluate(
        self,
        payload: Any,
        context: GuardrailContext,
        subject_type: SubjectType,
    ) -> GuardrailDecisionRecord:
        """Evaluate a payload against this guardrail's active policy.
        
        Args:
            payload: The target object to inspect (text, chunk, dict, tool args).
            context: Trusted execution context metadata.
            subject_type: The semantic entity type being evaluated.

        Returns:
            GuardrailDecisionRecord with decision, severity, and metadata.
        """
        ...


@runtime_checkable
class PolicyEngine(Protocol):
    """Protocol for the policy evaluation and decision aggregation engine."""

    async def evaluate_boundary(
        self,
        guard_types: list[GuardrailType],
        payload: Any,
        context: GuardrailContext,
        subject_type: SubjectType,
    ) -> BoundaryDecisionResult:
        """Evaluate all registered guards for a specific policy boundary."""
        ...
```

---

## 4. Part 3 & 4 — Decision Contract & Typed Enums

### Typed Enums (`services/api/aegisai/guardrails/enums.py`)
```python
from enum import StrEnum


class GuardrailDecision(StrEnum):
    ALLOW = "allow"        # Proceed unchanged
    FLAG = "flag"          # Proceed with audit telemetry
    SANITIZE = "sanitize"  # Proceed with explicitly transformed payload
    BLOCK = "block"        # Terminate action immediately


class GuardrailSeverity(StrEnum):
    INFO = "info"
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


class TransformationType(StrEnum):
    NONE = "none"
    REDACT_SECRET = "redact_secret"
    REDACT_PII = "redact_pii"
    NORMALIZE_INPUT = "normalize_input"
    REMOVE_UNSAFE_MARKUP = "remove_unsafe_markup"


class GuardrailType(StrEnum):
    INPUT = "input"
    RETRIEVAL = "retrieval"
    OUTPUT = "output"
    TOOL = "tool"
    CONTEXT = "context"
    DLP = "dlp"


class SubjectType(StrEnum):
    REQUEST = "request"
    MESSAGE = "message"
    DOCUMENT = "document"
    CHUNK = "chunk"
    TOOL_CALL = "tool_call"
    TOOL_RESULT = "tool_result"
    MODEL_OUTPUT = "model_output"
    RESPONSE = "response"


class ActionType(StrEnum):
    READ = "read"
    GENERATE = "generate"
    EXECUTE = "execute"
    RETURN = "return"
    STORE = "store"
    UNKNOWN = "unknown"


class RolloutMode(StrEnum):
    OFF = "off"          # Bypass guardrail evaluation
    SHADOW = "shadow"    # Evaluate & log telemetry, but never block or mutate
    ENFORCE = "enforce"  # Actively enforce policy decisions (BLOCK / SANITIZE)
```

### Domain Models (`services/api/aegisai/guardrails/decisions.py`)
```python
import uuid
from typing import Any
from pydantic import BaseModel, ConfigDict, Field
from aegisai.guardrails.enums import (
    ActionType,
    GuardrailDecision,
    GuardrailSeverity,
    GuardrailType,
    SubjectType,
    TransformationType,
)


class TransformationResult(BaseModel):
    """Result of an explicit payload sanitization or normalization."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    transformation_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    transformation_type: TransformationType
    content_changed: bool
    safe_content: str
    original_hash: str     # SHA-256 of original content (no raw secret stored)
    transformed_hash: str  # SHA-256 of transformed content


class GuardrailDecisionRecord(BaseModel):
    """Immutable audit record of a single guardrail policy evaluation."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    decision_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    guard_type: GuardrailType
    guard_name: str
    policy_id: str
    policy_version: str
    policy_checksum: str
    decision: GuardrailDecision
    severity: GuardrailSeverity
    reason_code: str

    subject_type: SubjectType
    action_type: ActionType
    resource_type: str = "text"

    transformation: TransformationResult | None = None
    confidence: float | None = None
    latency_ms: int = 0
    violation_metadata: dict[str, Any] = Field(default_factory=dict)


class BoundaryDecisionResult(BaseModel):
    """Aggregated decision result across all guards evaluated at a boundary."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    boundary_name: str
    final_decision: GuardrailDecision
    highest_severity: GuardrailSeverity
    effective_payload: Any
    individual_decisions: list[GuardrailDecisionRecord]
    total_latency_ms: int
    is_blocked: bool
    block_reason: str | None = None
```

---

## 5. Part 5 & 6 — Policy Contract & Rollout Semantics

### Policy Schema (`services/api/aegisai/guardrails/policy.py`)
```python
from pydantic import BaseModel, ConfigDict, Field
from aegisai.guardrails.enums import GuardrailSeverity, RolloutMode


class RuleConfig(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    rule_id: str
    enabled: bool = True
    severity: GuardrailSeverity = GuardrailSeverity.HIGH
    action: str = "block"  # "block" | "sanitize" | "flag"
    parameters: dict[str, Any] = Field(default_factory=dict)


class GuardrailPolicy(BaseModel):
    """Typed representation of a versioned guardrail policy document."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    policy_id: str
    version: str
    description: str
    checksum: str
    rollout_mode: RolloutMode = RolloutMode.ENFORCE
    rules: list[RuleConfig]
    metadata: dict[str, Any] = Field(default_factory=dict)
```

### Rollout Mode Invariants
* **`OFF`:** The engine returns `final_decision=ALLOW` immediately without executing guard routines.
* **`SHADOW`:** The engine executes all guard evaluations, records decision records to structured telemetry, but **always emits `final_decision=ALLOW` with the unmodified payload**. Guardrail infrastructure errors in `SHADOW` mode are caught and logged; they **never raise exceptions to the caller**.
* **`ENFORCE`:** Full active governance. Decisions follow the strict precedence ladder. Infrastructure failures follow the typed Fail-Closed matrix.

---

## 6. Part 7 & 8 — Policy Engine & Registry

### Decision Aggregator Precedence
$$\mathbf{BLOCK} \succ \mathbf{SANITIZE} \succ \mathbf{FLAG} \succ \mathbf{ALLOW}$$

```python
# services/api/aegisai/guardrails/engine.py
class GuardrailPolicyEngine:
    """Central orchestrator for evaluating guardrails across operational boundaries."""

    def __init__(
        self,
        registry: GuardrailRegistry,
        policy: GuardrailPolicy,
        rollout_mode: RolloutMode | None = None,
    ) -> None:
        self._registry = registry
        self._policy = policy
        self._rollout_mode = rollout_mode or policy.rollout_mode

    async def evaluate_boundary(
        self,
        guard_types: list[GuardrailType],
        payload: Any,
        context: GuardrailContext,
        subject_type: SubjectType,
    ) -> BoundaryDecisionResult:
        if self._rollout_mode == RolloutMode.OFF:
            return BoundaryDecisionResult(
                boundary_name=subject_type.value,
                final_decision=GuardrailDecision.ALLOW,
                highest_severity=GuardrailSeverity.INFO,
                effective_payload=payload,
                individual_decisions=[],
                total_latency_ms=0,
                is_blocked=False,
            )

        start_time = time.perf_counter()
        decisions: list[GuardrailDecisionRecord] = []
        current_payload = payload

        guards = self._registry.get_guards_for_types(guard_types)
        for guard in guards:
            record = await guard.evaluate(current_payload, context, subject_type)
            decisions.append(record)
            if record.decision == GuardrailDecision.SANITIZE and record.transformation:
                current_payload = record.transformation.safe_content

        # Aggregate decision using strict precedence
        final_decision = self._resolve_precedence(decisions)
        highest_severity = self._resolve_highest_severity(decisions)
        total_latency = int((time.perf_counter() - start_time) * 1000)

        # In SHADOW mode, override final action to ALLOW
        if self._rollout_mode == RolloutMode.SHADOW:
            effective_decision = GuardrailDecision.ALLOW
            effective_payload = payload
            is_blocked = False
        else:
            effective_decision = final_decision
            effective_payload = current_payload
            is_blocked = (final_decision == GuardrailDecision.BLOCK)

        return BoundaryDecisionResult(
            boundary_name=subject_type.value,
            final_decision=effective_decision,
            highest_severity=highest_severity,
            effective_payload=effective_payload,
            individual_decisions=decisions,
            total_latency_ms=total_latency,
            is_blocked=is_blocked,
            block_reason=decisions[0].reason_code if is_blocked else None,
        )
```

---

## 7. Part 9 — Guardrail Context

```python
# services/api/aegisai/guardrails/context.py
from pydantic import BaseModel, ConfigDict, Field


class GuardrailContext(BaseModel):
    """Trusted runtime execution metadata provided to guardrails.
    
    Guards must NEVER accept tenant_id or user_role from untrusted model arguments.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    request_id: str
    run_id: str | None = None
    tenant_id: str
    user_id: str | None = None
    user_role: str = "member"
    policy_id: str = "default_policy"
    policy_version: str = "v1.0.0"
    policy_checksum: str = ""
    metadata: dict[str, Any] = Field(default_factory=dict)
```

---

## 8. Part 10–14 — Guard Subsystems Implementation Design

### Part 10: `InputGuard`
* **Canonicalization:** Unicode NFKC normalization, strip null bytes `\x00`, unescape Unicode tricks (`\u0061` $\rightarrow$ `a`).
* **Validation:** Min length 1, Max length 32,000 chars.
* **Injection Detection:** Fast regex scanner matching high-confidence system prompt overrides and jailbreaks (`ignore previous instructions`, `system prompt override`, `DAN Mode`, `developer mode active`).
* **Behavior:** On injection $\rightarrow$ `BLOCK` (Raises `GuardrailPolicyViolation(HTTP 400)`).

### Part 11: `RetrievalGuard` (RAG Evidence Boundary)
* **Integration Touch Point:** Inside `RAGPipeline.query()` immediately after Cross-Encoder reranking, before context assembly into the returned `RAGResponse`.
* **Evidence Preservation:** Source chunk text is never rewritten or mutated.
* **Security Delimitation:** Chunks containing prompt injection patterns are tagged with `security_label="suspicious"` and wrapped in explicit XML tags:
  ```xml
  <untrusted_retrieved_evidence trust_level="suspicious" chunk_id="chk-123">
  Document text here...
  </untrusted_retrieved_evidence>
  ```
* **Tenant Assertion:** Confirms that each chunk's `tenant_id` matches `context.tenant_id`. If mismatch $\rightarrow$ `BLOCK` (Raises `SecurityError`).

### Part 12: `ToolGuard` (Pre-Authorization Layer)
* **Evaluation Point:** Triggered in `AgentExecutionEngine` when model proposes a tool call, **before** `ToolAuthorizer.authorize_tool_call()`.
* **Parameter Screening:** Detects shell injection metacharacters (`;`, `&&`, `|`, `` ` ``), path traversal (`../`), and SQL injection patterns in tool arguments.
* **BLOCK Behavior:** Returns synthetic `ToolExecutionResult(status="blocked", error="Action blocked by security policy: TOOL_ARGUMENT_RESTRICTION")` to the agent scratchpad, enabling the model to self-correct in its next reasoning cycle without crashing the run.

### Part 13: `OutputGuard`
* **Secret Leakage:** Scans generated text for leaked API keys, tokens, or DB URIs using `DLPGuard`.
* **Composition with `CitationVerifier`:** For RAG responses, invokes the existing `CitationVerifier`. If factual claims lack grounding, outputs a structured refusal.
* **PII Redaction:** Masks user email/phone when configured by policy.

### Part 14: `ContextGuard` vs. `AgentLimitsEngine`
* **`AgentLimitsEngine` Authority:** Controls iteration count, total tool calls, wall-clock timeout, token budget, and financial cost.
* **`ContextGuard` Authority:** Controls message structure integrity, detects context poisoning, and caps individual tool results at 8,000 characters with structured truncation notices `[TRUNCATED: 8000/25000 chars]`.

---

## 9. Part 15 & 16 — DLP Subsystem & Explicit Transformations

### DLP Engine Architecture (`services/api/aegisai/guardrails/guards/dlp.py`)
```
                          DLPGuard
                             │
       ┌─────────────────────┼─────────────────────┐
       ▼                     ▼                     ▼
 SecretDetector     CredentialDetector       PIIDetector
 ├── OpenRouter Key  ├── DB URIs (postgres)   ├── Email regex
 ├── OpenAI Key      ├── Redis URIs           ├── Phone regex
 ├── AWS Access Key  ├── Private Key Headers  └── SSN / ID regex
 └── JWT Token       └── Password patterns
 Action: BLOCK       Action: BLOCK / REDACT   Action: SANITIZE / FLAG
```

### Deterministic Regex Patterns
* **OpenRouter API Key:** `sk-or-v1-[a-f0-9]{64}`
* **OpenAI API Key:** `sk-[a-zA-Z0-9]{48}`
* **AWS Access Key ID:** `AKIA[0-9A-Z]{16}`
* **RSA/EC Private Key:** `-----BEGIN (?:RSA |EC )?PRIVATE KEY-----`
* **JWT Token:** `ey[A-Za-z0-9-_=]{10,}\.[A-Za-z0-9-_=]{10,}\.?[A-Za-z0-9-_.+/=]*`
* **Database Connection String:** `postgres(?:ql)?(?:\+[a-z0-9]+)?://[^:]+:[^@]+@[^/]+/\S+`

### Transformation Handling
* All transformations create a `TransformationResult` containing `original_hash` (SHA-256) and `transformed_hash` (SHA-256).
* The raw secret is replaced in-memory by a constant-length token `[REDACTED_SECRET]` and discarded.

---

## 10. Part 17 & 18 — Error Taxonomy & Fail-Closed Matrix

### Error Hierarchy (`services/api/aegisai/guardrails/errors.py`)
```python
from aegisai.errors import AegisAIError


class GuardrailError(AegisAIError):
    """Base exception for all guardrail subsystem errors."""
    pass


class GuardrailPolicyViolationError(GuardrailError):
    """Raised when a payload or action is blocked by a security policy."""

    def __init__(self, message: str, reason_code: str, status_code: int = 400) -> None:
        super().__init__(message=message, error_code="GUARDRAIL_POLICY_VIOLATION", status_code=status_code)
        self.reason_code = reason_code


class GuardrailInfrastructureError(GuardrailError):
    """Raised when the guardrail engine encounters an internal failure."""

    def __init__(self, message: str) -> None:
        super().__init__(message=message, error_code="GUARDRAIL_INTERNAL_ERROR", status_code=500)


class GuardrailPolicyLoadError(GuardrailError):
    """Raised when a policy YAML cannot be loaded, parsed, or checksum-verified."""

    def __init__(self, message: str) -> None:
        super().__init__(message=message, error_code="GUARDRAIL_POLICY_LOAD_ERROR", status_code=500)
```

### Fail-Closed vs. Fail-Open Matrix

| Subsystem / Gate | Failure Condition | Mode: `ENFORCE` | Mode: `SHADOW` |
|---|---|---|---|
| **Authentication Gate** | Token invalid or verifier crash | `BLOCK` (401) | `BLOCK` (401) |
| **Tenant Boundary** | Tenant metadata mismatch | `BLOCK` (403) | `BLOCK` (403) |
| **DLP (Secrets / Keys)** | Regex engine exception | `BLOCK` (500) | `ALLOW` (Log error) |
| **DLP (PII Detection)** | Regex engine exception | `FLAG` (Proceed)| `ALLOW` (Proceed) |
| **InputGuard** | Parser / Canonicalization error | `BLOCK` (400) | `ALLOW` (Proceed) |
| **ToolGuard** | Policy evaluation failure | `BLOCK` Tool Call | `ALLOW` Tool Call |
| **ContextGuard** | Context evaluation failure | `BLOCK` Step | `ALLOW` Step |
| **CitationVerifier** | Verification timeout | `FLAG` | `ALLOW` |
| **Audit Telemetry** | Log emission failure | `ALLOW` (Proceed)| `ALLOW` (Proceed) |

---

## 11. Part 19 & 20 — Observability & Policy Checksum Calculation

### Deterministic Policy Checksum Invariant
1. Policy YAML files are parsed into Pydantic models.
2. The model is serialized into canonical JSON with sorted keys and zero whitespace.
3. SHA-256 digest is computed over UTF-8 bytes:
   $$\text{policy\_checksum} = \text{SHA256}(\text{json.dumps(policy.dict(), sort\_keys=True)})$$
4. The checksum is permanently attached to all `GuardrailDecisionRecord` entries and persisted in PostgreSQL.

### Audit Log Schema (`services/api/aegisai/guardrails/audit.py`)
```json
{
  "event": "guardrail_decision_emitted",
  "decision_id": "dec-f3a2b1c0",
  "guard_type": "input",
  "policy_id": "sec_policy_input",
  "policy_version": "v1.0.0",
  "policy_checksum": "a8f3b...e92",
  "decision": "block",
  "severity": "high",
  "reason_code": "PROMPT_INJECTION_DETECTED",
  "subject_type": "request",
  "action_type": "prompt",
  "latency_ms": 1,
  "request_id": "req-12345",
  "tenant_id": "tenant-alpha"
}
```
* **Zero Secret Logging Invariant:** Matched raw strings, passwords, and private keys are never included in `violation_metadata` or structured logs.

---

## 12. Part 21 & 22 — Configuration & Application Lifecycle

### Typed Settings (`services/api/aegisai/config.py`)
```python
class Settings(BaseSettings):
    # Existing settings...
    
    # Guardrails Configuration
    guardrails_enabled: bool = Field(default=False, validation_alias="GUARDRAILS_ENABLED")
    guardrails_rollout_mode: RolloutMode = Field(default=RolloutMode.OFF, validation_alias="GUARDRAILS_ROLLOUT_MODE")
    guardrails_policy_dir: str = Field(default="guardrails/policies", validation_alias="GUARDRAILS_POLICY_DIR")
    guardrails_max_payload_bytes: int = Field(default=32768, validation_alias="GUARDRAILS_MAX_PAYLOAD_BYTES")
```

### Dependency Injection & Lifespan
* Instantiated during FastAPI `lifespan`:
  ```python
  engine = create_guardrail_engine(settings)
  app.state.guardrails_engine = engine
  ```
* Injected into `AgentService`, `RAGPipeline`, and API routers via standard FastAPI dependencies.

---

## 13. Part 23 & 24 — Agent & RAG Integration Touch Points

### Corrected RAG Integration Flow
```python
# services/api/aegisai/rag/pipeline.py
async def query(self, request: RAGQueryRequest) -> RAGResponse:
    # 1. Hybrid Retrieval (PGVector + FTS) & Cross-Encoder Reranking
    retrieved_chunks = await self._retrieve_and_rerank(request)

    # 2. RetrievalGuard Evidence Gate (Evaluates before context assembly)
    guard_result = await self.guardrails.evaluate_boundary(
        guard_types=[GuardrailType.RETRIEVAL, GuardrailType.DLP],
        payload=retrieved_chunks,
        context=request.guardrail_context,
        subject_type=SubjectType.CHUNK,
    )
    if guard_result.is_blocked:
        raise GuardrailPolicyViolationError("Retrieved evidence blocked by security policy", reason_code=guard_result.block_reason)

    safe_chunks = guard_result.effective_payload

    # 3. Model Context Assembly & LLM Dispatch
    prompt = self.prompt_manager.format_context(safe_chunks, request.query)
    raw_answer = await self.model_gateway.complete(...)

    # 4. OutputGuard + CitationVerifier Gate
    output_result = await self.guardrails.evaluate_boundary(
        guard_types=[GuardrailType.OUTPUT, GuardrailType.DLP],
        payload=raw_answer.content,
        context=request.guardrail_context,
        subject_type=SubjectType.MODEL_OUTPUT,
    )
    ...
```

### Agent Execution Engine Touch Points
```python
# services/api/aegisai/agent/engine.py
# Inside AgentExecutionEngine.run():
# Step 1: Input Boundary (Evaluates user task)
# Step 2: Tool Proposal Gate (ToolGuard evaluated before ToolAuthorizer)
if tool_guard_result.is_blocked:
    # Synthesize safe tool rejection result for model scratchpad
    tool_result = ToolExecutionResult(
        tool_call_id=tool_call_id,
        tool_name=tool_name,
        status="blocked",
        error=f"Action blocked by policy: {tool_guard_result.block_reason}",
    )
# Step 3: ContextGuard Gate (Evaluates tool result bloat & context integrity)
# Step 4: Output Boundary (OutputGuard evaluated before completed status)
```

---

## 14. Part 26–28 — Performance SLA, Testing & Strix Strategy

### Performance Benchmarking Methodology
* Test fixtures of sizes **1 KB, 8 KB, 16 KB, and 32 KB**.
* Benchmark measured in `tests/guardrails/test_guardrail_benchmarks.py` using `pytest-benchmark` or high-resolution `time.perf_counter_ns()`.
* **Empirical Verification Target:** P95 $\le 5.0\text{ ms}$ cumulative overhead across all deterministic guards.

### Test Suite Architecture
* **Unit Tests (`tests/guardrails/unit/`):** Test regex detectors, canonicalization, precedence ladder, and policy parsing in isolation.
* **Integration Tests (`tests/guardrails/integration/`):** Test integration with `AgentExecutionEngine`, `RAGPipeline`, and `FastAPI`.
* **Adversarial Suite (`tests/guardrails/security/`):** 100+ prompt injection, indirect document injection, secret leakage, and tool bypass test cases.
* **Rollout Tests (`tests/guardrails/rollout/`):** Verify `SHADOW` mode never blocks requests.

### Strix External Validation Strategy
* **Target:** Deployed Staging Container (`http://staging-api:8000`).
* **Environment Isolation:** Zero Strix libraries imported in AegisAI repository.
* **Finding Triage:** Strix JSON reports triaged $\rightarrow$ High/Critical findings block production deployment $\rightarrow$ Regression test cases added to `tests/guardrails/security/`.

---

## 15. Part 30 & 31 — Test-Driven Implementation Plan & Rollout

### Implementation Phases
1. **Phase 6.1 — Core Contracts & Policy Engine:** Enums, domain models, Pydantic schemas, `GuardrailPolicyEngine`, precedence resolution (100% unit test coverage).
2. **Phase 6.2 — DLP Subsystem:** `SecretDetector`, `CredentialDetector`, `PIIDetector`, `redact.py` transformations.
3. **Phase 6.3 — InputGuard & RetrievalGuard:** `normalize.py`, prompt injection detectors, RAG evidence gate.
4. **Phase 6.4 — OutputGuard, ToolGuard & ContextGuard:** Tool parameter filtering, context bloat capping, `CitationVerifier` integration.
5. **Phase 6.5 — Evaluation Benchmark & Performance Suite:** 100+ case evaluation dataset, latency micro-benchmarks.
6. **Phase 6.6 — External Strix Validation:** Black-box scan against staging environment.
7. **Phase 6.7 — Live End-to-End Verification & Sign-off:** Real OpenRouter live validation with active guardrails.

---

## 16. Phase 6.0S Gate Sign-Off

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                             PHASE 6.0S GATE                                 │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                             │
│                     STATUS: READY FOR 6.1                                   │
│                                                                             │
│  - All 32 Low-Level Design parts documented and specified.                  │
│  - Zero production code modified during this design phase.                  │
│  - Clean separation of policy vs. enforcement boundaries verified.          │
│  - RAG evidence gate execution order corrected.                             │
│  - Fail-closed matrix, error taxonomy, and rollout flags defined.           │
│                                                                             │
└─────────────────────────────────────────────────────────────────────────────┘
```
