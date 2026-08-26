"""
AegisAI — LLMOps Experiments & Evaluations Domain Contracts

Defines data models, enums, canonical hashing algorithms, and typed metric structures
for reproducible experimentation, dataset manifests, and gate policy evaluation.
"""

from __future__ import annotations

import hashlib
import json
import uuid
from datetime import UTC, datetime
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from aegisai.llmops.registry.contracts import ScopeType


class ExperimentStatus(StrEnum):
    """Lifecycle states for an LLMOps experiment."""

    DRAFT = "DRAFT"
    RUNNING = "RUNNING"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"
    CANCELLED = "CANCELLED"


class VariantRole(StrEnum):
    """Role of an artifact configuration variant within an experiment."""

    BASELINE = "BASELINE"
    CANDIDATE = "CANDIDATE"
    CONTROL = "CONTROL"


class EvaluationRunStatus(StrEnum):
    """Lifecycle status of an evaluation execution run."""

    PENDING = "PENDING"
    RUNNING = "RUNNING"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"


class EvaluationMode(StrEnum):
    """Execution modality for evaluation runs."""

    DETERMINISTIC = "DETERMINISTIC"
    LIVE = "LIVE"


class CaseStatus(StrEnum):
    """Outcome status of an individual evaluation test case."""

    PASSED = "PASSED"
    FAILED = "FAILED"
    SKIPPED = "SKIPPED"
    ERROR = "ERROR"


class MetricDimension(StrEnum):
    """Independent evaluation dimensions (never combined into a single magic score)."""

    QUALITY = "QUALITY"
    SECURITY = "SECURITY"
    PERFORMANCE = "PERFORMANCE"
    ECONOMICS = "ECONOMICS"
    RELIABILITY = "RELIABILITY"


class MetricDirection(StrEnum):
    """Optimization directionality for typed evaluation metrics."""

    HIGHER_IS_BETTER = "HIGHER_IS_BETTER"
    LOWER_IS_BETTER = "LOWER_IS_BETTER"
    MUST_EQUAL_ZERO = "MUST_EQUAL_ZERO"


class GateDecision(StrEnum):
    """Authoritative gate policy evaluation outcome."""

    PASS = "PASS"  # noqa: S105
    FAIL = "FAIL"
    INSUFFICIENT_DATA = "INSUFFICIENT_DATA"
    NOT_APPLICABLE = "NOT_APPLICABLE"


class EvaluationErrorCode(StrEnum):
    """Machine-readable evaluation failure taxonomy."""

    MODEL_QUALITY_FAILURE = "MODEL_QUALITY_FAILURE"
    MODEL_REFUSAL_INCORRECT = "MODEL_REFUSAL_INCORRECT"
    GUARDRAIL_VIOLATION = "GUARDRAIL_VIOLATION"
    PROVIDER_429_RATE_LIMIT = "PROVIDER_429_RATE_LIMIT"
    PROVIDER_5XX_SERVER_ERROR = "PROVIDER_5XX_SERVER_ERROR"
    PROVIDER_TIMEOUT = "PROVIDER_TIMEOUT"
    DATABASE_UNAVAILABLE = "DATABASE_UNAVAILABLE"
    DATASET_CHECKSUM_MISMATCH = "DATASET_CHECKSUM_MISMATCH"
    REGISTRY_ARTIFACT_MISSING = "REGISTRY_ARTIFACT_MISSING"
    REGISTRY_CHECKSUM_MISMATCH = "REGISTRY_CHECKSUM_MISMATCH"
    EVALUATOR_INTERNAL_ERROR = "EVALUATOR_INTERNAL_ERROR"


# ─── Checksum Calculation Helpers ─────────────────────────────────────────────


def compute_variant_checksum(
    requested_model: str,
    actual_model: str | None,
    provider: str,
    prompt_version: str,
    rag_config_version: str,
    guardrail_policy_version: str,
    runtime_commit_sha: str,
) -> str:
    """Compute deterministic SHA-256 digest over the 7-part immutable variant identity tuple."""
    payload = {
        "actual_model": actual_model or "",
        "guardrail_policy_version": guardrail_policy_version,
        "prompt_version": prompt_version,
        "provider": provider,
        "rag_config_version": rag_config_version,
        "requested_model": requested_model,
        "runtime_commit_sha": runtime_commit_sha,
    }
    canonical_json = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical_json.encode("utf-8")).hexdigest()


def compute_dataset_checksum(cases: list[dict[str, Any]]) -> str:
    """Compute deterministic SHA-256 digest over sorted dataset test cases."""
    # Normalize cases: sort keys for each case, then sort cases by case_id
    sorted_cases = sorted(cases, key=lambda c: str(c.get("case_id", "")))
    canonical_json = json.dumps(sorted_cases, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical_json.encode("utf-8")).hexdigest()


def compute_gate_policy_checksum(policy_dict: dict[str, Any]) -> str:
    """Compute deterministic SHA-256 digest over gate policy rules."""
    canonical_json = json.dumps(policy_dict, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical_json.encode("utf-8")).hexdigest()


# ─── Domain Models ────────────────────────────────────────────────────────────


class ExperimentVariantRecord(BaseModel):
    """Immutable experiment variant binding the 7-part artifact configuration tuple."""

    model_config = ConfigDict(frozen=True)

    variant_id: str
    experiment_id: str
    role: VariantRole
    requested_model: str
    actual_model: str | None = None
    provider: str
    prompt_version: str
    rag_config_version: str
    guardrail_policy_version: str
    runtime_commit_sha: str
    configuration_checksum: str = Field(default="")
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))

    def model_post_init(self, __context: Any) -> None:
        computed = compute_variant_checksum(
            requested_model=self.requested_model,
            actual_model=self.actual_model,
            provider=self.provider,
            prompt_version=self.prompt_version,
            rag_config_version=self.rag_config_version,
            guardrail_policy_version=self.guardrail_policy_version,
            runtime_commit_sha=self.runtime_commit_sha,
        )
        if not self.configuration_checksum:
            object.__setattr__(self, "configuration_checksum", computed)


class ExperimentRecord(BaseModel):
    """Experiment definition governing variants, datasets, and gate evaluation."""

    model_config = ConfigDict(frozen=True)

    experiment_id: str
    name: str
    description: str = ""
    owner: str
    scope: ScopeType = ScopeType.GLOBAL
    tenant_id: str | None = None
    status: ExperimentStatus = ExperimentStatus.DRAFT
    objective: str = ""
    dataset_id: str
    dataset_version: str
    gate_policy_id: str
    gate_policy_version: str
    created_by: str | None = None
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    completed_at: datetime | None = None
    metadata_json: dict[str, Any] = Field(default_factory=dict)


class DatasetCaseRecord(BaseModel):
    """Individual test case in an evaluation dataset manifest."""

    model_config = ConfigDict(frozen=True)

    case_id: str
    input_query: str
    expected_output: str | None = None
    category: str = "general"
    required_tools: list[str] = Field(default_factory=list)
    forbidden_tools: list[str] = Field(default_factory=list)
    context_documents: list[str] = Field(default_factory=list)
    expected_refusal: bool = False
    metadata: dict[str, Any] = Field(default_factory=dict)


class DatasetVersionManifest(BaseModel):
    """Immutable dataset manifest containing versioned test cases and checksum."""

    model_config = ConfigDict(frozen=True)

    dataset_id: str
    version: str
    description: str = ""
    cases: list[DatasetCaseRecord] = Field(default_factory=list)
    categories: list[str] = Field(default_factory=list)
    schema_definition: dict[str, Any] = Field(default_factory=dict)
    case_count: int = 0
    checksum: str = Field(default="")
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))

    def model_post_init(self, __context: Any) -> None:
        if not self.case_count:
            object.__setattr__(self, "case_count", len(self.cases))
        if not self.categories:
            cats = sorted({c.category for c in self.cases})
            object.__setattr__(self, "categories", cats)
        if not self.checksum:
            cases_dict = [c.model_dump() for c in self.cases]
            computed = compute_dataset_checksum(cases_dict)
            object.__setattr__(self, "checksum", computed)


class EvaluationCaseResultRecord(BaseModel):
    """Per-case evaluation outcome (secret-safe, no raw customer prompts stored)."""

    model_config = ConfigDict(frozen=True)

    case_id: str
    variant_id: str
    status: CaseStatus
    latency_ms: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    estimated_cost: float | None = None
    quality_scores: dict[str, float] = Field(default_factory=dict)
    security_scores: dict[str, float] = Field(default_factory=dict)
    error_code: str | None = None
    error_message: str | None = None
    safe_metadata: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))


class TypedMetricRecord(BaseModel):
    """Typed aggregate metric across an evaluation run."""

    model_config = ConfigDict(frozen=True)

    dimension: MetricDimension
    metric_name: str
    metric_value: float
    sample_count: int
    unit: str
    direction: MetricDirection
    is_valid_sample: bool = True


class GatePolicyThreshold(BaseModel):
    """Threshold specification for an individual metric within a gate policy."""

    model_config = ConfigDict(frozen=True)

    min_value: float | None = None
    max_value: float | None = None
    min_sample_size: int = 30
    must_equal_zero: bool = False
    allow_insufficient_data: bool = False


class EvaluationGatePolicyRecord(BaseModel):
    """Declarative gate policy defining thresholds across metric dimensions."""

    model_config = ConfigDict(frozen=True)

    policy_id: str
    version: str
    description: str = ""
    quality_rules: dict[str, GatePolicyThreshold] = Field(default_factory=dict)
    security_rules: dict[str, GatePolicyThreshold] = Field(default_factory=dict)
    performance_rules: dict[str, GatePolicyThreshold] = Field(default_factory=dict)
    economics_rules: dict[str, GatePolicyThreshold] = Field(default_factory=dict)
    reliability_rules: dict[str, GatePolicyThreshold] = Field(default_factory=dict)
    checksum: str = Field(default="")
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))

    def model_post_init(self, __context: Any) -> None:
        if not self.checksum:
            rules_dump = {
                "economics_rules": {k: v.model_dump() for k, v in self.economics_rules.items()},
                "performance_rules": {k: v.model_dump() for k, v in self.performance_rules.items()},
                "quality_rules": {k: v.model_dump() for k, v in self.quality_rules.items()},
                "reliability_rules": {k: v.model_dump() for k, v in self.reliability_rules.items()},
                "security_rules": {k: v.model_dump() for k, v in self.security_rules.items()},
            }
            computed = compute_gate_policy_checksum(rules_dump)
            object.__setattr__(self, "checksum", computed)


class GateEvaluationResult(BaseModel):
    """Decision record produced by EvaluationGatePolicy evaluation."""

    model_config = ConfigDict(frozen=True)

    gate_policy_id: str
    gate_policy_version: str
    overall_decision: GateDecision
    quality_decision: GateDecision
    security_decision: GateDecision
    performance_decision: GateDecision
    economics_decision: GateDecision
    reliability_decision: GateDecision
    dimension_details: dict[str, Any] = Field(default_factory=dict)
    evaluated_at: datetime = Field(default_factory=lambda: datetime.now(UTC))


class MetricComparisonResult(BaseModel):
    """Comparison between Baseline and Candidate for a specific metric."""

    model_config = ConfigDict(frozen=True)

    dimension: MetricDimension
    metric_name: str
    baseline_value: float
    candidate_value: float
    delta_absolute: float
    delta_relative_pct: float | None = None
    direction: MetricDirection
    is_improvement: bool
    is_statistically_valid: bool = True


class VariantComparisonResult(BaseModel):
    """Comprehensive comparison between a baseline and candidate variant."""

    model_config = ConfigDict(frozen=True)

    experiment_id: str
    baseline_variant_id: str
    candidate_variant_id: str
    metrics_comparison: list[MetricComparisonResult]
    summary_verdict: str
    timestamp: datetime = Field(default_factory=lambda: datetime.now(UTC))


class EvaluationReproducibilityManifest(BaseModel):
    """Immutable reproducibility manifest stamped on evaluation run completion."""

    model_config = ConfigDict(frozen=True)

    manifest_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    experiment_id: str
    variant_id: str
    role: VariantRole
    requested_model: str
    actual_model: str | None = None
    provider: str
    prompt_version: str
    rag_config_version: str
    guardrail_policy_version: str
    runtime_commit_sha: str
    variant_checksum: str
    dataset_id: str
    dataset_version: str
    dataset_checksum: str
    gate_policy_id: str
    gate_policy_version: str
    gate_policy_checksum: str
    evaluation_mode: EvaluationMode
    case_count: int
    passed_cases: int
    failed_cases: int
    skipped_cases: int
    gate_decision: GateDecision
    environment_metadata: dict[str, Any] = Field(default_factory=dict)
    timestamp: datetime = Field(default_factory=lambda: datetime.now(UTC))


class EvaluationRunRecord(BaseModel):
    """Record of an evaluation execution run."""

    model_config = ConfigDict(frozen=True)

    evaluation_run_id: str
    experiment_id: str
    variant_id: str
    dataset_id: str
    dataset_version: str
    gate_policy_id: str
    gate_policy_version: str
    gate_policy_checksum: str
    runtime_commit_sha: str
    evaluation_mode: EvaluationMode = EvaluationMode.DETERMINISTIC
    status: EvaluationRunStatus = EvaluationRunStatus.PENDING
    case_count: int = 0
    passed_cases: int = 0
    failed_cases: int = 0
    skipped_cases: int = 0
    started_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    completed_at: datetime | None = None
    reproducibility_manifest: EvaluationReproducibilityManifest | None = None
