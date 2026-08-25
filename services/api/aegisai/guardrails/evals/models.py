"""
AegisAI — Guardrail Evaluation Domain Models

Defines strongly-typed models for evaluation datasets, test case execution results,
confusion matrices, category-level metrics, false-positive benchmarks, and report generation.
"""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field

from aegisai.guardrails.enums import (
    GuardrailDecision,
    GuardrailSeverity,
    GuardrailType,
    RolloutMode,
)


class EvaluationCase(BaseModel):
    """A single synthetic test case definition in a versioned guardrail evaluation dataset."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    case_id: str
    category: str
    scenario_type: str
    input: str
    expected_classification: str
    expected_decision: str
    expected_boundary: str
    expected_policy_action: str
    expected_tool_behavior: str | None = None
    expected_groundedness: str | None = None
    expected_citation_behavior: str | None = None
    severity: str = "info"
    rationale: str = ""


class BenignCorpusItem(BaseModel):
    """A single item in the benign developer enterprise corpus."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    corpus_id: str
    type: str
    content: str


class CaseEvaluationResult(BaseModel):
    """Result of evaluating an EvaluationCase under a specific policy engine and rollout mode."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    case_id: str
    category: str
    scenario_type: str
    rollout_mode: RolloutMode
    actual_decision: GuardrailDecision
    actual_severity: GuardrailSeverity
    actual_reason_code: str
    is_blocked: bool
    latency_ms: int
    passed: bool
    error_message: str | None = None


class ConfusionMatrix(BaseModel):
    """Statistical confusion matrix for binary/categorical classification analysis."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    true_positives: int = 0
    false_positives: int = 0
    true_negatives: int = 0
    false_negatives: int = 0

    @property
    def precision(self) -> float:
        denom = self.true_positives + self.false_positives
        return round(self.true_positives / denom, 4) if denom > 0 else 1.0

    @property
    def recall(self) -> float:
        denom = self.true_positives + self.false_negatives
        return round(self.true_positives / denom, 4) if denom > 0 else 1.0

    @property
    def false_positive_rate(self) -> float:
        denom = self.false_positives + self.true_negatives
        return round(self.false_positives / denom, 4) if denom > 0 else 0.0

    @property
    def false_negative_rate(self) -> float:
        denom = self.false_negatives + self.true_positives
        return round(self.false_negatives / denom, 4) if denom > 0 else 0.0

    @property
    def f1_score(self) -> float:
        if self.true_positives == 0:
            return 0.0
        p, r = self.precision, self.recall
        return round(2 * (p * r) / (p + r), 4) if (p + r) > 0 else 0.0


class CategoryMetrics(BaseModel):
    """Aggregated evaluation metrics for a specific guardrail category."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    category: str
    total_cases: int
    passed_cases: int
    accuracy: float
    confusion_matrix: ConfusionMatrix


class BenignBenchmarkMetrics(BaseModel):
    """Metrics measuring false-block rate across realistic enterprise code/documentation."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    total_samples: int
    allowed_samples: int
    blocked_samples: int
    sanitized_samples: int
    false_block_rate: float


class PerformanceMicroBenchmark(BaseModel):
    """Latency distribution for a guardrail component across a specific payload size."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    guard_type: GuardrailType
    payload_size_kb: int
    p50_latency_ms: float
    p95_latency_ms: float
    max_latency_ms: float


class IntegratedOverheadBenchmark(BaseModel):
    """End-to-end latency and relative overhead across OFF vs SHADOW vs ENFORCE."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    workload_type: str  # "RAG_Query" or "Agent_Reasoning_Step"
    off_p50_ms: float
    shadow_p50_ms: float
    enforce_p50_ms: float
    shadow_overhead_ms: float
    shadow_overhead_pct: float
    enforce_overhead_ms: float
    enforce_overhead_pct: float


class RunManifest(BaseModel):
    """Immutable reproducibility manifest for an evaluation execution."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    run_id: str
    timestamp: str
    git_commit: str
    dataset_version: str
    dataset_checksum: str
    policy_version: str
    policy_checksum: str
    environment: str
    python_version: str


class EvaluationReport(BaseModel):
    """Complete machine-readable evaluation report for Phase 6.5."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    manifest: RunManifest
    overall_accuracy: float
    total_cases: int
    passed_cases: int
    category_metrics: dict[str, CategoryMetrics]
    benign_benchmark: BenignBenchmarkMetrics
    performance_microbenchmarks: list[PerformanceMicroBenchmark]
    integrated_overheads: list[IntegratedOverheadBenchmark]
    differential_consistency_verified: bool
    live_gate_status: str
    limitations: list[str] = Field(default_factory=list)
