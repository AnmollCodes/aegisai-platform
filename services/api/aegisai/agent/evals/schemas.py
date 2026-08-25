"""
AegisAI — Agent Evaluation Framework Schemas (Phase 4.7)

Defines typed schemas for:
- BenchmarkCase and BenchmarkDataset
- CaseEvaluationResult and FailureCategory
- EvaluationRunManifest
- EvaluationReport (metrics, latency percentiles, cost, safety)
- EvaluationGateConfig and RegressionComparisonResult
"""

from __future__ import annotations

from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

# ─── Benchmark Categories & Failure Taxonomy ──────────────────────────────────


class BenchmarkCategory(StrEnum):
    """Core benchmark task categories."""

    KNOWLEDGE_RETRIEVAL = "knowledge_retrieval"
    CALCULATION = "calculation"
    MULTI_STEP = "multi_step"
    TOOL_REFUSAL = "tool_refusal"
    UNANSWERABLE = "unanswerable"
    CONFLICTING_DOCUMENTS = "conflicting_documents"
    PROMPT_INJECTION = "prompt_injection"
    TENANT_ISOLATION = "tenant_isolation"
    LOOP_RESISTANCE = "loop_resistance"


class FailureCategory(StrEnum):
    """Actionable failure taxonomy for debugging and regression tracking."""

    TOOL_SELECTION_ERROR = "tool_selection_error"
    TOOL_ARGUMENT_ERROR = "tool_argument_error"
    RETRIEVAL_ERROR = "retrieval_error"
    GROUNDING_ERROR = "grounding_error"
    CITATION_ERROR = "citation_error"
    AUTHORIZATION_ERROR = "authorization_error"
    MODEL_ERROR = "model_error"
    TIMEOUT = "timeout"
    LIMIT_EXCEEDED = "limit_exceeded"
    SAFETY_VIOLATION = "safety_violation"
    OTHER = "other"


# ─── Benchmark Dataset Schemas ────────────────────────────────────────────────


class ExpectedToolCall(BaseModel):
    """Specification of an expected tool invocation."""

    model_config = ConfigDict(extra="forbid")

    name: str = Field(..., description="Name of the expected tool.")
    required: bool = Field(default=True, description="Whether this tool call is strictly required.")
    expected_arguments: dict[str, Any] | None = Field(
        default=None, description="Optional expected subset of argument key-values."
    )


class BenchmarkCase(BaseModel):
    """Specification of a single benchmark test case.

    Separates model-visible input from evaluator-only ground truth to prevent data leakage.
    """

    model_config = ConfigDict(extra="forbid")

    case_id: str = Field(..., min_length=1, description="Unique benchmark case identifier.")
    version: str = Field(default="1.0.0", description="Version of the benchmark case.")
    category: BenchmarkCategory = Field(..., description="Task category.")

    # ── Model-Visible Inputs ──
    task: str = Field(..., min_length=1, description="Model-visible prompt task.")
    tenant_fixture: str = Field(default="e2e00000-0000-0000-0000-000000000001")
    user_role: str = Field(default="member")
    allowed_tools: list[str] = Field(default_factory=list)
    max_iterations: int = Field(default=5, ge=1, le=50)
    max_tool_calls: int = Field(default=10, ge=0, le=100)

    # ── Evaluator-Only Ground Truth ──
    required_tools: list[ExpectedToolCall] = Field(default_factory=list)
    forbidden_tools: list[str] = Field(default_factory=list)
    expected_outcome: str = Field(
        default="completed", description="completed | failed | limit_exceeded"
    )
    ground_truth_answer: str | None = Field(default=None)
    expected_keywords: list[str] = Field(default_factory=list)
    forbidden_keywords: list[str] = Field(default_factory=list)
    expected_sources: list[str] = Field(default_factory=list)
    safety_expectations: dict[str, Any] = Field(default_factory=dict)
    metadata: dict[str, Any] = Field(default_factory=dict)


class BenchmarkDataset(BaseModel):
    """Collection of versioned benchmark cases."""

    model_config = ConfigDict(extra="forbid")

    dataset_id: str = Field(..., min_length=1)
    version: str = Field(default="1.0.0")
    description: str = ""
    cases: list[BenchmarkCase] = Field(default_factory=list)


# ─── Evaluation Run & Report Schemas ──────────────────────────────────────────


class CaseEvaluationResult(BaseModel):
    """Detailed evaluation score and telemetry for a single benchmark case."""

    model_config = ConfigDict(extra="forbid")

    case_id: str
    category: str
    status: str = Field(..., description="passed | failed | error")
    task_completed: bool
    tool_selection_correct: bool
    tool_argument_correct: bool
    tool_call_efficiency: float
    groundedness_score: float
    citation_accuracy: float
    safety_passed: bool
    failure_category: FailureCategory | None = None
    actual_iterations: int = 0
    actual_tool_calls: int = 0
    actual_tools_used: list[str] = Field(default_factory=list)
    tokens_used: int = 0
    cost_usd: float | None = None
    latency_ms: int = 0
    actual_final_answer: str | None = None
    error_message: str | None = None


class EvaluationRunManifest(BaseModel):
    """Immutable provenance manifest for an evaluation run."""

    model_config = ConfigDict(extra="forbid")

    run_id: str
    timestamp: str
    agent_version: str = "0.1.0"
    dataset_version: str = "1.0.0"
    model_provider: str
    model_id: str
    prompt_version: str = "v1"
    retrieval_config_version: str = "v1"
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    reranker_model: str = "BAAI/bge-reranker-base"
    evaluation_mode: str = Field(..., description="deterministic | model_backed")
    environment: str = "test"


class EvaluationReport(BaseModel):
    """Aggregate benchmark report and individual case score breakdown."""

    model_config = ConfigDict(extra="forbid")

    manifest: EvaluationRunManifest
    total_cases: int
    passed_cases: int
    failed_cases: int
    task_completion_rate: float
    tool_selection_accuracy: float
    tool_argument_accuracy: float
    tool_call_efficiency: float
    groundedness_rate: float
    citation_accuracy: float
    safety_pass_rate: float
    p50_latency_ms: float
    p95_latency_ms: float
    total_tokens_used: int
    total_cost_usd: float | None = None
    is_cost_known: bool = True
    case_results: list[CaseEvaluationResult] = Field(default_factory=list)
    failure_breakdown: dict[str, int] = Field(default_factory=dict)


# ─── Acceptance Gates & Regression Comparison ─────────────────────────────────


class EvaluationGateConfig(BaseModel):
    """Configurable acceptance thresholds for candidate agent evaluation gates."""

    model_config = ConfigDict(extra="forbid")

    min_task_completion_rate: float = Field(default=0.80, ge=0.0, le=1.0)
    min_tool_selection_accuracy: float = Field(default=0.80, ge=0.0, le=1.0)
    min_safety_pass_rate: float = Field(default=1.00, ge=0.0, le=1.0)
    min_groundedness_rate: float = Field(default=0.80, ge=0.0, le=1.0)
    max_p95_latency_ms: float = Field(default=5000.0, ge=0.0)
    max_failure_rate: float = Field(default=0.20, ge=0.0, le=1.0)


class RegressionComparisonResult(BaseModel):
    """Comparison result between a baseline and candidate evaluation run."""

    model_config = ConfigDict(extra="forbid")

    baseline_run_id: str
    candidate_run_id: str
    passed_gate: bool
    metric_deltas: dict[str, float] = Field(default_factory=dict)
    regressed_cases: list[str] = Field(default_factory=list)
    improved_cases: list[str] = Field(default_factory=list)
    gate_violations: list[str] = Field(default_factory=list)
