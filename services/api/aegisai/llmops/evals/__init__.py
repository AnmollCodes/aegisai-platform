"""
AegisAI — LLMOps Experiments & Evaluations Package

Provides immutable experiment variant binding, dataset manifests, multi-dimensional metric
aggregators, declarative gate policies, variant comparisons, and evaluation execution.
"""

from __future__ import annotations

from aegisai.llmops.evals.comparison import VariantComparator
from aegisai.llmops.evals.contracts import (
    CaseStatus,
    DatasetCaseRecord,
    DatasetVersionManifest,
    EvaluationCaseResultRecord,
    EvaluationGatePolicyRecord,
    EvaluationMode,
    EvaluationReproducibilityManifest,
    EvaluationRunRecord,
    EvaluationRunStatus,
    ExperimentRecord,
    ExperimentStatus,
    ExperimentVariantRecord,
    GateDecision,
    GateEvaluationResult,
    GatePolicyThreshold,
    MetricComparisonResult,
    MetricDimension,
    MetricDirection,
    TypedMetricRecord,
    VariantComparisonResult,
    VariantRole,
    compute_dataset_checksum,
    compute_gate_policy_checksum,
    compute_variant_checksum,
)
from aegisai.llmops.evals.gate import EvaluationGateEvaluator
from aegisai.llmops.evals.repository import LLMOpsEvaluationRepository
from aegisai.llmops.evals.runner import (
    DeterministicEvaluator,
    EvaluationRunner,
    get_runtime_commit_sha,
)

__all__ = [
    "CaseStatus",
    "DatasetCaseRecord",
    "DatasetVersionManifest",
    "DeterministicEvaluator",
    "EvaluationCaseResultRecord",
    "EvaluationGateEvaluator",
    "EvaluationGatePolicyRecord",
    "EvaluationMode",
    "EvaluationReproducibilityManifest",
    "EvaluationRunRecord",
    "EvaluationRunStatus",
    "EvaluationRunner",
    "ExperimentRecord",
    "ExperimentStatus",
    "ExperimentVariantRecord",
    "GateDecision",
    "GateEvaluationResult",
    "GatePolicyThreshold",
    "LLMOpsEvaluationRepository",
    "MetricComparisonResult",
    "MetricDimension",
    "MetricDirection",
    "TypedMetricRecord",
    "VariantComparator",
    "VariantComparisonResult",
    "VariantRole",
    "compute_dataset_checksum",
    "compute_gate_policy_checksum",
    "compute_variant_checksum",
    "get_runtime_commit_sha",
]
