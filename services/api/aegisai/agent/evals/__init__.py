"""
AegisAI — Agent Evaluation Framework (Phase 4.7)

Exports:
- BenchmarkCase, BenchmarkDataset, BenchmarkCategory, FailureCategory
- CaseEvaluationResult, EvaluationRunManifest, EvaluationReport
- EvaluationGateConfig, RegressionComparisonResult
- MetricsCalculator
- load_benchmark_dataset, check_prompt_for_gold_leakage
- AgentEvaluationRunner
- RegressionComparator
- LLMJudge, JudgeEvaluationResult
"""

from aegisai.agent.evals.comparator import RegressionComparator
from aegisai.agent.evals.dataset import check_prompt_for_gold_leakage, load_benchmark_dataset
from aegisai.agent.evals.judge import JudgeEvaluationResult, LLMJudge
from aegisai.agent.evals.metrics import MetricsCalculator
from aegisai.agent.evals.runner import AgentEvaluationRunner
from aegisai.agent.evals.schemas import (
    BenchmarkCase,
    BenchmarkCategory,
    BenchmarkDataset,
    CaseEvaluationResult,
    EvaluationGateConfig,
    EvaluationReport,
    EvaluationRunManifest,
    ExpectedToolCall,
    FailureCategory,
    RegressionComparisonResult,
)

__all__ = [
    "AgentEvaluationRunner",
    "BenchmarkCase",
    "BenchmarkCategory",
    "BenchmarkDataset",
    "CaseEvaluationResult",
    "EvaluationGateConfig",
    "EvaluationReport",
    "EvaluationRunManifest",
    "ExpectedToolCall",
    "FailureCategory",
    "JudgeEvaluationResult",
    "LLMJudge",
    "MetricsCalculator",
    "RegressionComparisonResult",
    "RegressionComparator",
    "check_prompt_for_gold_leakage",
    "load_benchmark_dataset",
]
