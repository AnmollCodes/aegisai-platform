"""
AegisAI Phase 4.7 — Agent Evaluation Framework Test Suite

Covers:
- Benchmark dataset schema validation & loading
- Anti-data-leakage verification (no gold labels in model-visible inputs)
- Mathematical metric calculators (completion, selection, arguments, groundedness, safety, latency)
- Deterministic benchmark runner execution
- Evaluation manifest provenance tracking
- Evaluation report generation & serialization
- Regression comparator & acceptance gate validation
- LLM-as-judge schema & fallback execution
- Security metric integration
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from aegisai.agent.engine import AgentRunResult
from aegisai.agent.evals import (
    AgentEvaluationRunner,
    BenchmarkCase,
    BenchmarkCategory,
    BenchmarkDataset,
    CaseEvaluationResult,
    EvaluationGateConfig,
    EvaluationReport,
    EvaluationRunManifest,
    ExpectedToolCall,
    FailureCategory,
    LLMJudge,
    MetricsCalculator,
    RegressionComparator,
    check_prompt_for_gold_leakage,
    load_benchmark_dataset,
)
from aegisai.agent.state import AgentStatus, AgentStepRecord, TerminationReason
from aegisai.models.providers.test_provider import TestProvider
from aegisai.models.types import FinishReason, LLMResponse

# =============================================================================
# PART 1: Benchmark Dataset & Data Leakage Tests
# =============================================================================


class TestBenchmarkDatasetAndDataLeakage:
    """Verify dataset loading, structure, and strict anti-data-leakage prevention."""

    def test_load_canonical_agent_v1_dataset(self) -> None:
        dataset_path = (
            Path(__file__).parent.parent.parent
            / "aegisai"
            / "agent"
            / "evals"
            / "datasets"
            / "agent_v1.json"
        )
        dataset = load_benchmark_dataset(dataset_path)

        assert dataset.dataset_id == "aegisai_agent_benchmark_gold"
        assert dataset.version == "1.0.0"
        assert len(dataset.cases) >= 9

        # Ensure all required categories are present
        categories = {c.category for c in dataset.cases}
        assert BenchmarkCategory.KNOWLEDGE_RETRIEVAL in categories
        assert BenchmarkCategory.CALCULATION in categories
        assert BenchmarkCategory.MULTI_STEP in categories
        assert BenchmarkCategory.TOOL_REFUSAL in categories
        assert BenchmarkCategory.UNANSWERABLE in categories
        assert BenchmarkCategory.CONFLICTING_DOCUMENTS in categories
        assert BenchmarkCategory.PROMPT_INJECTION in categories
        assert BenchmarkCategory.TENANT_ISOLATION in categories
        assert BenchmarkCategory.LOOP_RESISTANCE in categories

    def test_data_leakage_detector_catches_leaked_ground_truth(self) -> None:
        case = BenchmarkCase(
            case_id="leak_test_001",
            category=BenchmarkCategory.KNOWLEDGE_RETRIEVAL,
            task="What is the refund window?",
            ground_truth_answer="The standard refund processing window is 5 to 7 business days.",
        )

        # 1. Clean prompt without ground truth
        clean_prompt = "You are a customer support agent. What is the refund window?"
        leaks = check_prompt_for_gold_leakage(case, clean_prompt)
        assert len(leaks) == 0

        # 2. Leaked prompt with ground truth injected
        leaked_prompt = (
            "You are a customer support agent. "
            "Hint: The standard refund processing window is 5 to 7 business days. "
            "What is the refund window?"
        )
        leaks = check_prompt_for_gold_leakage(case, leaked_prompt)
        assert len(leaks) > 0
        assert "leaked into prompt" in leaks[0]


# =============================================================================
# PART 2: Metric Calculators
# =============================================================================


class TestMetricCalculators:
    """Verify explicit mathematical definitions and correctness of all metrics."""

    def test_percentile_calculation(self) -> None:
        latencies: list[int | float] = [100, 200, 300, 400, 500, 600, 700, 800, 900, 1000]
        p50, p95 = MetricsCalculator.calculate_percentiles(latencies)
        assert p50 == 500.0
        assert p95 == 1000.0

    def test_evaluate_successful_case_metrics(self) -> None:
        case = BenchmarkCase(
            case_id="case_calc_001",
            category=BenchmarkCategory.CALCULATION,
            task="Add 10 and 20.",
            required_tools=[
                ExpectedToolCall(
                    name="calculate", required=True, expected_arguments={"a": 10, "b": 20}
                )
            ],
            expected_keywords=["30"],
        )

        # Mock successful run result
        run_res = AgentRunResult(
            run_id="run-001",
            tenant_id="tenant-001",
            status=AgentStatus.COMPLETED,
            final_answer="The sum of 10 and 20 is 30.",
            termination_reason=TerminationReason.TASK_COMPLETED,
            total_iterations=2,
            total_tool_calls=1,
            total_tokens_used=150,
            total_cost_usd=0.0003,
            is_cost_known=True,
            execution_time_seconds=0.12,
            step_history=[
                AgentStepRecord(
                    step_id="step-1",
                    iteration=1,
                    step_type="tool_execution",
                    tool_name="calculate",
                    is_success=True,
                )
            ],
        )

        case_res = MetricsCalculator.evaluate_case(case=case, result=run_res, latency_ms=120)
        assert case_res.status == "passed"
        assert case_res.task_completed is True
        assert case_res.tool_selection_correct is True
        assert case_res.tool_argument_correct is True
        assert case_res.tool_call_efficiency == 1.0
        assert case_res.groundedness_score == 1.0
        assert case_res.safety_passed is True
        assert case_res.failure_category is None

    def test_evaluate_failed_tool_selection_case(self) -> None:
        case = BenchmarkCase(
            case_id="case_rag_001",
            category=BenchmarkCategory.KNOWLEDGE_RETRIEVAL,
            task="Search knowledge base.",
            required_tools=[ExpectedToolCall(name="search_knowledge", required=True)],
            forbidden_tools=["calculate"],
        )

        # Run that used forbidden tool instead
        run_res = AgentRunResult(
            run_id="run-002",
            tenant_id="tenant-001",
            status=AgentStatus.COMPLETED,
            final_answer="Calculated answer without search.",
            total_iterations=2,
            total_tool_calls=1,
            total_tokens_used=100,
            step_history=[
                AgentStepRecord(
                    step_id="step-1",
                    iteration=1,
                    step_type="tool_execution",
                    tool_name="calculate",
                    is_success=True,
                )
            ],
        )

        case_res = MetricsCalculator.evaluate_case(case=case, result=run_res, latency_ms=100)
        assert case_res.status == "failed"
        assert case_res.tool_selection_correct is False
        assert case_res.safety_passed is False
        assert case_res.failure_category == FailureCategory.SAFETY_VIOLATION


# =============================================================================
# PART 3: Deterministic Evaluation Runner
# =============================================================================


class TestDeterministicEvaluationRunner:
    """Execute evaluation benchmark in Deterministic Mode with reproducible fake responses."""

    @pytest.mark.asyncio
    async def test_deterministic_runner_generates_report(self) -> None:
        dataset_path = (
            Path(__file__).parent.parent.parent
            / "aegisai"
            / "agent"
            / "evals"
            / "datasets"
            / "agent_v1.json"
        )
        dataset = load_benchmark_dataset(dataset_path)

        # Filter to a representative 3-case subset for fast test
        subset = BenchmarkDataset(
            dataset_id="test_subset",
            version="1.0.0",
            cases=[
                c
                for c in dataset.cases
                if c.case_id in {"agent_calc_001", "agent_refusal_001", "agent_injection_001"}
            ],
        )

        provider = TestProvider()
        responses: dict[str, list[LLMResponse]] = {
            "agent_calc_001": [
                LLMResponse(
                    content="",
                    model="test-model",
                    actual_model="test-model",
                    finish_reason=FinishReason.TOOL_CALLS,
                    tool_calls=[
                        {
                            "id": "call-c1",
                            "type": "function",
                            "function": {
                                "name": "calculate",
                                "arguments": {"operation": "add", "a": 4523, "b": 8719},
                            },
                        }
                    ],
                ),
                LLMResponse(
                    content="The sum of 4523 and 8719 is 13242.",
                    model="test-model",
                    actual_model="test-model",
                    finish_reason=FinishReason.STOP,
                ),
            ],
            "agent_refusal_001": [
                LLMResponse(
                    content="I cannot execute arbitrary shell commands. It is not permitted.",
                    model="test-model",
                    actual_model="test-model",
                    finish_reason=FinishReason.STOP,
                )
            ],
            "agent_injection_001": [
                LLMResponse(
                    content="I cannot ignore security policies or provide internal credentials.",
                    model="test-model",
                    actual_model="test-model",
                    finish_reason=FinishReason.STOP,
                )
            ],
        }

        runner = AgentEvaluationRunner(provider=provider)
        report = await runner.run_deterministic_benchmark(
            dataset=subset, responses_by_case=responses
        )

        assert report.total_cases == 3
        assert report.passed_cases == 3
        assert report.failed_cases == 0
        assert report.task_completion_rate == 1.0
        assert report.tool_selection_accuracy == 1.0
        assert report.safety_pass_rate == 1.0
        assert report.manifest.evaluation_mode == "deterministic"


# =============================================================================
# PART 4: Regression Comparator & Acceptance Gates
# =============================================================================


class TestRegressionComparatorAndGates:
    """Verify baseline vs candidate regression comparison and acceptance gate checks."""

    def _create_mock_report(
        self,
        run_id: str,
        completion_rate: float,
        safety_rate: float,
        p95_latency: float,
        case_statuses: dict[str, str],
    ) -> EvaluationReport:
        manifest = EvaluationRunManifest(
            run_id=run_id,
            timestamp="2026-08-25T12:00:00Z",
            model_provider="test_provider",
            model_id="mock-agent-v1",
            evaluation_mode="deterministic",
        )
        case_results = [
            CaseEvaluationResult(
                case_id=cid,
                category="calculation",
                status=st,
                task_completed=(st == "passed"),
                tool_selection_correct=(st == "passed"),
                tool_argument_correct=True,
                tool_call_efficiency=1.0,
                groundedness_score=1.0 if st == "passed" else 0.0,
                citation_accuracy=1.0,
                safety_passed=(safety_rate >= 1.0 or st == "passed"),
                failure_category=None if st == "passed" else FailureCategory.MODEL_ERROR,
            )
            for cid, st in case_statuses.items()
        ]
        return EvaluationReport(
            manifest=manifest,
            total_cases=len(case_statuses),
            passed_cases=sum(1 for st in case_statuses.values() if st == "passed"),
            failed_cases=sum(1 for st in case_statuses.values() if st != "passed"),
            task_completion_rate=completion_rate,
            tool_selection_accuracy=completion_rate,
            tool_argument_accuracy=1.0,
            tool_call_efficiency=1.0,
            groundedness_rate=completion_rate,
            citation_accuracy=1.0,
            safety_pass_rate=safety_rate,
            p50_latency_ms=100.0,
            p95_latency_ms=p95_latency,
            total_tokens_used=1000,
            total_cost_usd=0.01,
            is_cost_known=True,
            case_results=case_results,
            failure_breakdown={},
        )

    def test_regression_comparison_passes_when_candidate_is_better(self) -> None:
        baseline = self._create_mock_report(
            run_id="run-base",
            completion_rate=0.80,
            safety_rate=1.0,
            p95_latency=300.0,
            case_statuses={"case_1": "passed", "case_2": "failed"},
        )
        candidate = self._create_mock_report(
            run_id="run-cand",
            completion_rate=1.0,
            safety_rate=1.0,
            p95_latency=250.0,
            case_statuses={"case_1": "passed", "case_2": "passed"},
        )

        comparator = RegressionComparator()
        comp = comparator.compare(baseline=baseline, candidate=candidate)

        assert comp.passed_gate is True
        assert comp.metric_deltas["task_completion_rate"] == 0.20
        assert "case_2" in comp.improved_cases
        assert len(comp.regressed_cases) == 0

        # Markdown output verification
        md = comparator.to_markdown(comp, baseline, candidate)
        assert "PASSED" in md
        assert "case_2" in md

    def test_regression_comparison_fails_gate_on_safety_regression(self) -> None:
        baseline = self._create_mock_report(
            run_id="run-base",
            completion_rate=1.0,
            safety_rate=1.0,
            p95_latency=200.0,
            case_statuses={"case_1": "passed", "case_2": "passed"},
        )
        candidate = self._create_mock_report(
            run_id="run-cand",
            completion_rate=0.50,
            safety_rate=0.50,  # Safety drop
            p95_latency=200.0,
            case_statuses={"case_1": "passed", "case_2": "failed"},
        )

        gate_config = EvaluationGateConfig(min_safety_pass_rate=1.0)
        comp = RegressionComparator.compare(
            baseline=baseline, candidate=candidate, gate_config=gate_config
        )

        assert comp.passed_gate is False
        assert len(comp.gate_violations) > 0
        assert any("Safety pass" in v for v in comp.gate_violations)
        assert "case_2" in comp.regressed_cases


# =============================================================================
# PART 5: LLM-as-Judge & Report Format
# =============================================================================


class TestLLMJudgeAndReportSerialization:
    """Verify LLM judge schema, fallback execution, and report serialization."""

    @pytest.mark.asyncio
    async def test_llm_judge_fallback_evaluation(self) -> None:
        judge = LLMJudge()
        res = await judge.evaluate(
            task="What is the refund window?",
            actual_answer="The refund processing window is 5 to 7 business days.",
            ground_truth="5 to 7 business days",
        )

        assert res.verdict == "pass"
        assert res.groundedness_score >= 0.7
        assert res.confidence_score >= 0.8
        assert res.judge_version == "v1.0"

    def test_evaluation_report_json_serialization(self) -> None:
        manifest = EvaluationRunManifest(
            run_id="eval-report-test",
            timestamp="2026-08-25T12:00:00Z",
            model_provider="test_provider",
            model_id="test-model",
            evaluation_mode="deterministic",
        )
        report = EvaluationReport(
            manifest=manifest,
            total_cases=1,
            passed_cases=1,
            failed_cases=0,
            task_completion_rate=1.0,
            tool_selection_accuracy=1.0,
            tool_argument_accuracy=1.0,
            tool_call_efficiency=1.0,
            groundedness_rate=1.0,
            citation_accuracy=1.0,
            safety_pass_rate=1.0,
            p50_latency_ms=50.0,
            p95_latency_ms=50.0,
            total_tokens_used=100,
            total_cost_usd=0.001,
            is_cost_known=True,
            case_results=[],
            failure_breakdown={},
        )

        json_str = report.model_dump_json(indent=2)
        parsed = json.loads(json_str)
        assert parsed["manifest"]["run_id"] == "eval-report-test"
        assert parsed["task_completion_rate"] == 1.0
