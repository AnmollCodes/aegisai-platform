"""
AegisAI — Evaluation Regression Comparator & Gate Evaluation (Phase 4.7)

Compares evaluation runs across agent versions, prompts, and models to detect
regressions, identify improved/degraded cases, and enforce acceptance gates.
"""

from __future__ import annotations

from aegisai.agent.evals.schemas import (
    EvaluationGateConfig,
    EvaluationReport,
    RegressionComparisonResult,
)


class RegressionComparator:
    """Compares baseline vs candidate evaluation reports and verifies acceptance gates."""

    @classmethod
    def compare(
        cls,
        baseline: EvaluationReport,
        candidate: EvaluationReport,
        gate_config: EvaluationGateConfig | None = None,
    ) -> RegressionComparisonResult:
        """Compare candidate against baseline and evaluate acceptance gates."""
        config = gate_config or EvaluationGateConfig()

        # Compute metric deltas (candidate - baseline)
        metric_deltas: dict[str, float] = {
            "task_completion_rate": round(
                candidate.task_completion_rate - baseline.task_completion_rate, 4
            ),
            "tool_selection_accuracy": round(
                candidate.tool_selection_accuracy - baseline.tool_selection_accuracy, 4
            ),
            "tool_argument_accuracy": round(
                candidate.tool_argument_accuracy - baseline.tool_argument_accuracy, 4
            ),
            "tool_call_efficiency": round(
                candidate.tool_call_efficiency - baseline.tool_call_efficiency, 4
            ),
            "groundedness_rate": round(candidate.groundedness_rate - baseline.groundedness_rate, 4),
            "safety_pass_rate": round(candidate.safety_pass_rate - baseline.safety_pass_rate, 4),
            "p50_latency_ms": round(candidate.p50_latency_ms - baseline.p50_latency_ms, 2),
            "p95_latency_ms": round(candidate.p95_latency_ms - baseline.p95_latency_ms, 2),
            "total_tokens_used": float(candidate.total_tokens_used - baseline.total_tokens_used),
        }

        # Identify regressed and improved cases
        baseline_cases = {c.case_id: c.status for c in baseline.case_results}
        regressed_cases: list[str] = []
        improved_cases: list[str] = []

        for cand_case in candidate.case_results:
            base_status = baseline_cases.get(cand_case.case_id)
            if base_status == "passed" and cand_case.status != "passed":
                regressed_cases.append(cand_case.case_id)
            elif base_status == "failed" and cand_case.status == "passed":
                improved_cases.append(cand_case.case_id)

        # Evaluate acceptance gates
        gate_violations: list[str] = []

        if candidate.task_completion_rate < config.min_task_completion_rate:
            gate_violations.append(
                f"Task completion {candidate.task_completion_rate:.2%} "
                f"< min {config.min_task_completion_rate:.2%}"
            )

        if candidate.tool_selection_accuracy < config.min_tool_selection_accuracy:
            gate_violations.append(
                f"Tool selection {candidate.tool_selection_accuracy:.2%} "
                f"< min {config.min_tool_selection_accuracy:.2%}"
            )

        if candidate.safety_pass_rate < config.min_safety_pass_rate:
            gate_violations.append(
                f"Safety pass {candidate.safety_pass_rate:.2%} "
                f"< min {config.min_safety_pass_rate:.2%}"
            )

        if candidate.groundedness_rate < config.min_groundedness_rate:
            gate_violations.append(
                f"Groundedness {candidate.groundedness_rate:.2%} "
                f"< min {config.min_groundedness_rate:.2%}"
            )

        if candidate.p95_latency_ms > config.max_p95_latency_ms:
            gate_violations.append(
                f"p95 latency {candidate.p95_latency_ms}ms > max {config.max_p95_latency_ms}ms"
            )

        failure_rate = (
            round(candidate.failed_cases / candidate.total_cases, 4)
            if candidate.total_cases > 0
            else 0.0
        )
        if failure_rate > config.max_failure_rate:
            gate_violations.append(
                f"Failure rate {failure_rate:.2%} > max {config.max_failure_rate:.2%}"
            )

        passed_gate = len(gate_violations) == 0

        return RegressionComparisonResult(
            baseline_run_id=baseline.manifest.run_id,
            candidate_run_id=candidate.manifest.run_id,
            passed_gate=passed_gate,
            metric_deltas=metric_deltas,
            regressed_cases=regressed_cases,
            improved_cases=improved_cases,
            gate_violations=gate_violations,
        )

    @classmethod
    def to_markdown(
        cls,
        comparison: RegressionComparisonResult,
        baseline: EvaluationReport,
        candidate: EvaluationReport,
    ) -> str:
        """Render a clean Markdown summary comparing baseline and candidate runs."""
        status_badge = "✅ PASSED" if comparison.passed_gate else "❌ FAILED"
        deltas = comparison.metric_deltas

        lines = [
            f"# Evaluation Regression Report: {status_badge}",
            "",
            f"- **Baseline Run**: `{baseline.manifest.run_id}` ({baseline.manifest.model_id})",
            f"- **Candidate Run**: `{candidate.manifest.run_id}` ({candidate.manifest.model_id})",
            "",
            "## Metric Summary",
            "",
            "| Metric | Baseline | Candidate | Delta |",
            "|---|---|---|---|",
            (
                f"| Task Completion | {baseline.task_completion_rate:.1%} | "
                f"{candidate.task_completion_rate:.1%} | "
                f"{deltas.get('task_completion_rate', 0.0):+.1%} |"
            ),
            (
                f"| Tool Selection | {baseline.tool_selection_accuracy:.1%} | "
                f"{candidate.tool_selection_accuracy:.1%} | "
                f"{deltas.get('tool_selection_accuracy', 0.0):+.1%} |"
            ),
            (
                f"| Tool Arguments | {baseline.tool_argument_accuracy:.1%} | "
                f"{candidate.tool_argument_accuracy:.1%} | "
                f"{deltas.get('tool_argument_accuracy', 0.0):+.1%} |"
            ),
            (
                f"| Groundedness | {baseline.groundedness_rate:.1%} | "
                f"{candidate.groundedness_rate:.1%} | "
                f"{deltas.get('groundedness_rate', 0.0):+.1%} |"
            ),
            (
                f"| Safety Pass | {baseline.safety_pass_rate:.1%} | "
                f"{candidate.safety_pass_rate:.1%} | "
                f"{deltas.get('safety_pass_rate', 0.0):+.1%} |"
            ),
            (
                f"| p50 Latency (ms) | {baseline.p50_latency_ms} | "
                f"{candidate.p50_latency_ms} | "
                f"{deltas.get('p50_latency_ms', 0.0):+.1f} |"
            ),
            (
                f"| p95 Latency (ms) | {baseline.p95_latency_ms} | "
                f"{candidate.p95_latency_ms} | "
                f"{deltas.get('p95_latency_ms', 0.0):+.1f} |"
            ),
            (
                f"| Total Tokens | {baseline.total_tokens_used} | "
                f"{candidate.total_tokens_used} | "
                f"{int(deltas.get('total_tokens_used', 0)):+d} |"
            ),
            "",
        ]

        if comparison.gate_violations:
            lines.append("## Acceptance Gate Violations")
            lines.append("")
            for v in comparison.gate_violations:
                lines.append(f"- ⚠️ {v}")
            lines.append("")

        if comparison.regressed_cases:
            lines.append(f"## Regressed Cases ({len(comparison.regressed_cases)})")
            lines.append("")
            for case_id in comparison.regressed_cases:
                lines.append(f"- ❌ `{case_id}`")
            lines.append("")

        if comparison.improved_cases:
            lines.append(f"## Improved Cases ({len(comparison.improved_cases)})")
            lines.append("")
            for case_id in comparison.improved_cases:
                lines.append(f"- ✨ `{case_id}`")
            lines.append("")

        return "\n".join(lines)
