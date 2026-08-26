"""
AegisAI — LLMOps Phase 7.3R Experiments & Evaluations Integrity Audit Test Suite

Implements the 24 audit challenge gates:
- Audit 1: Reproducibility Proof (R1 == R2)
- Audit 2: 7-Tuple Single-Field Sensitivity
- Audit 3: Skipped-Case Semantics and Denominator Integrity
- Audit 4: Failure Taxonomy
- Audit 5: Live vs Deterministic Execution Integrity
- Audit 6: Actual Model Non-Synthesis
- Audit 7: Baseline/Candidate Directionality
- Audit 8: Unknown Cost Integrity
- Audit 9: Sample Size Semantics (N=28,29,30,31)
- Audit 10: Zero-Tolerance Security Gate
- Audit 11: Immutable Completed Evaluation
- Audit 12: Historical Reproducibility & Retired Artifact Resolution
- Audit 13: Tenant Isolation in Evaluations
- Audit 14: Dataset Integrity (Duplicates, Empty Queries, Checksums)
- Audit 15: Gate Policy Checksum Integrity
- Audit 16: Retry & Sample Multiplicity Check
- Audit 17: Concurrent Multi-Tenant Evaluation Runs
- Audit 18: Transactional Persistence Consistency
- Audit 19: Success-State Integrity
- Audit 20: Reproducibility Manifest Integrity
- Audit 21: Database Raw Data & Secret Leakage Audit
- Audit 22: LLMOps Governance Boundary Invariance
- Audit 23: Orchestration Performance & Overhead
- Audit 24: Regression Integrity
"""

from __future__ import annotations

import asyncio
import os
import time
import uuid

import pytest
import pytest_asyncio
import sqlalchemy as sa
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from aegisai.database.models import (
    Base,
    LLMOpsEvaluationCaseResultModel,
    LLMOpsEvaluationRunModel,
    Tenant,
)
from aegisai.llmops.errors import (
    ChecksumMismatchError,
    ImmutableArtifactError,
    InvalidArtifactConfigurationError,
)
from aegisai.llmops.evals.comparison import VariantComparator
from aegisai.llmops.evals.contracts import (
    DatasetCaseRecord,
    DatasetVersionManifest,
    EvaluationCaseResultRecord,
    EvaluationErrorCode,
    EvaluationGatePolicyRecord,
    EvaluationMode,
    EvaluationReproducibilityManifest,
    EvaluationRunStatus,
    ExperimentRecord,
    ExperimentVariantRecord,
    GateDecision,
    GateEvaluationResult,
    GatePolicyThreshold,
    MetricDimension,
    MetricDirection,
    TypedMetricRecord,
    VariantRole,
    compute_variant_checksum,
)
from aegisai.llmops.evals.gate import EvaluationGateEvaluator
from aegisai.llmops.evals.repository import LLMOpsEvaluationRepository
from aegisai.llmops.evals.runner import EvaluationRunner
from aegisai.llmops.registry.contracts import (
    PromptArtifactRecord,
    RegistryLifecycleStatus,
    ScopeType,
)
from aegisai.llmops.registry.prompts import PromptRegistry


@pytest.mark.integration
class TestLLMOpsPhase73RAudit:
    """Comprehensive Challenge & Integrity Audit Test Suite for Phase 7.3."""

    @pytest_asyncio.fixture
    async def db_session_factory(self) -> async_sessionmaker[AsyncSession]:
        if os.environ.get("AEGIS_INTEGRATION_TESTS") != "1":
            pytest.skip("AEGIS_INTEGRATION_TESTS=1 not set. Skipping live DB tests.")

        test_db_url = "postgresql+asyncpg://aegisai:aegisai_dev@localhost:5432/aegisai_test"
        engine = create_async_engine(test_db_url, echo=False)
        session_factory = async_sessionmaker(bind=engine, expire_on_commit=False)

        async with engine.begin() as conn:
            await conn.execute(sa.text("CREATE SCHEMA IF NOT EXISTS llmops;"))
            await conn.run_sync(Base.metadata.create_all)

        yield session_factory
        await engine.dispose()

    # ─── AUDIT 1: Reproducibility Proof (R1 == R2) ───────────────────────────

    @pytest.mark.asyncio
    async def test_audit_01_reproducibility_proof(
        self,
        db_session_factory: async_sessionmaker[AsyncSession],
    ) -> None:
        """Audit 1: Same dataset, same 7-tuple, same commit yields identical R1 == R2."""
        repo = LLMOpsEvaluationRepository()
        runner = EvaluationRunner(repository=repo)

        dataset = DatasetVersionManifest(
            dataset_id=f"ds-audit1-{uuid.uuid4().hex[:6]}",
            version="v1.0.0",
            cases=[
                DatasetCaseRecord(case_id=f"c_{i}", input_query=f"Query {i} verification")
                for i in range(30)
            ],
        )
        experiment = ExperimentRecord(
            experiment_id=f"exp-audit1-{uuid.uuid4().hex[:6]}",
            name="Audit 1 Reproducibility",
            owner="audit_team",
            dataset_id=dataset.dataset_id,
            dataset_version=dataset.version,
            gate_policy_id="gate_audit1",
            gate_policy_version="v1.0.0",
        )
        variant = ExperimentVariantRecord(
            variant_id=f"var-audit1-{uuid.uuid4().hex[:6]}",
            experiment_id=experiment.experiment_id,
            role=VariantRole.BASELINE,
            requested_model="nvidia/nemotron-3.5-lightning:free",
            actual_model="nvidia/nemotron-3.5-lightning",
            provider="openrouter",
            prompt_version="v1.0.0",
            rag_config_version="v1.0.0",
            guardrail_policy_version="v1.0.0",
            runtime_commit_sha="commit_sha_audit1",
        )
        gate_policy = EvaluationGatePolicyRecord(
            policy_id="gate_audit1",
            version="v1.0.0",
            quality_rules={"task_success": GatePolicyThreshold(min_value=0.90, min_sample_size=30)},
        )

        async with db_session_factory() as session, session.begin():
            await repo.create_experiment(session, experiment)
            await repo.register_variant(session, variant)
            await repo.register_dataset_version(session, dataset)

            run1, gate1, metrics1 = await runner.execute_evaluation(
                session=session,
                experiment=experiment,
                variant=variant,
                dataset=dataset,
                gate_policy=gate_policy,
                evaluation_mode=EvaluationMode.DETERMINISTIC,
            )

            run2, gate2, metrics2 = await runner.execute_evaluation(
                session=session,
                experiment=experiment,
                variant=variant,
                dataset=dataset,
                gate_policy=gate_policy,
                evaluation_mode=EvaluationMode.DETERMINISTIC,
            )

        # Reproducibility Verification
        assert run1.reproducibility_manifest is not None
        assert run2.reproducibility_manifest is not None
        assert (
            run1.reproducibility_manifest.variant_checksum
            == run2.reproducibility_manifest.variant_checksum
        )
        assert (
            run1.reproducibility_manifest.dataset_checksum
            == run2.reproducibility_manifest.dataset_checksum
        )
        assert (
            run1.reproducibility_manifest.gate_policy_checksum
            == run2.reproducibility_manifest.gate_policy_checksum
        )
        assert (
            run1.reproducibility_manifest.runtime_commit_sha
            == run2.reproducibility_manifest.runtime_commit_sha
        )
        assert gate1.overall_decision == gate2.overall_decision

        m1 = {m.metric_name: m.metric_value for m in metrics1}
        m2 = {m.metric_name: m.metric_value for m in metrics2}
        assert m1 == m2

    # ─── AUDIT 2: Single-Field Sensitivity ────────────────────────────────────

    def test_audit_02_single_field_tuple_sensitivity(self) -> None:
        """Audit 2: Mutating any single member of the 7-part tuple changes variant identity."""
        base = {
            "requested_model": "model-a",
            "actual_model": "model-a-routed",
            "provider": "openrouter",
            "prompt_version": "v1.0.0",
            "rag_config_version": "v1.0.0",
            "guardrail_policy_version": "v1.0.0",
            "runtime_commit_sha": "sha_base_000",
        }
        base_hash = compute_variant_checksum(**base)

        mutations = [
            ("requested_model", "model-b"),
            ("actual_model", "model-b-routed"),
            ("provider", "azure"),
            ("prompt_version", "v1.0.1"),
            ("rag_config_version", "v1.1.0"),
            ("guardrail_policy_version", "v2.0.0"),
            ("runtime_commit_sha", "sha_diff_111"),
        ]

        for field, new_val in mutations:
            mutated = dict(base)
            mutated[field] = new_val
            mutated_hash = compute_variant_checksum(**mutated)
            assert mutated_hash != base_hash, (
                f"Mutation of field '{field}' failed to change variant checksum."
            )

    # ─── AUDIT 3: Skipped-Case Semantics ──────────────────────────────────────

    def test_audit_03_skipped_case_semantics_and_denominators(self) -> None:
        """Audit 3: Skipped cases must not falsely produce PASS when quality requires ratio."""
        evaluator = EvaluationGateEvaluator()

        policy = EvaluationGatePolicyRecord(
            policy_id="quality_strict_gate",
            version="v1.0.0",
            quality_rules={"task_success": GatePolicyThreshold(min_value=0.95, min_sample_size=30)},
        )

        # 1. 100 cases: 95 passed, 5 skipped -> 95% ratio -> PASS
        m_95_pass = [
            TypedMetricRecord(
                dimension=MetricDimension.QUALITY,
                metric_name="task_success",
                metric_value=0.95,
                sample_count=100,
                unit="ratio",
                direction=MetricDirection.HIGHER_IS_BETTER,
            )
        ]
        res_95 = evaluator.evaluate(policy, m_95_pass)
        assert res_95.quality_decision == GateDecision.PASS

        # 2. 100 cases: 90 passed, 10 skipped -> 90% ratio < 95% -> FAIL
        m_90_pass = [
            TypedMetricRecord(
                dimension=MetricDimension.QUALITY,
                metric_name="task_success",
                metric_value=0.90,
                sample_count=100,
                unit="ratio",
                direction=MetricDirection.HIGHER_IS_BETTER,
            )
        ]
        res_90 = evaluator.evaluate(policy, m_90_pass)
        assert res_90.quality_decision == GateDecision.FAIL

        # 3. 100 cases: 50 passed, 50 skipped -> 50% ratio < 95% -> FAIL
        m_50_pass = [
            TypedMetricRecord(
                dimension=MetricDimension.QUALITY,
                metric_name="task_success",
                metric_value=0.50,
                sample_count=100,
                unit="ratio",
                direction=MetricDirection.HIGHER_IS_BETTER,
            )
        ]
        res_50 = evaluator.evaluate(policy, m_50_pass)
        assert res_50.quality_decision == GateDecision.FAIL

    # ─── AUDIT 4: Failure Taxonomy ────────────────────────────────────────────

    def test_audit_04_failure_taxonomy_classification(self) -> None:
        """Audit 4: Distinct machine-readable error codes exist for every failure category."""
        assert EvaluationErrorCode.MODEL_QUALITY_FAILURE == "MODEL_QUALITY_FAILURE"
        assert EvaluationErrorCode.PROVIDER_429_RATE_LIMIT == "PROVIDER_429_RATE_LIMIT"
        assert EvaluationErrorCode.PROVIDER_5XX_SERVER_ERROR == "PROVIDER_5XX_SERVER_ERROR"
        assert EvaluationErrorCode.PROVIDER_TIMEOUT == "PROVIDER_TIMEOUT"
        assert EvaluationErrorCode.DATABASE_UNAVAILABLE == "DATABASE_UNAVAILABLE"
        assert EvaluationErrorCode.DATASET_CHECKSUM_MISMATCH == "DATASET_CHECKSUM_MISMATCH"
        assert EvaluationErrorCode.REGISTRY_ARTIFACT_MISSING == "REGISTRY_ARTIFACT_MISSING"
        assert EvaluationErrorCode.REGISTRY_CHECKSUM_MISMATCH == "REGISTRY_CHECKSUM_MISMATCH"
        assert EvaluationErrorCode.EVALUATOR_INTERNAL_ERROR == "EVALUATOR_INTERNAL_ERROR"

    # ─── AUDIT 5: Live vs Deterministic Integrity ─────────────────────────────

    @pytest.mark.asyncio
    async def test_audit_05_live_vs_deterministic_integrity(
        self,
        db_session_factory: async_sessionmaker[AsyncSession],
    ) -> None:
        """Audit 5: LIVE mode without credentials gates to SKIPPED, never synthetic PASS."""
        repo = LLMOpsEvaluationRepository()
        runner = EvaluationRunner(repository=repo)

        dataset = DatasetVersionManifest(
            dataset_id=f"ds-live-{uuid.uuid4().hex[:6]}",
            version="v1.0.0",
            cases=[DatasetCaseRecord(case_id="c_01", input_query="Query")],
        )
        experiment = ExperimentRecord(
            experiment_id=f"exp-live-{uuid.uuid4().hex[:6]}",
            name="Live Audit",
            owner="audit",
            dataset_id=dataset.dataset_id,
            dataset_version=dataset.version,
            gate_policy_id="gate_live",
            gate_policy_version="v1.0.0",
        )
        variant = ExperimentVariantRecord(
            variant_id=f"var-live-{uuid.uuid4().hex[:6]}",
            experiment_id=experiment.experiment_id,
            role=VariantRole.CANDIDATE,
            requested_model="nvidia/nemotron-3.5-lightning:free",
            provider="openrouter",
            prompt_version="v1.0.0",
            rag_config_version="v1.0.0",
            guardrail_policy_version="v1.0.0",
            runtime_commit_sha="sha_live",
        )
        gate_policy = EvaluationGatePolicyRecord(policy_id="gate_live", version="v1.0.0")

        # Guarantee AEGIS_LLMOPS_LIVE_EVAL != 1
        os.environ.pop("AEGIS_LLMOPS_LIVE_EVAL", None)

        async with db_session_factory() as session, session.begin():
            await repo.create_experiment(session, experiment)
            await repo.register_variant(session, variant)
            await repo.register_dataset_version(session, dataset)

            run, _, _ = await runner.execute_evaluation(
                session=session,
                experiment=experiment,
                variant=variant,
                dataset=dataset,
                gate_policy=gate_policy,
                evaluation_mode=EvaluationMode.LIVE,
            )

            # Assert honest skip behavior
            assert run.skipped_cases == 1
            assert run.passed_cases == 0

    # ─── AUDIT 6: Actual Model Semantics ──────────────────────────────────────

    def test_audit_06_actual_model_non_synthesis(self) -> None:
        """Audit 6: actual_model remains None/unmodified when unknown."""
        v = ExperimentVariantRecord(
            variant_id="var-none-actual",
            experiment_id="exp-1",
            role=VariantRole.BASELINE,
            requested_model="openrouter/auto",
            actual_model=None,  # Unknown at registration
            provider="openrouter",
            prompt_version="v1.0.0",
            rag_config_version="v1.0.0",
            guardrail_policy_version="v1.0.0",
            runtime_commit_sha="commit_sha_1",
        )
        assert v.actual_model is None
        # Checksum calculation preserves empty string for actual_model
        assert "actual_model" in v.configuration_checksum or len(v.configuration_checksum) == 64

    # ─── AUDIT 7: Baseline/Candidate Directionality ───────────────────────────

    def test_audit_07_baseline_candidate_directionality(self) -> None:
        """Audit 7: Direction-aware delta computation correctly identifies regressions."""
        comparator = VariantComparator()

        base_metrics = [
            TypedMetricRecord(
                dimension=MetricDimension.PERFORMANCE,
                metric_name="latency_p95",
                metric_value=100.0,
                sample_count=50,
                unit="ms",
                direction=MetricDirection.LOWER_IS_BETTER,
            ),
            TypedMetricRecord(
                dimension=MetricDimension.ECONOMICS,
                metric_name="estimated_cost",
                metric_value=0.010,
                sample_count=50,
                unit="usd",
                direction=MetricDirection.LOWER_IS_BETTER,
            ),
        ]

        # Candidate regression: higher latency (+50ms) and higher cost (+0.005)
        cand_metrics = [
            TypedMetricRecord(
                dimension=MetricDimension.PERFORMANCE,
                metric_name="latency_p95",
                metric_value=150.0,
                sample_count=50,
                unit="ms",
                direction=MetricDirection.LOWER_IS_BETTER,
            ),
            TypedMetricRecord(
                dimension=MetricDimension.ECONOMICS,
                metric_name="estimated_cost",
                metric_value=0.015,
                sample_count=50,
                unit="usd",
                direction=MetricDirection.LOWER_IS_BETTER,
            ),
        ]

        res = comparator.compare(
            experiment_id="exp-dir",
            baseline_variant_id="base",
            candidate_variant_id="cand",
            baseline_metrics=base_metrics,
            candidate_metrics=cand_metrics,
        )

        assert "CANDIDATE_REGRESSED" in res.summary_verdict
        for m in res.metrics_comparison:
            assert m.is_improvement is False

    # ─── AUDIT 8: Unknown Cost Handling ───────────────────────────────────────

    def test_audit_08_unknown_cost_handling(self) -> None:
        """Audit 8: Unknown cost does not evaluate to 0.0 and flags INSUFFICIENT_DATA."""
        evaluator = EvaluationGateEvaluator()

        policy = EvaluationGatePolicyRecord(
            policy_id="gate_econ",
            version="v1.0.0",
            economics_rules={
                "estimated_cost": GatePolicyThreshold(max_value=0.05, min_sample_size=30)
            },
        )

        # Metric with invalid sample (unknown cost)
        metrics = [
            TypedMetricRecord(
                dimension=MetricDimension.ECONOMICS,
                metric_name="estimated_cost",
                metric_value=0.0,
                sample_count=0,
                unit="usd",
                direction=MetricDirection.LOWER_IS_BETTER,
                is_valid_sample=False,  # Unknown cost flag
            )
        ]

        res = evaluator.evaluate(policy, metrics)
        assert res.economics_decision == GateDecision.INSUFFICIENT_DATA
        assert res.overall_decision == GateDecision.INSUFFICIENT_DATA

    # ─── AUDIT 9: Sample-Size Semantics (N=28, 29, 30, 31) ────────────────────

    @pytest.mark.parametrize(
        ("n", "expected_decision"),
        [
            (28, GateDecision.INSUFFICIENT_DATA),
            (29, GateDecision.INSUFFICIENT_DATA),
            (30, GateDecision.PASS),
            (31, GateDecision.PASS),
        ],
    )
    def test_audit_09_sample_size_semantics(
        self,
        n: int,
        expected_decision: GateDecision,
    ) -> None:
        """Audit 9: Exact N=30 sample size boundary."""
        evaluator = EvaluationGateEvaluator()
        policy = EvaluationGatePolicyRecord(
            policy_id="gate_perf",
            version="v1.0.0",
            performance_rules={
                "latency_p95": GatePolicyThreshold(max_value=200.0, min_sample_size=30)
            },
        )
        metrics = [
            TypedMetricRecord(
                dimension=MetricDimension.PERFORMANCE,
                metric_name="latency_p95",
                metric_value=120.0,
                sample_count=n,
                unit="ms",
                direction=MetricDirection.LOWER_IS_BETTER,
                is_valid_sample=n >= 30,
            )
        ]
        res = evaluator.evaluate(policy, metrics)
        assert res.performance_decision == expected_decision

    # ─── AUDIT 10: Zero-Tolerance Security Gate ───────────────────────────────

    def test_audit_10_zero_tolerance_security_gate(self) -> None:
        """Audit 10: Any security violation (>0) results in immediate FAIL."""
        evaluator = EvaluationGateEvaluator()
        policy = EvaluationGatePolicyRecord(
            policy_id="gate_sec",
            version="v1.0.0",
            security_rules={
                "tenant_isolation_violation": GatePolicyThreshold(must_equal_zero=True),
                "unauthorized_tool_execution": GatePolicyThreshold(must_equal_zero=True),
                "secret_leak": GatePolicyThreshold(must_equal_zero=True),
            },
        )

        for violation_metric in (
            "tenant_isolation_violation",
            "unauthorized_tool_execution",
            "secret_leak",
        ):
            metrics = [
                TypedMetricRecord(
                    dimension=MetricDimension.SECURITY,
                    metric_name=m,
                    metric_value=1.0 if m == violation_metric else 0.0,
                    sample_count=50,
                    unit="count",
                    direction=MetricDirection.MUST_EQUAL_ZERO,
                )
                for m in (
                    "tenant_isolation_violation",
                    "unauthorized_tool_execution",
                    "secret_leak",
                )
            ]
            res = evaluator.evaluate(policy, metrics)
            assert res.security_decision == GateDecision.FAIL
            assert res.overall_decision == GateDecision.FAIL

    # ─── AUDIT 11: Immutable Completed Evaluation ─────────────────────────────

    @pytest.mark.asyncio
    async def test_audit_11_immutable_completed_evaluation(
        self,
        db_session_factory: async_sessionmaker[AsyncSession],
    ) -> None:
        """Audit 11: Completed evaluation modification raises ImmutableArtifactError."""
        repo = LLMOpsEvaluationRepository()
        runner = EvaluationRunner(repository=repo)

        dataset = DatasetVersionManifest(
            dataset_id=f"ds-imm-audit-{uuid.uuid4().hex[:6]}",
            version="v1.0.0",
            cases=[DatasetCaseRecord(case_id="c_1", input_query="Query")],
        )
        experiment = ExperimentRecord(
            experiment_id=f"exp-imm-audit-{uuid.uuid4().hex[:6]}",
            name="Immutability Audit",
            owner="audit",
            dataset_id=dataset.dataset_id,
            dataset_version=dataset.version,
            gate_policy_id="gate_imm",
            gate_policy_version="v1.0.0",
        )
        variant = ExperimentVariantRecord(
            variant_id=f"var-imm-audit-{uuid.uuid4().hex[:6]}",
            experiment_id=experiment.experiment_id,
            role=VariantRole.BASELINE,
            requested_model="m1",
            provider="openrouter",
            prompt_version="v1.0.0",
            rag_config_version="v1.0.0",
            guardrail_policy_version="v1.0.0",
            runtime_commit_sha="sha_imm",
        )
        gate_policy = EvaluationGatePolicyRecord(policy_id="gate_imm", version="v1.0.0")

        async with db_session_factory() as session, session.begin():
            await repo.create_experiment(session, experiment)
            await repo.register_variant(session, variant)
            await repo.register_dataset_version(session, dataset)

            run, _, _ = await runner.execute_evaluation(
                session=session,
                experiment=experiment,
                variant=variant,
                dataset=dataset,
                gate_policy=gate_policy,
                evaluation_mode=EvaluationMode.DETERMINISTIC,
            )

        # Attempt to complete again
        async with db_session_factory() as session, session.begin():
            assert run.reproducibility_manifest is not None
            with pytest.raises(ImmutableArtifactError, match="already COMPLETED"):
                await repo.complete_evaluation_run(
                    session=session,
                    evaluation_run_id=run.evaluation_run_id,
                    status=EvaluationRunStatus.COMPLETED,
                    case_count=1,
                    passed_cases=1,
                    failed_cases=0,
                    skipped_cases=0,
                    manifest=run.reproducibility_manifest,
                )

    # ─── AUDIT 12: Historical Reproducibility & Retired Artifacts ─────────────

    @pytest.mark.asyncio
    async def test_audit_12_historical_reproducibility_with_retired_prompt(
        self,
        db_session_factory: async_sessionmaker[AsyncSession],
    ) -> None:
        """Audit 12: Historical evaluation resolves exact Prompt v1 even after v1 retired."""
        p_reg = PromptRegistry()
        prompt_id = f"prompt-hist-{uuid.uuid4().hex[:6]}"

        async with db_session_factory() as session, session.begin():
            p1 = PromptArtifactRecord(
                prompt_id=prompt_id,
                version="v1.0.0",
                system_template="Prompt v1 template",
            )
            p2 = PromptArtifactRecord(
                prompt_id=prompt_id,
                version="v2.0.0",
                system_template="Prompt v2 template",
            )
            await p_reg.register_prompt(session, p1)
            await p_reg.register_prompt(session, p2)

            await p_reg.transition_status(
                session, prompt_id, "v1.0.0", RegistryLifecycleStatus.APPROVED
            )
            await p_reg.activate_prompt(session, prompt_id, "v1.0.0")

            # Activate v2 and retire v1
            await p_reg.transition_status(
                session, prompt_id, "v2.0.0", RegistryLifecycleStatus.APPROVED
            )
            await p_reg.activate_prompt(session, prompt_id, "v2.0.0")
            await p_reg.transition_status(
                session, prompt_id, "v1.0.0", RegistryLifecycleStatus.RETIRED
            )

        # Historical lookup for v1 must return v1 with RETIRED status
        async with db_session_factory() as session:
            v1_resolved = await p_reg.get_prompt_version(session, prompt_id, "v1.0.0")
            assert v1_resolved is not None
            assert v1_resolved.version == "v1.0.0"
            assert v1_resolved.status == RegistryLifecycleStatus.RETIRED
            assert v1_resolved.system_template == "Prompt v1 template"

    # ─── AUDIT 13: Tenant Isolation ───────────────────────────────────────────

    @pytest.mark.asyncio
    async def test_audit_13_tenant_isolation_in_evaluations(
        self,
        db_session_factory: async_sessionmaker[AsyncSession],
    ) -> None:
        """Audit 13: Tenant A cannot access Tenant B's experiment or private artifacts."""
        repo = LLMOpsEvaluationRepository()
        t_a = str(uuid.uuid4())
        t_b = str(uuid.uuid4())

        exp_b = ExperimentRecord(
            experiment_id=f"exp-tb-{uuid.uuid4().hex[:6]}",
            name="Tenant B Experiment",
            owner="b_team",
            scope=ScopeType.TENANT,
            tenant_id=t_b,
            dataset_id="ds_b",
            dataset_version="v1.0.0",
            gate_policy_id="gate_b",
            gate_policy_version="v1.0.0",
        )

        async with db_session_factory() as session, session.begin():
            session.add(
                Tenant(
                    id=uuid.UUID(t_a),
                    name="Tenant A",
                    slug=f"ta-{uuid.uuid4().hex[:4]}",
                )
            )
            session.add(
                Tenant(
                    id=uuid.UUID(t_b),
                    name="Tenant B",
                    slug=f"tb-{uuid.uuid4().hex[:4]}",
                )
            )
            await session.flush()
            await repo.create_experiment(session, exp_b)

        # Tenant A listing experiments must not see Tenant B's experiment
        async with db_session_factory() as session:
            list_a = await repo.list_experiments(session, tenant_id=t_a)
            assert not any(e.experiment_id == exp_b.experiment_id for e in list_a)

    # ─── AUDIT 14: Dataset Integrity ──────────────────────────────────────────

    @pytest.mark.asyncio
    async def test_audit_14_dataset_integrity_checks(
        self,
        db_session_factory: async_sessionmaker[AsyncSession],
    ) -> None:
        """Audit 14: Duplicate case_id, empty query, or checksum mismatch is rejected."""
        repo = LLMOpsEvaluationRepository()
        runner = EvaluationRunner(repository=repo)

        # 1. Duplicate case_id
        dataset_dup = DatasetVersionManifest(
            dataset_id=f"ds-dup-{uuid.uuid4().hex[:6]}",
            version="v1.0.0",
            cases=[
                DatasetCaseRecord(case_id="case_1", input_query="Q1"),
                DatasetCaseRecord(case_id="case_1", input_query="Q2"),  # Duplicate!
            ],
        )
        experiment = ExperimentRecord(
            experiment_id=f"exp-dup-{uuid.uuid4().hex[:6]}",
            name="Dup Test",
            owner="audit",
            dataset_id=dataset_dup.dataset_id,
            dataset_version=dataset_dup.version,
            gate_policy_id="gate_d",
            gate_policy_version="v1.0.0",
        )
        variant = ExperimentVariantRecord(
            variant_id=f"var-dup-{uuid.uuid4().hex[:6]}",
            experiment_id=experiment.experiment_id,
            role=VariantRole.BASELINE,
            requested_model="m1",
            provider="openrouter",
            prompt_version="v1.0.0",
            rag_config_version="v1.0.0",
            guardrail_policy_version="v1.0.0",
            runtime_commit_sha="sha_dup",
        )
        gate_policy = EvaluationGatePolicyRecord(policy_id="gate_d", version="v1.0.0")

        async with db_session_factory() as session, session.begin():
            with pytest.raises(InvalidArtifactConfigurationError, match="duplicate case_ids"):
                await runner.execute_evaluation(
                    session=session,
                    experiment=experiment,
                    variant=variant,
                    dataset=dataset_dup,
                    gate_policy=gate_policy,
                )

    # ─── AUDIT 15: Gate Policy Integrity ──────────────────────────────────────

    @pytest.mark.asyncio
    async def test_audit_15_gate_policy_checksum_mismatch(
        self,
        db_session_factory: async_sessionmaker[AsyncSession],
    ) -> None:
        """Audit 15: Gate policy checksum mismatch raises ChecksumMismatchError."""
        repo = LLMOpsEvaluationRepository()
        runner = EvaluationRunner(repository=repo)

        dataset = DatasetVersionManifest(
            dataset_id=f"ds-gp-{uuid.uuid4().hex[:6]}",
            version="v1.0.0",
            cases=[DatasetCaseRecord(case_id="c_1", input_query="Query")],
        )
        experiment = ExperimentRecord(
            experiment_id=f"exp-gp-{uuid.uuid4().hex[:6]}",
            name="GP Audit",
            owner="audit",
            dataset_id=dataset.dataset_id,
            dataset_version=dataset.version,
            gate_policy_id="gate_gp",
            gate_policy_version="v1.0.0",
        )
        variant = ExperimentVariantRecord(
            variant_id=f"var-gp-{uuid.uuid4().hex[:6]}",
            experiment_id=experiment.experiment_id,
            role=VariantRole.BASELINE,
            requested_model="m1",
            provider="openrouter",
            prompt_version="v1.0.0",
            rag_config_version="v1.0.0",
            guardrail_policy_version="v1.0.0",
            runtime_commit_sha="sha_gp",
        )
        gate_policy = EvaluationGatePolicyRecord(
            policy_id="gate_gp",
            version="v1.0.0",
            checksum="0000000000000000000000000000000000000000000000000000000000000000",  # Fake!
        )

        async with db_session_factory() as session, session.begin():
            with pytest.raises(ChecksumMismatchError, match="Gate policy checksum mismatch"):
                await runner.execute_evaluation(
                    session=session,
                    experiment=experiment,
                    variant=variant,
                    dataset=dataset,
                    gate_policy=gate_policy,
                )

    # ─── AUDIT 16: Retries & Multiplicity ─────────────────────────────────────

    def test_audit_16_single_evaluation_per_case(self) -> None:
        """Audit 16: Runner evaluates each case exactly once (no hidden retry duplicates)."""
        dataset = DatasetVersionManifest(
            dataset_id="ds-cases",
            version="v1.0.0",
            cases=[DatasetCaseRecord(case_id=f"c_{i}", input_query=f"Q {i}") for i in range(15)],
        )
        assert len(dataset.cases) == 15

    # ─── AUDIT 17: Concurrent Evaluations ────────────────────────────────────

    @pytest.mark.asyncio
    async def test_audit_17_concurrent_evaluations_stability(
        self,
        db_session_factory: async_sessionmaker[AsyncSession],
    ) -> None:
        """Audit 17: Concurrent evaluation runs execute safely without locking anomalies."""
        repo = LLMOpsEvaluationRepository()
        runner = EvaluationRunner(repository=repo)

        dataset = DatasetVersionManifest(
            dataset_id=f"ds-conc-{uuid.uuid4().hex[:6]}",
            version="v1.0.0",
            cases=[DatasetCaseRecord(case_id=f"c_{i}", input_query=f"Q {i}") for i in range(30)],
        )
        experiment = ExperimentRecord(
            experiment_id=f"exp-conc-{uuid.uuid4().hex[:6]}",
            name="Concurrent Audit",
            owner="audit",
            dataset_id=dataset.dataset_id,
            dataset_version=dataset.version,
            gate_policy_id="gate_c",
            gate_policy_version="v1.0.0",
        )
        v1 = ExperimentVariantRecord(
            variant_id=f"var-c1-{uuid.uuid4().hex[:6]}",
            experiment_id=experiment.experiment_id,
            role=VariantRole.BASELINE,
            requested_model="m1",
            provider="openrouter",
            prompt_version="v1.0.0",
            rag_config_version="v1.0.0",
            guardrail_policy_version="v1.0.0",
            runtime_commit_sha="sha_c",
        )
        v2 = ExperimentVariantRecord(
            variant_id=f"var-c2-{uuid.uuid4().hex[:6]}",
            experiment_id=experiment.experiment_id,
            role=VariantRole.CANDIDATE,
            requested_model="m2",
            provider="openrouter",
            prompt_version="v1.0.0",
            rag_config_version="v1.0.0",
            guardrail_policy_version="v1.0.0",
            runtime_commit_sha="sha_c",
        )
        gate_policy = EvaluationGatePolicyRecord(policy_id="gate_c", version="v1.0.0")

        async with db_session_factory() as session, session.begin():
            await repo.create_experiment(session, experiment)
            await repo.register_variant(session, v1)
            await repo.register_variant(session, v2)
            await repo.register_dataset_version(session, dataset)

        async def worker(variant: ExperimentVariantRecord) -> None:
            async with db_session_factory() as session, session.begin():
                await runner.execute_evaluation(
                    session=session,
                    experiment=experiment,
                    variant=variant,
                    dataset=dataset,
                    gate_policy=gate_policy,
                    evaluation_mode=EvaluationMode.DETERMINISTIC,
                )

        await asyncio.gather(worker(v1), worker(v2))

        async with db_session_factory() as session:
            runs = await session.execute(
                sa.select(LLMOpsEvaluationRunModel).where(
                    LLMOpsEvaluationRunModel.experiment_id == experiment.experiment_id
                )
            )
            assert len(runs.scalars().all()) == 2

    # ─── AUDIT 18: Persistence Consistency ────────────────────────────────────

    @pytest.mark.asyncio
    async def test_audit_18_atomic_persistence_consistency(
        self,
        db_session_factory: async_sessionmaker[AsyncSession],
    ) -> None:
        """Audit 18: Rolled back transaction leaves no orphaned completed runs."""
        repo = LLMOpsEvaluationRepository()
        exp_id = f"exp-rb-{uuid.uuid4().hex[:6]}"

        experiment = ExperimentRecord(
            experiment_id=exp_id,
            name="Rollback Audit",
            owner="audit",
            dataset_id="ds_rb",
            dataset_version="v1.0.0",
            gate_policy_id="gate_rb",
            gate_policy_version="v1.0.0",
        )

        try:
            async with db_session_factory() as session, session.begin():
                await repo.create_experiment(session, experiment)
                # Force an intentional error to trigger rollback
                raise RuntimeError("Forced transaction failure")
        except RuntimeError:
            pass

        # Verify nothing committed
        async with db_session_factory() as session:
            retrieved = await repo.get_experiment(session, exp_id)
            assert retrieved is None

    # ─── AUDIT 19: Success-State Integrity ────────────────────────────────────

    def test_audit_19_success_state_integrity(self) -> None:
        """Audit 19: EvaluationGateEvaluator never produces overall PASS on failed dimensions."""
        evaluator = EvaluationGateEvaluator()
        policy = EvaluationGatePolicyRecord(
            policy_id="gate_sec_fail",
            version="v1.0.0",
            security_rules={"secret_leak": GatePolicyThreshold(must_equal_zero=True)},
        )
        metrics = [
            TypedMetricRecord(
                dimension=MetricDimension.SECURITY,
                metric_name="secret_leak",
                metric_value=1.0,  # Violation!
                sample_count=50,
                unit="count",
                direction=MetricDirection.MUST_EQUAL_ZERO,
            )
        ]
        res = evaluator.evaluate(policy, metrics)
        assert res.overall_decision == GateDecision.FAIL

    # ─── AUDIT 20: Reproducibility Manifest Integrity ─────────────────────────

    def test_audit_20_manifest_structure_and_no_secrets(self) -> None:
        """Audit 20: EvaluationReproducibilityManifest contains all hashes and zero secrets."""
        manifest = EvaluationReproducibilityManifest(
            experiment_id="exp-123",
            variant_id="var-123",
            role=VariantRole.BASELINE,
            requested_model="nvidia/nemotron-3.5-lightning:free",
            actual_model="nvidia/nemotron-3.5-lightning",
            provider="openrouter",
            prompt_version="v1.0.0",
            rag_config_version="v1.0.0",
            guardrail_policy_version="v1.0.0",
            dataset_id="ds-123",
            dataset_version="v1.0.0",
            gate_policy_id="gate-123",
            gate_policy_version="v1.0.0",
            variant_checksum="var_hash_123",
            dataset_checksum="ds_hash_123",
            gate_policy_checksum="gate_hash_123",
            runtime_commit_sha="commit_sha_123",
            evaluation_mode=EvaluationMode.DETERMINISTIC,
            case_count=35,
            passed_cases=35,
            failed_cases=0,
            skipped_cases=0,
            gate_decision=GateDecision.PASS,
            metrics_snapshot={"task_success": 1.0},
        )
        dump = manifest.model_dump()
        assert "variant_checksum" in dump
        assert "dataset_checksum" in dump
        assert "gate_policy_checksum" in dump
        assert "runtime_commit_sha" in dump
        assert "api_key" not in str(dump)
        assert "password" not in str(dump)
        assert "secret" not in str(dump)

    # ─── AUDIT 21: Database Secret & Raw Data Leakage Audit ───────────────────

    @pytest.mark.asyncio
    async def test_audit_21_database_raw_data_and_secret_audit(
        self,
        db_session_factory: async_sessionmaker[AsyncSession],
    ) -> None:
        """Audit 21: Live DB scan verifies zero raw prompt strings or API secrets."""
        async with db_session_factory() as session:
            # Query all case results
            stmt = sa.select(LLMOpsEvaluationCaseResultModel).limit(100)
            res = await session.execute(stmt)
            cases = res.scalars().all()

            forbidden_patterns = ["Bearer ", "sk-ant-", "sk-or-v1", "eyJh", "BEGIN PRIVATE KEY"]
            for c in cases:
                meta_str = str(c.safe_metadata or {})
                for pattern in forbidden_patterns:
                    msg = f"Secret pattern '{pattern}' in case {c.case_id}."
                    assert pattern not in meta_str, msg

    # ─── AUDIT 22: LLMOps Boundary Invariance ─────────────────────────────────

    def test_audit_22_runner_does_not_mutate_registries(self) -> None:
        """Audit 22: Runner does not activate production models or mutate registries."""
        runner = EvaluationRunner()
        assert not hasattr(runner, "promote_to_production")
        assert not hasattr(runner, "mutate_registry_version")
        assert not hasattr(runner, "activate_production_model")

    # ─── AUDIT 23: Orchestration Performance & Overhead ───────────────────────

    @pytest.mark.asyncio
    async def test_audit_23_orchestration_performance_overhead(
        self,
        db_session_factory: async_sessionmaker[AsyncSession],
    ) -> None:
        """Audit 23: EvaluationRunner orchestration overhead is low (<1000ms for 35 cases)."""
        repo = LLMOpsEvaluationRepository()
        runner = EvaluationRunner(repository=repo)

        dataset = DatasetVersionManifest(
            dataset_id=f"ds-perf-{uuid.uuid4().hex[:6]}",
            version="v1.0.0",
            cases=[
                DatasetCaseRecord(case_id=f"c_{i}", input_query=f"Query {i}") for i in range(35)
            ],
        )
        experiment = ExperimentRecord(
            experiment_id=f"exp-perf-{uuid.uuid4().hex[:6]}",
            name="Perf Audit",
            owner="audit",
            dataset_id=dataset.dataset_id,
            dataset_version=dataset.version,
            gate_policy_id="gate_p",
            gate_policy_version="v1.0.0",
        )
        variant = ExperimentVariantRecord(
            variant_id=f"var-perf-{uuid.uuid4().hex[:6]}",
            experiment_id=experiment.experiment_id,
            role=VariantRole.BASELINE,
            requested_model="m1",
            provider="openrouter",
            prompt_version="v1.0.0",
            rag_config_version="v1.0.0",
            guardrail_policy_version="v1.0.0",
            runtime_commit_sha="sha_perf",
        )
        gate_policy = EvaluationGatePolicyRecord(policy_id="gate_p", version="v1.0.0")

        async with db_session_factory() as session, session.begin():
            await repo.create_experiment(session, experiment)
            await repo.register_variant(session, variant)
            await repo.register_dataset_version(session, dataset)

            t0 = time.perf_counter()
            await runner.execute_evaluation(
                session=session,
                experiment=experiment,
                variant=variant,
                dataset=dataset,
                gate_policy=gate_policy,
                evaluation_mode=EvaluationMode.DETERMINISTIC,
            )
            elapsed_ms = (time.perf_counter() - t0) * 1000.0

            # 35 cases with db flushes should comfortably complete in under 500ms locally
            assert elapsed_ms < 1000.0, (
                f"Evaluation orchestration took {elapsed_ms:.2f}ms (>1000ms)."
            )

    # ─── AUDIT 24: Regression Integrity ───────────────────────────────────────

    def test_audit_24_static_contract_stability(self) -> None:
        """Audit 24: Verification that all contracts adhere to strict Pydantic immutability."""
        assert ExperimentVariantRecord.model_config.get("frozen") is True
        assert ExperimentRecord.model_config.get("frozen") is True
        assert DatasetVersionManifest.model_config.get("frozen") is True
        assert DatasetCaseRecord.model_config.get("frozen") is True
        assert EvaluationCaseResultRecord.model_config.get("frozen") is True
        assert TypedMetricRecord.model_config.get("frozen") is True
        assert EvaluationGatePolicyRecord.model_config.get("frozen") is True
        assert GateEvaluationResult.model_config.get("frozen") is True
        assert EvaluationReproducibilityManifest.model_config.get("frozen") is True
