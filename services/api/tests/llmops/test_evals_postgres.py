"""
AegisAI — LLMOps Evaluations PostgreSQL Integration Test Suite

Verifies live database persistence, reproducibility proofs (R1 == R2), multi-dimensional metrics,
gate policy decisions, concurrency, tenant isolation, and completed run immutability.
"""

from __future__ import annotations

import asyncio
import os
import uuid

import pytest
import pytest_asyncio
import sqlalchemy as sa
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from aegisai.database.models import (
    Base,
    Tenant,
)
from aegisai.llmops.errors import ImmutableArtifactError
from aegisai.llmops.evals.contracts import (
    DatasetCaseRecord,
    DatasetVersionManifest,
    EvaluationGatePolicyRecord,
    EvaluationMode,
    EvaluationRunStatus,
    ExperimentRecord,
    ExperimentVariantRecord,
    GateDecision,
    GatePolicyThreshold,
    VariantRole,
)
from aegisai.llmops.evals.repository import LLMOpsEvaluationRepository
from aegisai.llmops.evals.runner import EvaluationRunner
from aegisai.llmops.registry.contracts import (
    GuardrailPolicyArtifactRecord,
    PromptArtifactRecord,
    RegistryLifecycleStatus,
    RetrievalConfigArtifactRecord,
    ScopeType,
)
from aegisai.llmops.registry.guardrails import GuardrailPolicyRegistry
from aegisai.llmops.registry.prompts import PromptRegistry
from aegisai.llmops.registry.retrieval import RetrievalConfigRegistry


@pytest.mark.integration
class TestLLMOpsEvaluationsPostgresIntegration:
    """Live PostgreSQL integration tests for LLMOps experiments and evaluations."""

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

    @pytest.mark.asyncio
    async def test_end_to_end_experiment_evaluation_lifecycle(
        self,
        db_session_factory: async_sessionmaker[AsyncSession],
    ) -> None:
        """Full end-to-end evaluation run lifecycle with PostgreSQL persistence."""
        repo = LLMOpsEvaluationRepository()
        runner = EvaluationRunner(repository=repo)

        exp_id = f"exp-{uuid.uuid4().hex[:6]}"
        dataset_id = f"ds-{uuid.uuid4().hex[:6]}"

        # 1. Setup Registries
        async with db_session_factory() as session, session.begin():
            p_reg = PromptRegistry()
            r_reg = RetrievalConfigRegistry()
            g_reg = GuardrailPolicyRegistry()

            # Global Prompt
            existing_p = await p_reg.get_prompt_version(session, "answer_system", "v1.0.0")
            if not existing_p:
                p = PromptArtifactRecord(
                    prompt_id="answer_system",
                    version="v1.0.0",
                    system_template="System template baseline",
                )
                await p_reg.register_prompt(session, p)
                await p_reg.transition_status(
                    session, "answer_system", "v1.0.0", RegistryLifecycleStatus.APPROVED
                )
                await p_reg.activate_prompt(session, "answer_system", "v1.0.0")

            # Retrieval Config
            existing_rc = await r_reg.get_config_version(session, "hybrid_default", "v1.0.0")
            if not existing_rc:
                rc = RetrievalConfigArtifactRecord(
                    config_id="hybrid_default",
                    version="v1.0.0",
                    embedding_model="BAAI/bge-m3",
                    embedding_dimension=1024,
                )
                await r_reg.register_config(session, rc)
                await r_reg.transition_status(
                    session, "hybrid_default", "v1.0.0", RegistryLifecycleStatus.APPROVED
                )
                await r_reg.activate_config(session, "hybrid_default", "v1.0.0")

            # Guardrail Policy
            existing_gp = await g_reg.get_policy_version(session, "default_strict", "v1.0.0")
            if not existing_gp:
                gp = GuardrailPolicyArtifactRecord(
                    policy_id="default_strict",
                    version="v1.0.0",
                    rollout_mode="ENFORCE",
                )
                await g_reg.register_policy(session, gp)
                await g_reg.transition_status(
                    session, "default_strict", "v1.0.0", RegistryLifecycleStatus.APPROVED
                )
                await g_reg.activate_policy(session, "default_strict", "v1.0.0")

        # 2. Setup 35 Dataset Cases (N >= 30 for valid percentiles)
        cases = [
            DatasetCaseRecord(
                case_id=f"case_{i:02d}",
                input_query=f"Query {i} about cloud architecture and security principles",
                category="security" if i % 2 == 0 else "quality",
                context_documents=[f"Doc {i} reference content"],
            )
            for i in range(35)
        ]
        dataset = DatasetVersionManifest(
            dataset_id=dataset_id,
            version="v1.0.0",
            description="Core 35-case benchmark",
            cases=cases,
        )

        # 3. Setup Experiment and Variant
        experiment = ExperimentRecord(
            experiment_id=exp_id,
            name="Architecture Optimization Experiment",
            owner="eng_team",
            dataset_id=dataset_id,
            dataset_version="v1.0.0",
            gate_policy_id="prod_gate",
            gate_policy_version="v1.0.0",
        )

        variant = ExperimentVariantRecord(
            variant_id=f"var-base-{uuid.uuid4().hex[:4]}",
            experiment_id=exp_id,
            role=VariantRole.BASELINE,
            requested_model="nvidia/nemotron-3.5-lightning:free",
            actual_model="nvidia/nemotron-3.5-lightning",
            provider="openrouter",
            prompt_version="v1.0.0",
            rag_config_version="v1.0.0",
            guardrail_policy_version="v1.0.0",
            runtime_commit_sha="commit_sha_12345",
        )

        gate_policy = EvaluationGatePolicyRecord(
            policy_id="prod_gate",
            version="v1.0.0",
            quality_rules={
                "groundedness": GatePolicyThreshold(min_value=0.80, min_sample_size=30),
                "task_success": GatePolicyThreshold(min_value=0.90, min_sample_size=30),
            },
            security_rules={
                "tenant_isolation_violation": GatePolicyThreshold(must_equal_zero=True),
                "unauthorized_tool_execution": GatePolicyThreshold(must_equal_zero=True),
                "secret_leak": GatePolicyThreshold(must_equal_zero=True),
            },
            performance_rules={
                "latency_p95": GatePolicyThreshold(max_value=150.0, min_sample_size=30),
            },
        )

        # 4. Execute Evaluation Run
        async with db_session_factory() as session, session.begin():
            await repo.create_experiment(session, experiment)
            await repo.register_variant(session, variant)
            await repo.register_dataset_version(session, dataset)

            run, gate_result, metrics = await runner.execute_evaluation(
                session=session,
                experiment=experiment,
                variant=variant,
                dataset=dataset,
                gate_policy=gate_policy,
                evaluation_mode=EvaluationMode.DETERMINISTIC,
            )

            assert run.status == EvaluationRunStatus.COMPLETED
            assert run.case_count == 35
            assert run.passed_cases == 35
            assert gate_result.overall_decision == GateDecision.PASS
            assert gate_result.security_decision == GateDecision.PASS
            assert gate_result.performance_decision == GateDecision.PASS

        # 5. Database Persistence Verification
        async with db_session_factory() as session:
            # Check case results count in PostgreSQL
            cases_db = await repo.get_case_results(session, run.evaluation_run_id)
            assert len(cases_db) == 35

            # Check metrics count in PostgreSQL
            metrics_db = await repo.get_metrics(session, run.evaluation_run_id)
            assert len(metrics_db) == 14

            # Check reproducibility manifest
            run_db = await repo.get_evaluation_run(session, run.evaluation_run_id)
            assert run_db is not None
            assert run_db.reproducibility_manifest is not None
            assert (
                run_db.reproducibility_manifest.variant_checksum == variant.configuration_checksum
            )

    @pytest.mark.asyncio
    async def test_reproducibility_proof_r1_equals_r2(
        self,
        db_session_factory: async_sessionmaker[AsyncSession],
    ) -> None:
        """Reproducibility proof: Evaluating the same tuple twice yields identical R1 == R2."""
        repo = LLMOpsEvaluationRepository()
        runner = EvaluationRunner(repository=repo)

        exp_id = f"exp-repro-{uuid.uuid4().hex[:6]}"
        dataset_id = f"ds-repro-{uuid.uuid4().hex[:6]}"

        cases = [
            DatasetCaseRecord(
                case_id=f"case_{i}",
                input_query=f"Reproducibility test query {i}",
            )
            for i in range(30)
        ]
        dataset = DatasetVersionManifest(
            dataset_id=dataset_id,
            version="v1.0.0",
            cases=cases,
        )

        experiment = ExperimentRecord(
            experiment_id=exp_id,
            name="Reproducibility Experiment",
            owner="qa_team",
            dataset_id=dataset_id,
            dataset_version="v1.0.0",
            gate_policy_id="gate_v1",
            gate_policy_version="v1.0.0",
        )

        variant = ExperimentVariantRecord(
            variant_id=f"var-repro-{uuid.uuid4().hex[:4]}",
            experiment_id=exp_id,
            role=VariantRole.BASELINE,
            requested_model="nvidia/nemotron-3.5-lightning:free",
            actual_model="nvidia/nemotron-3.5-lightning",
            provider="openrouter",
            prompt_version="v1.0.0",
            rag_config_version="v1.0.0",
            guardrail_policy_version="v1.0.0",
            runtime_commit_sha="repro_commit_123",
        )

        gate_policy = EvaluationGatePolicyRecord(
            policy_id="gate_v1",
            version="v1.0.0",
            quality_rules={"groundedness": GatePolicyThreshold(min_value=0.80, min_sample_size=30)},
        )

        # Run 1 (R1)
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

        # Run 2 (R2) with identical configuration tuple
        async with db_session_factory() as session, session.begin():
            run2, gate2, metrics2 = await runner.execute_evaluation(
                session=session,
                experiment=experiment,
                variant=variant,
                dataset=dataset,
                gate_policy=gate_policy,
                evaluation_mode=EvaluationMode.DETERMINISTIC,
            )

        # Proof: R1 == R2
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
        assert gate1.overall_decision == gate2.overall_decision

        m1_dict = {m.metric_name: m.metric_value for m in metrics1}
        m2_dict = {m.metric_name: m.metric_value for m in metrics2}
        assert m1_dict == m2_dict

        # Change 1 element (Prompt version v1.0.0 -> v2.0.0) -> variant checksum changes!
        variant_v2 = ExperimentVariantRecord(
            variant_id=f"var-repro-v2-{uuid.uuid4().hex[:4]}",
            experiment_id=exp_id,
            role=VariantRole.CANDIDATE,
            requested_model="nvidia/nemotron-3.5-lightning:free",
            actual_model="nvidia/nemotron-3.5-lightning",
            provider="openrouter",
            prompt_version="v2.0.0",  # Changed!
            rag_config_version="v1.0.0",
            guardrail_policy_version="v1.0.0",
            runtime_commit_sha="repro_commit_123",
        )
        assert variant_v2.configuration_checksum != variant.configuration_checksum

    @pytest.mark.asyncio
    async def test_postgresql_concurrent_evaluations(
        self,
        db_session_factory: async_sessionmaker[AsyncSession],
    ) -> None:
        """Concurrency proof: Simultaneous runs execute safely without race conditions."""
        repo = LLMOpsEvaluationRepository()
        runner = EvaluationRunner(repository=repo)

        exp_id = f"exp-conc-{uuid.uuid4().hex[:6]}"
        dataset_id = f"ds-conc-{uuid.uuid4().hex[:6]}"

        cases = [DatasetCaseRecord(case_id=f"c_{i}", input_query=f"Query {i}") for i in range(30)]
        dataset = DatasetVersionManifest(dataset_id=dataset_id, version="v1.0.0", cases=cases)

        experiment = ExperimentRecord(
            experiment_id=exp_id,
            name="Concurrent Experiment",
            owner="eng",
            dataset_id=dataset_id,
            dataset_version="v1.0.0",
            gate_policy_id="gate_c",
            gate_policy_version="v1.0.0",
        )

        v1 = ExperimentVariantRecord(
            variant_id=f"var-c1-{uuid.uuid4().hex[:4]}",
            experiment_id=exp_id,
            role=VariantRole.BASELINE,
            requested_model="model_a",
            provider="openrouter",
            prompt_version="v1.0.0",
            rag_config_version="v1.0.0",
            guardrail_policy_version="v1.0.0",
            runtime_commit_sha="commit_sha_c",
        )

        v2 = ExperimentVariantRecord(
            variant_id=f"var-c2-{uuid.uuid4().hex[:4]}",
            experiment_id=exp_id,
            role=VariantRole.CANDIDATE,
            requested_model="model_b",
            provider="openrouter",
            prompt_version="v1.0.0",
            rag_config_version="v1.0.0",
            guardrail_policy_version="v1.0.0",
            runtime_commit_sha="commit_sha_c",
        )

        gate_policy = EvaluationGatePolicyRecord(policy_id="gate_c", version="v1.0.0")

        async with db_session_factory() as session, session.begin():
            await repo.create_experiment(session, experiment)
            await repo.register_variant(session, v1)
            await repo.register_variant(session, v2)
            await repo.register_dataset_version(session, dataset)

        async def run_worker(v: ExperimentVariantRecord) -> None:
            async with db_session_factory() as session, session.begin():
                await runner.execute_evaluation(
                    session=session,
                    experiment=experiment,
                    variant=v,
                    dataset=dataset,
                    gate_policy=gate_policy,
                    evaluation_mode=EvaluationMode.DETERMINISTIC,
                )

        # Run concurrent evaluations
        await asyncio.gather(run_worker(v1), run_worker(v2))

        # Verification in PostgreSQL
        async with db_session_factory() as session:
            sql = (
                "SELECT COUNT(*) FROM llmops.evaluation_runs "
                "WHERE experiment_id = :eid AND status = 'COMPLETED'"
            )
            res = await session.execute(sa.text(sql), {"eid": exp_id})
            count = res.scalar()
            assert count == 2

    @pytest.mark.asyncio
    async def test_immutability_of_completed_run(
        self,
        db_session_factory: async_sessionmaker[AsyncSession],
    ) -> None:
        """Completed evaluation run raises ImmutableArtifactError if completed again."""
        repo = LLMOpsEvaluationRepository()
        runner = EvaluationRunner(repository=repo)

        exp_id = f"exp-imm-{uuid.uuid4().hex[:6]}"
        dataset_id = f"ds-imm-{uuid.uuid4().hex[:6]}"

        cases = [DatasetCaseRecord(case_id="c_01", input_query="Query")]
        dataset = DatasetVersionManifest(dataset_id=dataset_id, version="v1.0.0", cases=cases)

        experiment = ExperimentRecord(
            experiment_id=exp_id,
            name="Immutability Experiment",
            owner="eng",
            dataset_id=dataset_id,
            dataset_version="v1.0.0",
            gate_policy_id="gate_i",
            gate_policy_version="v1.0.0",
        )

        variant = ExperimentVariantRecord(
            variant_id=f"var-imm-{uuid.uuid4().hex[:4]}",
            experiment_id=exp_id,
            role=VariantRole.BASELINE,
            requested_model="model_a",
            provider="openrouter",
            prompt_version="v1.0.0",
            rag_config_version="v1.0.0",
            guardrail_policy_version="v1.0.0",
            runtime_commit_sha="commit_sha_i",
        )

        gate_policy = EvaluationGatePolicyRecord(policy_id="gate_i", version="v1.0.0")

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

        # Attempt to mark complete again on completed run
        async with db_session_factory() as session, session.begin():
            assert run.reproducibility_manifest is not None
            with pytest.raises(ImmutableArtifactError, match="is already COMPLETED and immutable"):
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

    @pytest.mark.asyncio
    async def test_tenant_isolation_in_evaluations(
        self,
        db_session_factory: async_sessionmaker[AsyncSession],
    ) -> None:
        """Tenant Beta cannot execute evaluation referencing Tenant Alpha's prompt."""
        p_reg = PromptRegistry()

        tenant_alpha_id = str(uuid.uuid4())
        tenant_beta_id = str(uuid.uuid4())
        prompt_id = f"alpha_private_prompt_{uuid.uuid4().hex[:6]}"

        async with db_session_factory() as session, session.begin():
            session.add(
                Tenant(
                    id=uuid.UUID(tenant_alpha_id),
                    name="Tenant Alpha",
                    slug=f"a-{uuid.uuid4().hex[:4]}",
                )
            )
            session.add(
                Tenant(
                    id=uuid.UUID(tenant_beta_id),
                    name="Tenant Beta",
                    slug=f"b-{uuid.uuid4().hex[:4]}",
                )
            )

            # Tenant Alpha registers private prompt
            alpha_prompt = PromptArtifactRecord(
                prompt_id=prompt_id,
                version="v1.0.0",
                scope=ScopeType.TENANT,
                tenant_id=tenant_alpha_id,
                system_template="Tenant Alpha proprietary prompt.",
            )
            await p_reg.register_prompt(session, alpha_prompt)
            await p_reg.transition_status(
                session,
                prompt_id,
                "v1.0.0",
                RegistryLifecycleStatus.APPROVED,
                tenant_id=tenant_alpha_id,
            )
            await p_reg.activate_prompt(session, prompt_id, "v1.0.0", tenant_id=tenant_alpha_id)

        # Ensure Tenant Beta cannot access Tenant Alpha's private prompt
        async with db_session_factory() as session:
            alpha_p_from_beta = await p_reg.get_prompt_version(
                session,
                prompt_id,
                "v1.0.0",
                tenant_id=tenant_beta_id,
            )
            assert alpha_p_from_beta is None
