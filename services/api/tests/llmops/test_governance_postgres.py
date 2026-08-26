"""
AegisAI — LLMOps Phase 7.7 Promotion & Rollback Governance PostgreSQL Integration Tests

Tests against live PostgreSQL:
- End-to-end promotion lifecycle: candidate (DRAFT) -> eval PASS -> approved -> atomic activation
  (v2 becomes ACTIVE, v1 becomes DEPRECATED, audit logged)
- Dual-approval enforcement: two-person separation, self-approval prevention, multi-party quorum
- End-to-end rollback execution: restoring known-good DEPRECATED v1 to ACTIVE
- Dangerous concurrency race: Admin A promoting v2 and Admin B promoting v3 concurrently
  -> PostgreSQL locks serialize -> exactly ONE version is ACTIVE in registry
- Multi-tenant boundary isolation: cross-tenant promotion and rollback access prevention
- Database secret scrubbing verification
"""

from __future__ import annotations

import asyncio
import os
import uuid

import pytest
import pytest_asyncio
import sqlalchemy as sa
from sqlalchemy.ext.asyncio import (
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)

from aegisai.auth.identity import AuthenticatedIdentity
from aegisai.database.models import (
    Base,
    LLMOpsModelRegistryModel,
    LLMOpsPromotionAuditEventModel,
    LLMOpsPromotionRequestModel,
    LLMOpsRollbackRequestModel,
    Tenant,
)
from aegisai.errors import BadRequestError, ConflictError, ForbiddenError
from aegisai.llmops.evals.contracts import (
    EvaluationMode,
    EvaluationReproducibilityManifest,
    EvaluationRunRecord,
    EvaluationRunStatus,
    ExperimentRecord,
    ExperimentStatus,
    ExperimentVariantRecord,
    GateDecision,
    VariantRole,
)
from aegisai.llmops.evals.repository import LLMOpsEvaluationRepository
from aegisai.llmops.governance.contracts import (
    ApprovalDecision,
    ApprovalMode,
    ArtifactType,
    PromotionPolicyRecord,
    PromotionStatus,
    RollbackStatus,
)
from aegisai.llmops.governance.repository import LLMOpsGovernanceRepository
from aegisai.llmops.governance.service import LLMOpsGovernanceService
from aegisai.llmops.registry.contracts import (
    ModelArtifactRecord,
    ModelCapabilities,
    PromptArtifactRecord,
    RegistryLifecycleStatus,
    ScopeType,
)
from aegisai.llmops.registry.models import ModelRegistry
from aegisai.llmops.registry.prompts import PromptRegistry

RUN_INTEGRATION = os.getenv("AEGIS_INTEGRATION_TESTS", "0") == "1"
pytestmark = pytest.mark.skipif(
    not RUN_INTEGRATION,
    reason="PostgreSQL integration tests disabled (AEGIS_INTEGRATION_TESTS != 1)",
)


@pytest_asyncio.fixture
async def db_session_factory() -> async_sessionmaker[AsyncSession]:
    """Ensure schema exists and provide async sessionmaker."""
    if os.environ.get("AEGIS_INTEGRATION_TESTS") != "1":
        pytest.skip("AEGIS_INTEGRATION_TESTS=1 not set. Skipping live DB tests.")

    test_db_url = os.environ.get(
        "DATABASE_URL", "postgresql+asyncpg://aegisai:aegisai_dev@localhost:5432/aegisai_test"
    )
    engine = create_async_engine(test_db_url, echo=False)
    session_factory = async_sessionmaker(bind=engine, expire_on_commit=False)

    async with engine.begin() as conn:
        await conn.execute(sa.text("CREATE SCHEMA IF NOT EXISTS llmops;"))
        await conn.run_sync(Base.metadata.create_all)

    yield session_factory
    await engine.dispose()


class TestLLMOpsGovernancePostgresIntegration:
    """Integration test suite for governed promotion, dual approval, concurrency, and rollback."""

    def _make_admin_identity(
        self,
        user_id: str = "admin-1",
        tenant_id: str | None = None,
    ) -> AuthenticatedIdentity:
        return AuthenticatedIdentity(
            user_id=user_id,
            tenant_id=tenant_id or "00000000-0000-0000-0000-000000000000",
            roles=["admin"],
            issuer="https://auth.aegisai.internal",
            subject=user_id,
            claims={"role": "admin"},
        )

    def _make_eval_run(
        self,
        run_id: str,
        variant_checksum: str,
        gate_decision: GateDecision = GateDecision.PASS,
    ) -> EvaluationRunRecord:
        return EvaluationRunRecord(
            evaluation_run_id=run_id,
            experiment_id="exp-gov-1",
            variant_id=f"var-{run_id[:8]}",
            dataset_id="dataset-eval-1",
            dataset_version="1.0",
            gate_policy_id="gate-policy-1",
            gate_policy_version="1.0",
            gate_policy_checksum="sha_gate_1",
            runtime_commit_sha="commit_sha_gov",
            status=EvaluationRunStatus.COMPLETED,
            reproducibility_manifest=EvaluationReproducibilityManifest(
                experiment_id="exp-gov-1",
                variant_id=f"var-{run_id[:8]}",
                role=VariantRole.CANDIDATE,
                requested_model="model-gov-test",
                provider="openrouter",
                prompt_version="1.0",
                rag_config_version="1.0",
                guardrail_policy_version="1.0",
                runtime_commit_sha="commit_sha_gov",
                variant_checksum=variant_checksum,
                dataset_id="dataset-eval-1",
                dataset_version="1.0",
                dataset_checksum="sha_ds_1",
                gate_policy_id="gate-policy-1",
                gate_policy_version="1.0",
                gate_policy_checksum="sha_gate_1",
                evaluation_mode=EvaluationMode.DETERMINISTIC,
                case_count=50,
                passed_cases=50 if gate_decision == GateDecision.PASS else 25,
                failed_cases=0 if gate_decision == GateDecision.PASS else 25,
                skipped_cases=0,
                gate_decision=gate_decision,
            ),
        )

    @pytest.mark.asyncio
    async def test_end_to_end_single_approval_promotion_and_activation(
        self,
        db_session_factory: async_sessionmaker[AsyncSession],
    ) -> None:
        """Verify candidate promotion v2 activates and atomically deprecates v1."""
        model_repo = ModelRegistry()
        eval_repo = LLMOpsEvaluationRepository()
        gov_service = LLMOpsGovernanceService(model_repo=model_repo, eval_repo=eval_repo)

        model_id = f"model_{uuid.uuid4().hex[:8]}"
        admin_identity = self._make_admin_identity("admin_alice")

        # 1. Register Single-Approver Policy, v1 (APPROVED) and v2 (DRAFT)
        single_policy = PromotionPolicyRecord(
            name="Single Approver Model Policy",
            artifact_type=ArtifactType.MODEL,
            scope=ScopeType.GLOBAL,
            approval_mode=ApprovalMode.SINGLE_APPROVER,
            require_two_person_separation=False,
            require_evaluation=True,
        )
        gov_repo = LLMOpsGovernanceRepository()
        v1 = ModelArtifactRecord(
            model_id=model_id,
            version="1.0.0",
            provider_name="openrouter",
            requested_model=model_id,
            actual_serving_model=f"openai/{model_id}",
            display_name=f"Model {model_id} v1",
            capabilities=ModelCapabilities(),
            status=RegistryLifecycleStatus.APPROVED,
        )
        v2 = ModelArtifactRecord(
            model_id=model_id,
            version="2.0.0",
            provider_name="openrouter",
            requested_model=model_id,
            actual_serving_model=f"openai/{model_id}",
            display_name=f"Model {model_id} v2",
            capabilities=ModelCapabilities(),
            status=RegistryLifecycleStatus.DRAFT,
        )

        async with db_session_factory() as session, session.begin():
            await gov_repo.upsert_promotion_policy(session, single_policy)
            await model_repo.register_model(session, v1)
            await model_repo.activate_model(session, model_id, "1.0.0", actor="admin_init")
            await model_repo.register_model(session, v2)

        # 2. Register Completed Evaluation Run with Gate PASS for v2
        exp_id = f"exp_gov_{uuid.uuid4().hex[:8]}"
        var_id = f"var_{uuid.uuid4().hex[:8]}"
        exp = ExperimentRecord(
            experiment_id=exp_id,
            name="Governance Test Exp",
            owner="admin_alice",
            dataset_id="dataset-eval-1",
            dataset_version="1.0",
            gate_policy_id="gate-policy-1",
            gate_policy_version="1.0",
            status=ExperimentStatus.COMPLETED,
        )
        variant = ExperimentVariantRecord(
            variant_id=var_id,
            experiment_id=exp_id,
            role=VariantRole.CANDIDATE,
            requested_model=model_id,
            provider="openrouter",
            prompt_version="1.0",
            rag_config_version="1.0",
            guardrail_policy_version="1.0",
            runtime_commit_sha="commit_sha_gov",
            configuration_checksum=v2.checksum,
        )
        run_id = str(uuid.uuid4())
        eval_run = EvaluationRunRecord(
            evaluation_run_id=run_id,
            experiment_id=exp_id,
            variant_id=var_id,
            dataset_id="dataset-eval-1",
            dataset_version="1.0",
            gate_policy_id="gate-policy-1",
            gate_policy_version="1.0",
            gate_policy_checksum="sha_gate_1",
            runtime_commit_sha="commit_sha_gov",
            status=EvaluationRunStatus.COMPLETED,
            reproducibility_manifest=EvaluationReproducibilityManifest(
                experiment_id=exp_id,
                variant_id=var_id,
                role=VariantRole.CANDIDATE,
                requested_model=model_id,
                provider="openrouter",
                prompt_version="1.0",
                rag_config_version="1.0",
                guardrail_policy_version="1.0",
                runtime_commit_sha="commit_sha_gov",
                variant_checksum=v2.checksum,
                dataset_id="dataset-eval-1",
                dataset_version="1.0",
                dataset_checksum="sha_ds_1",
                gate_policy_id="gate-policy-1",
                gate_policy_version="1.0",
                gate_policy_checksum="sha_gate_1",
                evaluation_mode=EvaluationMode.DETERMINISTIC,
                case_count=50,
                passed_cases=50,
                failed_cases=0,
                skipped_cases=0,
                gate_decision=GateDecision.PASS,
            ),
        )

        async with db_session_factory() as session, session.begin():
            await eval_repo.create_experiment(session, exp)
            await eval_repo.register_variant(session, variant)
            await eval_repo.create_evaluation_run(session, eval_run)

        # 3. Submit Promotion Request for v2
        async with db_session_factory() as session, session.begin():
            promo_req = await gov_service.request_promotion(
                session=session,
                artifact_type=ArtifactType.MODEL,
                artifact_id=model_id,
                candidate_version="2.0.0",
                scope=ScopeType.GLOBAL,
                tenant_id=None,
                evaluation_run_id=run_id,
                reason="Performance benchmark passed",
                identity=admin_identity,
                policy_id=single_policy.policy_id,
            )
            assert promo_req.status == PromotionStatus.REQUESTED
            assert len(promo_req.evidence_fingerprint) == 64

        # 4. Approve Promotion Request
        async with db_session_factory() as session, session.begin():
            activated_req = await gov_service.approve_promotion(
                session=session,
                promotion_id=promo_req.promotion_id,
                identity=admin_identity,
                decision=ApprovalDecision.APPROVED,
                reason="Verified in staging",
            )
            assert activated_req.status == PromotionStatus.ACTIVATED

        # 5. Verify Registry State: v2 is ACTIVE, v1 is DEPRECATED
        async with db_session_factory() as session:
            active_m = await model_repo.get_active_model(session, model_id)
            assert active_m is not None
            assert active_m.version == "2.0.0"
            assert active_m.status == RegistryLifecycleStatus.ACTIVE

            v1_m = await model_repo.get_model_version(session, model_id, "1.0.0")
            assert v1_m is not None
            assert v1_m.status == RegistryLifecycleStatus.DEPRECATED

    @pytest.mark.asyncio
    async def test_end_to_end_dual_approval_workflow(
        self,
        db_session_factory: async_sessionmaker[AsyncSession],
    ) -> None:
        """Verify dual approval enforcement, two-person separation, and activation."""
        model_repo = ModelRegistry()
        gov_repo = LLMOpsGovernanceRepository()
        gov_service = LLMOpsGovernanceService(model_repo=model_repo, governance_repo=gov_repo)

        model_id = f"model_dual_{uuid.uuid4().hex[:8]}"
        admin_requester = self._make_admin_identity("admin_requester")
        admin_reviewer1 = self._make_admin_identity("admin_reviewer1")
        admin_reviewer2 = self._make_admin_identity("admin_reviewer2")

        # 1. Create Dual-Approval Policy
        policy = PromotionPolicyRecord(
            name="Dual Approval Policy",
            artifact_type=ArtifactType.MODEL,
            scope=ScopeType.GLOBAL,
            approval_mode=ApprovalMode.DUAL_APPROVAL,
            require_two_person_separation=True,
            require_evaluation=False,  # Skip eval requirement for flow focus
        )
        async with db_session_factory() as session, session.begin():
            await gov_repo.upsert_promotion_policy(session, policy)

        # 2. Register Candidate v1.0.0
        v1 = ModelArtifactRecord(
            model_id=model_id,
            version="1.0.0",
            provider_name="openrouter",
            requested_model=model_id,
            actual_serving_model=f"openai/{model_id}",
            display_name=f"Dual Model {model_id}",
            status=RegistryLifecycleStatus.APPROVED,
        )
        async with db_session_factory() as session, session.begin():
            await model_repo.register_model(session, v1)

        # 3. Requester submits promotion request
        async with db_session_factory() as session, session.begin():
            req = await gov_service.request_promotion(
                session=session,
                artifact_type=ArtifactType.MODEL,
                artifact_id=model_id,
                candidate_version="1.0.0",
                scope=ScopeType.GLOBAL,
                tenant_id=None,
                evaluation_run_id=None,
                reason="Dual approval pipeline test",
                identity=admin_requester,
                policy_id=policy.policy_id,
            )

        # 4. Requester attempts self-approval -> FORBIDDEN
        async with db_session_factory() as session, session.begin():
            with pytest.raises(BadRequestError) as exc_self:
                await gov_service.approve_promotion(
                    session=session,
                    promotion_id=req.promotion_id,
                    identity=admin_requester,
                    decision=ApprovalDecision.APPROVED,
                )
            assert "Self-approval is forbidden" in str(exc_self.value)

        # 5. Reviewer 1 approves -> status APPROVED (1 of 2)
        async with db_session_factory() as session, session.begin():
            partial = await gov_service.approve_promotion(
                session=session,
                promotion_id=req.promotion_id,
                identity=admin_reviewer1,
                decision=ApprovalDecision.APPROVED,
                reason="Reviewer 1 signoff",
            )
            assert partial.status == PromotionStatus.APPROVED

        # 6. Reviewer 1 attempts duplicate approval -> CONFLICT
        async with db_session_factory() as session, session.begin():
            with pytest.raises(ConflictError) as exc_dup:
                await gov_service.approve_promotion(
                    session=session,
                    promotion_id=req.promotion_id,
                    identity=admin_reviewer1,
                    decision=ApprovalDecision.APPROVED,
                )
            assert "already submitted an approval decision" in str(exc_dup.value)

        # 7. Reviewer 2 approves -> status ACTIVATED!
        async with db_session_factory() as session, session.begin():
            final = await gov_service.approve_promotion(
                session=session,
                promotion_id=req.promotion_id,
                identity=admin_reviewer2,
                decision=ApprovalDecision.APPROVED,
                reason="Reviewer 2 signoff",
            )
            assert final.status == PromotionStatus.ACTIVATED

        # 8. Check registry is now ACTIVE
        async with db_session_factory() as session:
            active_m = await model_repo.get_active_model(session, model_id)
            assert active_m is not None
            assert active_m.version == "1.0.0"
            assert active_m.status == RegistryLifecycleStatus.ACTIVE

    @pytest.mark.asyncio
    async def test_end_to_end_version_rollback(
        self,
        db_session_factory: async_sessionmaker[AsyncSession],
    ) -> None:
        """Verify rollback restores DEPRECATED v1 to ACTIVE and deprecates v2."""
        model_repo = ModelRegistry()
        gov_service = LLMOpsGovernanceService(model_repo=model_repo)

        model_id = f"model_rb_{uuid.uuid4().hex[:8]}"
        admin_identity = self._make_admin_identity("admin_rollback")

        # 1. Setup: v1 is DEPRECATED, v2 is ACTIVE
        v1 = ModelArtifactRecord(
            model_id=model_id,
            version="1.0.0",
            provider_name="openrouter",
            requested_model=model_id,
            actual_serving_model=f"openai/{model_id}",
            display_name=f"Rollback Model {model_id} v1",
            status=RegistryLifecycleStatus.APPROVED,
        )
        v2 = ModelArtifactRecord(
            model_id=model_id,
            version="2.0.0",
            provider_name="openrouter",
            requested_model=model_id,
            actual_serving_model=f"openai/{model_id}",
            display_name=f"Rollback Model {model_id} v2",
            status=RegistryLifecycleStatus.APPROVED,
        )

        async with db_session_factory() as session, session.begin():
            await model_repo.register_model(session, v1)
            await model_repo.activate_model(session, model_id, "1.0.0", actor="admin_init")
            await model_repo.register_model(session, v2)
            await model_repo.activate_model(session, model_id, "2.0.0", actor="admin_init")

        # 2. Execute rollback to v1.0.0
        async with db_session_factory() as session, session.begin():
            rb = await gov_service.execute_rollback(
                session=session,
                artifact_type=ArtifactType.MODEL,
                artifact_id=model_id,
                target_version="1.0.0",
                scope=ScopeType.GLOBAL,
                tenant_id=None,
                reason="Regression detected in v2",
                identity=admin_identity,
            )
            assert rb.status == RollbackStatus.ACTIVATED
            assert rb.target_version == "1.0.0"
            assert rb.current_version == "2.0.0"

        # 3. Verify registry: v1 is ACTIVE, v2 is DEPRECATED
        async with db_session_factory() as session:
            active_m = await model_repo.get_active_model(session, model_id)
            assert active_m is not None
            assert active_m.version == "1.0.0"
            assert active_m.status == RegistryLifecycleStatus.ACTIVE

            v2_m = await model_repo.get_model_version(session, model_id, "2.0.0")
            assert v2_m is not None
            assert v2_m.status == RegistryLifecycleStatus.DEPRECATED

    @pytest.mark.asyncio
    async def test_concurrent_promotion_race_serializes_to_exactly_one_active(
        self,
        db_session_factory: async_sessionmaker[AsyncSession],
    ) -> None:
        """Dangerous Concurrency Race: Admin A promoting v2 and Admin B promoting v3 concurrently.

        PostgreSQL row-locks must serialize the transactions so that EXACTLY ONE version is ACTIVE
        in the registry at the end of the race, and 0 dual-active states occur.
        """
        model_repo = ModelRegistry()
        gov_service = LLMOpsGovernanceService(model_repo=model_repo)

        model_id = f"model_race_{uuid.uuid4().hex[:8]}"
        admin_a = self._make_admin_identity("admin_alice")
        admin_b = self._make_admin_identity("admin_bob")

        # 1. Setup v1 (APPROVED -> ACTIVE), v2 (APPROVED), v3 (APPROVED)
        v1 = ModelArtifactRecord(
            model_id=model_id,
            version="1.0.0",
            provider_name="openrouter",
            requested_model=model_id,
            actual_serving_model=f"openai/{model_id}",
            display_name="v1",
            status=RegistryLifecycleStatus.APPROVED,
        )
        v2 = ModelArtifactRecord(
            model_id=model_id,
            version="2.0.0",
            provider_name="openrouter",
            requested_model=model_id,
            actual_serving_model=f"openai/{model_id}",
            display_name="v2",
            status=RegistryLifecycleStatus.APPROVED,
        )
        v3 = ModelArtifactRecord(
            model_id=model_id,
            version="3.0.0",
            provider_name="openrouter",
            requested_model=model_id,
            actual_serving_model=f"openai/{model_id}",
            display_name="v3",
            status=RegistryLifecycleStatus.APPROVED,
        )

        policy = PromotionPolicyRecord(
            name="Race Test Model Policy",
            artifact_type=ArtifactType.MODEL,
            scope=ScopeType.GLOBAL,
            require_evaluation=False,
        )
        gov_repo = LLMOpsGovernanceRepository()
        async with db_session_factory() as session, session.begin():
            await gov_repo.upsert_promotion_policy(session, policy)
            await model_repo.register_model(session, v1)
            await model_repo.activate_model(session, model_id, "1.0.0", actor="init")
            await model_repo.register_model(session, v2)
            await model_repo.register_model(session, v3)

        # 2. Create promotion requests for v2 and v3
        async with db_session_factory() as session, session.begin():
            req_v2 = await gov_service.request_promotion(
                session=session,
                artifact_type=ArtifactType.MODEL,
                artifact_id=model_id,
                candidate_version="2.0.0",
                scope=ScopeType.GLOBAL,
                tenant_id=None,
                evaluation_run_id=None,
                reason="Promote v2",
                identity=admin_a,
                policy_id=policy.policy_id,
            )
            req_v3 = await gov_service.request_promotion(
                session=session,
                artifact_type=ArtifactType.MODEL,
                artifact_id=model_id,
                candidate_version="3.0.0",
                scope=ScopeType.GLOBAL,
                tenant_id=None,
                evaluation_run_id=None,
                reason="Promote v3",
                identity=admin_b,
                policy_id=policy.policy_id,
            )

        # 3. Concurrent Execution of Approvals via separate DB sessions
        async def approve_worker(promo_id: str, identity: AuthenticatedIdentity) -> None:
            async with db_session_factory() as s, s.begin():
                await gov_service.approve_promotion(
                    session=s,
                    promotion_id=promo_id,
                    identity=identity,
                    decision=ApprovalDecision.APPROVED,
                    reason=f"Concurrent approval by {identity.user_id}",
                )

        results = await asyncio.gather(
            approve_worker(req_v2.promotion_id, admin_a),
            approve_worker(req_v3.promotion_id, admin_b),
            return_exceptions=True,
        )

        # Verify no fatal unhandled exceptions crashed
        for res in results:
            if isinstance(res, Exception):
                # An exception (state transition, conflict, or DB abort) is acceptable if serialized
                assert isinstance(res, (BadRequestError, ConflictError, sa.exc.IntegrityError))

        # 4. Strict Database Invariant Check: EXACTLY ONE version is ACTIVE in PostgreSQL
        async with db_session_factory() as session:
            stmt = sa.select(LLMOpsModelRegistryModel).where(
                LLMOpsModelRegistryModel.model_id == model_id,
                LLMOpsModelRegistryModel.status == RegistryLifecycleStatus.ACTIVE.value,
            )
            active_rows = (await session.execute(stmt)).scalars().all()
            assert len(active_rows) == 1, (
                f"Expected exactly 1 ACTIVE version, found {len(active_rows)}!"
            )
            active_version = active_rows[0].version
            assert active_version in ("2.0.0", "3.0.0")

    @pytest.mark.asyncio
    async def test_tenant_isolation_enforcement(
        self,
        db_session_factory: async_sessionmaker[AsyncSession],
    ) -> None:
        """Verify cross-tenant promotion access prevention and list scoping."""
        prompt_repo = PromptRegistry()
        gov_repo = LLMOpsGovernanceRepository()
        gov_service = LLMOpsGovernanceService(prompt_repo=prompt_repo, governance_repo=gov_repo)

        tenant_a_id = str(uuid.uuid4())
        tenant_b_id = str(uuid.uuid4())

        async with db_session_factory() as session, session.begin():
            session.add(
                Tenant(
                    id=uuid.UUID(tenant_a_id), name="Tenant A", slug=f"t-a-{uuid.uuid4().hex[:6]}"
                )
            )
            session.add(
                Tenant(
                    id=uuid.UUID(tenant_b_id), name="Tenant B", slug=f"t-b-{uuid.uuid4().hex[:6]}"
                )
            )

            # Create policy for tenant prompts allowing promotion without eval for isolation test
            tenant_policy = PromotionPolicyRecord(
                name="Tenant Prompt Policy",
                artifact_type=ArtifactType.PROMPT,
                scope=ScopeType.TENANT,
                tenant_id=tenant_a_id,
                require_evaluation=False,
            )
            await gov_repo.upsert_promotion_policy(session, tenant_policy)

        admin_a = self._make_admin_identity("admin_a", tenant_id=tenant_a_id)
        admin_b = self._make_admin_identity("admin_b", tenant_id=tenant_b_id)

        # Tenant A registers a prompt
        prompt_id = f"prompt_t_{uuid.uuid4().hex[:8]}"
        p_record = PromptArtifactRecord(
            prompt_id=prompt_id,
            version="1.0.0",
            template="Hello {name}",
            scope=ScopeType.TENANT,
            tenant_id=tenant_a_id,
            status=RegistryLifecycleStatus.APPROVED,
            checksum="sha_t_p1",
        )
        async with db_session_factory() as session, session.begin():
            await prompt_repo.register_prompt(session, p_record)

        # Tenant B Admin attempts to promote Tenant A's prompt -> FORBIDDEN
        async with db_session_factory() as session, session.begin():
            with pytest.raises(ForbiddenError):
                await gov_service.request_promotion(
                    session=session,
                    artifact_type=ArtifactType.PROMPT,
                    artifact_id=prompt_id,
                    candidate_version="1.0.0",
                    scope=ScopeType.TENANT,
                    tenant_id=tenant_a_id,
                    evaluation_run_id=None,
                    reason="Cross-tenant breach attempt",
                    identity=admin_b,
                )

        # Tenant A Admin creates legitimate promotion
        async with db_session_factory() as session, session.begin():
            req_a = await gov_service.request_promotion(
                session=session,
                artifact_type=ArtifactType.PROMPT,
                artifact_id=prompt_id,
                candidate_version="1.0.0",
                scope=ScopeType.TENANT,
                tenant_id=tenant_a_id,
                evaluation_run_id=None,
                reason="Tenant A valid request",
                identity=admin_a,
            )
            assert req_a.tenant_id == tenant_a_id

        # Tenant B lists prompt promotions -> sees 0 records (cannot see Tenant A's prompt)
        async with db_session_factory() as session:
            b_list = await gov_repo.list_promotion_requests(
                session, tenant_id=tenant_b_id, artifact_type=ArtifactType.PROMPT
            )
            assert len(b_list) == 0

            # Tenant B cannot get Tenant A's promotion request directly
            direct_get = await gov_repo.get_promotion_request(
                session, promotion_id=req_a.promotion_id, tenant_id=tenant_b_id
            )
            assert direct_get is None

    @pytest.mark.asyncio
    async def test_secret_safety_in_governance_database(
        self,
        db_session_factory: async_sessionmaker[AsyncSession],
    ) -> None:
        """Verify that secret scrubbing is preserved across all governance database records."""
        async with db_session_factory() as session:
            # Query promotion requests, rollbacks, and audit events
            reqs = (await session.execute(sa.select(LLMOpsPromotionRequestModel))).scalars().all()
            rollbacks = (
                (await session.execute(sa.select(LLMOpsRollbackRequestModel))).scalars().all()
            )
            audits = (
                (await session.execute(sa.select(LLMOpsPromotionAuditEventModel))).scalars().all()
            )

            forbidden_substrings = ["sk-live", "Bearer ", "SECRET_KEY", "OPENAI_API_KEY"]

            for r in reqs:
                blob = str(r.details_json) + r.reason
                for secret in forbidden_substrings:
                    assert secret not in blob, f"Secret leaked in promotion request {r.id}"

            for rb in rollbacks:
                blob = str(rb.details_json) + rb.reason
                for secret in forbidden_substrings:
                    assert secret not in blob, f"Secret leaked in rollback request {rb.id}"

            for a in audits:
                blob = str(a.details_json) + a.reason
                for secret in forbidden_substrings:
                    assert secret not in blob, f"Secret leaked in audit event {a.id}"
