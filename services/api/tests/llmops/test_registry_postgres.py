"""
AegisAI — LLMOps Registry PostgreSQL Integration Test Suite

Verifies live database persistence, transactional activations, single-active invariant,
concurrent activation race resolution, tenant isolation, immutability, and reproducibility.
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
    LLMOpsActivationAuditModel,
    Tenant,
)
from aegisai.llmops.errors import (
    ConcurrentActivationConflictError,
    ImmutableArtifactError,
    InvalidLifecycleTransitionError,
)
from aegisai.llmops.registry.contracts import (
    GuardrailPolicyArtifactRecord,
    ModelArtifactRecord,
    ModelCapabilities,
    ModelFallbackRole,
    PromptArtifactRecord,
    RegistryLifecycleStatus,
    RetrievalConfigArtifactRecord,
    ScopeType,
)
from aegisai.llmops.registry.guardrails import GuardrailPolicyRegistry
from aegisai.llmops.registry.models import ModelRegistry
from aegisai.llmops.registry.prompts import PromptRegistry
from aegisai.llmops.registry.retrieval import RetrievalConfigRegistry


@pytest.mark.integration
class TestLLMOpsRegistryPostgresIntegration:
    """Live PostgreSQL integration test suite for LLMOps registries."""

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
    async def test_model_registry_lifecycle_and_single_active_invariant(
        self,
        db_session_factory: async_sessionmaker[AsyncSession],
    ) -> None:
        registry = ModelRegistry()
        model_id = f"model-test-{uuid.uuid4().hex[:6]}"

        v1 = ModelArtifactRecord(
            model_id=model_id,
            version="v1.0.0",
            provider_name="openrouter",
            requested_model="nvidia/nemotron-3.5-lightning:free",
            actual_serving_model="nvidia/nemotron-3.5-lightning",
            display_name="Nemotron 3.5 v1",
            context_window=128000,
            capabilities=ModelCapabilities(supports_tools=True),
            fallback_role=ModelFallbackRole.PRIMARY,
        )

        v2 = ModelArtifactRecord(
            model_id=model_id,
            version="v2.0.0",
            provider_name="openrouter",
            requested_model="nvidia/nemotron-3.5-lightning:free",
            actual_serving_model="nvidia/nemotron-3.5-lightning",
            display_name="Nemotron 3.5 v2",
            context_window=128000,
            capabilities=ModelCapabilities(supports_tools=True, supports_reasoning=True),
            fallback_role=ModelFallbackRole.PRIMARY,
        )

        async with db_session_factory() as session, session.begin():
            # 1. Register v1
            await registry.register_model(session, v1)
            # Attempt to activate DRAFT directly -> must fail
            with pytest.raises(InvalidLifecycleTransitionError):
                await registry.activate_model(session, model_id, "v1.0.0")

            # Approve then activate v1
            await registry.transition_status(
                session,
                model_id,
                "v1.0.0",
                RegistryLifecycleStatus.APPROVED,
                actor="platform_admin",
            )
            act1 = await registry.activate_model(
                session, model_id, "v1.0.0", actor="platform_admin"
            )
            assert act1.status == RegistryLifecycleStatus.ACTIVE
            assert act1.activated_at is not None

        # Verify v1 is active
        async with db_session_factory() as session:
            active_m = await registry.get_active_model(session, model_id)
            assert active_m is not None
            assert active_m.version == "v1.0.0"

        # 2. Register, approve, and activate v2
        async with db_session_factory() as session, session.begin():
            await registry.register_model(session, v2)
            await registry.transition_status(
                session,
                model_id,
                "v2.0.0",
                RegistryLifecycleStatus.APPROVED,
                actor="platform_admin",
            )
            act2 = await registry.activate_model(
                session, model_id, "v2.0.0", actor="platform_admin"
            )
            assert act2.status == RegistryLifecycleStatus.ACTIVE
            assert act2.previous_active_version == "v1.0.0"

        # 3. Database verification: v2 is ACTIVE, v1 is DEPRECATED, exactly 1 active version exists
        async with db_session_factory() as session:
            active_m = await registry.get_active_model(session, model_id)
            assert active_m is not None
            assert active_m.version == "v2.0.0"

            v1_record = await registry.get_model_version(session, model_id, "v1.0.0")
            assert v1_record is not None
            assert v1_record.status == RegistryLifecycleStatus.DEPRECATED

            # Verify raw SQL count of active models
            sql = (
                "SELECT COUNT(*) FROM llmops.model_registry "
                "WHERE model_id = :mid AND status = 'ACTIVE'"
            )
            res = await session.execute(sa.text(sql), {"mid": model_id})
            count = res.scalar()
            assert count == 1

    @pytest.mark.asyncio
    async def test_prompt_registry_scope_isolation_and_fallback(
        self,
        db_session_factory: async_sessionmaker[AsyncSession],
    ) -> None:
        registry = PromptRegistry()
        prompt_id = f"prompt-test-{uuid.uuid4().hex[:6]}"

        tenant_alpha_id = str(uuid.uuid4())
        tenant_beta_id = str(uuid.uuid4())

        # Create Tenant Alpha and Beta records
        async with db_session_factory() as session, session.begin():
            session.add(
                Tenant(
                    id=uuid.UUID(tenant_alpha_id),
                    name="Tenant Alpha",
                    slug=f"alpha-{uuid.uuid4().hex[:4]}",
                )
            )
            session.add(
                Tenant(
                    id=uuid.UUID(tenant_beta_id),
                    name="Tenant Beta",
                    slug=f"beta-{uuid.uuid4().hex[:4]}",
                )
            )

        # 1. Global prompt v1
        global_prompt = PromptArtifactRecord(
            prompt_id=prompt_id,
            version="v1.0.0",
            scope=ScopeType.GLOBAL,
            system_template="You are a global AI assistant.",
            user_template="Answer: {{query}}",
        )

        # 2. Tenant Alpha custom prompt
        alpha_prompt = PromptArtifactRecord(
            prompt_id=prompt_id,
            version="v1.0.0-alpha",
            scope=ScopeType.TENANT,
            tenant_id=tenant_alpha_id,
            system_template="You are Tenant Alpha's customized assistant.",
            user_template="Alpha Answer: {{query}}",
        )

        async with db_session_factory() as session, session.begin():
            # Register, approve, and activate global prompt
            await registry.register_prompt(session, global_prompt)
            await registry.transition_status(
                session, prompt_id, "v1.0.0", RegistryLifecycleStatus.APPROVED
            )
            await registry.activate_prompt(session, prompt_id, "v1.0.0")

            # Register, approve, and activate Tenant Alpha custom prompt
            await registry.register_prompt(session, alpha_prompt)
            await registry.transition_status(
                session,
                prompt_id,
                "v1.0.0-alpha",
                RegistryLifecycleStatus.APPROVED,
                tenant_id=tenant_alpha_id,
            )
            await registry.activate_prompt(
                session, prompt_id, "v1.0.0-alpha", tenant_id=tenant_alpha_id
            )

        # 3. Isolation & Fallback Verification
        async with db_session_factory() as session:
            # Tenant Alpha gets their custom prompt
            active_alpha = await registry.get_active_prompt(
                session, prompt_id, tenant_id=tenant_alpha_id
            )
            assert active_alpha is not None
            assert active_alpha.version == "v1.0.0-alpha"
            assert "Tenant Alpha" in active_alpha.system_template

            # Tenant Beta (no custom prompt) gets the global fallback prompt
            active_beta = await registry.get_active_prompt(
                session, prompt_id, tenant_id=tenant_beta_id
            )
            assert active_beta is not None
            assert active_beta.version == "v1.0.0"
            assert "global AI assistant" in active_beta.system_template

            # Tenant Beta querying Tenant Alpha's version specifically returns None (isolation)
            beta_access = await registry.get_prompt_version(
                session, prompt_id, "v1.0.0-alpha", tenant_id=tenant_beta_id
            )
            assert beta_access is None

    @pytest.mark.asyncio
    async def test_retrieval_and_guardrail_registries(
        self,
        db_session_factory: async_sessionmaker[AsyncSession],
    ) -> None:
        retrieval_reg = RetrievalConfigRegistry()
        guardrail_reg = GuardrailPolicyRegistry()

        config_id = f"retrieval-{uuid.uuid4().hex[:6]}"
        policy_id = f"guardrail-{uuid.uuid4().hex[:6]}"

        retrieval_config = RetrievalConfigArtifactRecord(
            config_id=config_id,
            version="v1.0.0",
            embedding_model="BAAI/bge-m3",
            embedding_dimension=1024,
            chunk_size=512,
            chunk_overlap=64,
            top_k=5,
            rrf_k=60,
        )

        guardrail_policy = GuardrailPolicyArtifactRecord(
            policy_id=policy_id,
            version="v1.0.0",
            rollout_mode="ENFORCE",
            policy_document={"injection_check": True, "dlp_masking": True},
            rule_count=8,
        )

        async with db_session_factory() as session, session.begin():
            # Retrieval config activation
            await retrieval_reg.register_config(session, retrieval_config)
            await retrieval_reg.transition_status(
                session, config_id, "v1.0.0", RegistryLifecycleStatus.APPROVED
            )
            await retrieval_reg.activate_config(session, config_id, "v1.0.0")

            # Guardrail policy activation
            await guardrail_reg.register_policy(session, guardrail_policy)
            await guardrail_reg.transition_status(
                session, policy_id, "v1.0.0", RegistryLifecycleStatus.APPROVED
            )
            await guardrail_reg.activate_policy(session, policy_id, "v1.0.0")

        async with db_session_factory() as session:
            active_ret = await retrieval_reg.get_active_config(session, config_id)
            assert active_ret is not None
            assert active_ret.embedding_dimension == 1024

            active_guard = await guardrail_reg.get_active_policy(session, policy_id)
            assert active_guard is not None
            assert active_guard.rollout_mode == "ENFORCE"

    @pytest.mark.asyncio
    async def test_postgresql_concurrent_activation_race_proof(
        self,
        db_session_factory: async_sessionmaker[AsyncSession],
    ) -> None:
        """Concurrency proof: Racing activations leave exactly 1 active version."""
        registry = PromptRegistry()
        prompt_id = f"race-prompt-{uuid.uuid4().hex[:6]}"

        v1 = PromptArtifactRecord(
            prompt_id=prompt_id,
            version="v1.0.0",
            system_template="Baseline version 1",
        )
        v2 = PromptArtifactRecord(
            prompt_id=prompt_id,
            version="v2.0.0",
            system_template="Candidate version 2",
        )
        v3 = PromptArtifactRecord(
            prompt_id=prompt_id,
            version="v3.0.0",
            system_template="Candidate version 3",
        )

        # Setup: Register all and approve v1, v2, v3
        async with db_session_factory() as session, session.begin():
            await registry.register_prompt(session, v1)
            await registry.register_prompt(session, v2)
            await registry.register_prompt(session, v3)

            await registry.transition_status(
                session, prompt_id, "v1.0.0", RegistryLifecycleStatus.APPROVED
            )
            await registry.activate_prompt(session, prompt_id, "v1.0.0")

            await registry.transition_status(
                session, prompt_id, "v2.0.0", RegistryLifecycleStatus.APPROVED
            )
            await registry.transition_status(
                session, prompt_id, "v3.0.0", RegistryLifecycleStatus.APPROVED
            )

        # Concurrency Race: Two simultaneous tasks attempt to activate v2 and v3
        async def activate_worker(version: str) -> None:
            try:
                async with db_session_factory() as session, session.begin():
                    await registry.activate_prompt(
                        session, prompt_id, version, actor=f"worker_{version}"
                    )
            except (ConcurrentActivationConflictError, sa.exc.IntegrityError):
                # Losing worker in the race condition is safely blocked by PostgreSQL unique index
                pass

        # Execute concurrent race
        await asyncio.gather(activate_worker("v2.0.0"), activate_worker("v3.0.0"))

        # Invariant Verification in PostgreSQL
        async with db_session_factory() as session:
            sql = (
                "SELECT version FROM llmops.prompt_registry "
                "WHERE prompt_id = :pid AND status = 'ACTIVE'"
            )
            res = await session.execute(sa.text(sql), {"pid": prompt_id})
            active_rows = res.scalars().all()

            # EXACTLY ONE version must be active (no dual-active corruption)
            assert len(active_rows) == 1
            assert active_rows[0] in ("v2.0.0", "v3.0.0")

    @pytest.mark.asyncio
    async def test_immutability_enforcement(
        self,
        db_session_factory: async_sessionmaker[AsyncSession],
    ) -> None:
        registry = PromptRegistry()
        prompt_id = f"immut-{uuid.uuid4().hex[:6]}"

        v1 = PromptArtifactRecord(
            prompt_id=prompt_id,
            version="v1.0.0",
            system_template="Original immutable template content.",
        )

        async with db_session_factory() as session, session.begin():
            await registry.register_prompt(session, v1)
            await registry.transition_status(
                session, prompt_id, "v1.0.0", RegistryLifecycleStatus.APPROVED
            )
            await registry.activate_prompt(session, prompt_id, "v1.0.0")

        # Attempt to register v1 again with modified content -> raises ImmutableArtifactError
        v1_tampered = PromptArtifactRecord(
            prompt_id=prompt_id,
            version="v1.0.0",
            system_template="Tampered malicious template content!",
        )

        async with db_session_factory() as session, session.begin():
            with pytest.raises(ImmutableArtifactError, match="is immutable in status ACTIVE"):
                await registry.register_prompt(session, v1_tampered)

        # Verify database still has original untampered template
        async with db_session_factory() as session:
            active_p = await registry.get_active_prompt(session, prompt_id)
            assert active_p is not None
            assert active_p.system_template == "Original immutable template content."

    @pytest.mark.asyncio
    async def test_historical_reproducibility_and_activation_audits(
        self,
        db_session_factory: async_sessionmaker[AsyncSession],
    ) -> None:
        registry = PromptRegistry()
        prompt_id = f"audit-{uuid.uuid4().hex[:6]}"

        v1 = PromptArtifactRecord(
            prompt_id=prompt_id,
            version="v1.0.0",
            system_template="Historical version 1",
        )
        v2 = PromptArtifactRecord(
            prompt_id=prompt_id,
            version="v2.0.0",
            system_template="Active version 2",
        )

        async with db_session_factory() as session, session.begin():
            await registry.register_prompt(session, v1)
            await registry.transition_status(
                session, prompt_id, "v1.0.0", RegistryLifecycleStatus.APPROVED
            )
            await registry.activate_prompt(
                session, prompt_id, "v1.0.0", actor="admin_alice", reason="Initial release"
            )

            await registry.register_prompt(session, v2)
            await registry.transition_status(
                session, prompt_id, "v2.0.0", RegistryLifecycleStatus.APPROVED
            )
            await registry.activate_prompt(
                session, prompt_id, "v2.0.0", actor="admin_bob", reason="Major update"
            )

        # 1. Historical Lookup: v1 can still be resolved exactly
        async with db_session_factory() as session:
            hist_v1 = await registry.get_prompt_version(session, prompt_id, "v1.0.0")
            assert hist_v1 is not None
            assert hist_v1.system_template == "Historical version 1"
            assert hist_v1.status == RegistryLifecycleStatus.DEPRECATED

        # 2. Audit Trail Verification
        async with db_session_factory() as session:
            res = await session.execute(
                sa.select(LLMOpsActivationAuditModel)
                .where(LLMOpsActivationAuditModel.artifact_id == prompt_id)
                .order_by(LLMOpsActivationAuditModel.timestamp.asc())
            )
            audits = res.scalars().all()
            assert len(audits) == 2

            # Audit 1: Initial release
            assert audits[0].new_version == "v1.0.0"
            assert audits[0].previous_version is None
            assert audits[0].actor == "admin_alice"

            # Audit 2: Major update
            assert audits[1].new_version == "v2.0.0"
            assert audits[1].previous_version == "v1.0.0"
            assert audits[1].actor == "admin_bob"
