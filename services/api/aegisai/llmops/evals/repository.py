"""
AegisAI — LLMOps Evaluation Repository

Provides PostgreSQL persistence for experiments, variants, dataset versions, evaluation runs,
case results, metrics, and gate outcomes.
"""

from __future__ import annotations

import uuid
from datetime import UTC, datetime

import sqlalchemy as sa
from sqlalchemy.ext.asyncio import AsyncSession

from aegisai.database.models import (
    LLMOpsDatasetVersionModel,
    LLMOpsEvaluationCaseResultModel,
    LLMOpsEvaluationMetricModel,
    LLMOpsEvaluationRunModel,
    LLMOpsExperimentModel,
    LLMOpsExperimentVariantModel,
    LLMOpsGateEvaluationModel,
)
from aegisai.llmops.errors import (
    ArtifactNotFoundError,
    DuplicateVersionError,
    ImmutableArtifactError,
)
from aegisai.llmops.evals.contracts import (
    CaseStatus,
    DatasetCaseRecord,
    DatasetVersionManifest,
    EvaluationCaseResultRecord,
    EvaluationMode,
    EvaluationReproducibilityManifest,
    EvaluationRunRecord,
    EvaluationRunStatus,
    ExperimentRecord,
    ExperimentStatus,
    ExperimentVariantRecord,
    GateEvaluationResult,
    MetricDimension,
    MetricDirection,
    TypedMetricRecord,
    VariantRole,
)
from aegisai.llmops.registry.contracts import ScopeType
from aegisai.logging import get_logger

logger = get_logger(__name__)


class LLMOpsEvaluationRepository:
    """Persistence manager for experiments, variants, datasets, runs, metrics, and gates."""

    async def create_experiment(
        self,
        session: AsyncSession,
        experiment: ExperimentRecord,
    ) -> ExperimentRecord:
        """Persist a new experiment record."""
        tenant_uuid = uuid.UUID(experiment.tenant_id) if experiment.tenant_id else None

        db_exp = LLMOpsExperimentModel(
            experiment_id=experiment.experiment_id,
            name=experiment.name,
            description=experiment.description,
            owner=experiment.owner,
            scope=experiment.scope.value,
            tenant_id=tenant_uuid,
            status=experiment.status.value,
            objective=experiment.objective,
            dataset_id=experiment.dataset_id,
            dataset_version=experiment.dataset_version,
            gate_policy_id=experiment.gate_policy_id,
            gate_policy_version=experiment.gate_policy_version,
            created_by=experiment.created_by,
            created_at=experiment.created_at,
            completed_at=experiment.completed_at,
            metadata_json=experiment.metadata_json,
        )
        session.add(db_exp)
        await session.flush()
        return experiment

    async def get_experiment(
        self,
        session: AsyncSession,
        experiment_id: str,
        tenant_id: str | None = None,
    ) -> ExperimentRecord | None:
        """Retrieve experiment by ID with tenant scope validation."""
        stmt = sa.select(LLMOpsExperimentModel).where(
            LLMOpsExperimentModel.experiment_id == experiment_id
        )
        if tenant_id:
            tenant_uuid = uuid.UUID(tenant_id)
            stmt = stmt.where(
                sa.or_(
                    LLMOpsExperimentModel.tenant_id == tenant_uuid,
                    LLMOpsExperimentModel.tenant_id.is_(None),
                )
            )
        res = await session.execute(stmt)
        row = res.scalar_one_or_none()
        if not row:
            return None
        return self._exp_to_record(row)

    async def list_experiments(
        self,
        session: AsyncSession,
        tenant_id: str | None = None,
    ) -> list[ExperimentRecord]:
        """List all experiments scoped to the specified tenant or global scope."""
        stmt = sa.select(LLMOpsExperimentModel).order_by(LLMOpsExperimentModel.created_at.desc())
        if tenant_id:
            tenant_uuid = uuid.UUID(tenant_id)
            stmt = stmt.where(
                sa.or_(
                    LLMOpsExperimentModel.tenant_id == tenant_uuid,
                    LLMOpsExperimentModel.tenant_id.is_(None),
                )
            )
        else:
            stmt = stmt.where(LLMOpsExperimentModel.tenant_id.is_(None))

        res = await session.execute(stmt)
        rows = res.scalars().all()
        return [self._exp_to_record(r) for r in rows]

    async def register_variant(
        self,
        session: AsyncSession,
        variant: ExperimentVariantRecord,
    ) -> ExperimentVariantRecord:
        """Register an immutable experiment variant."""
        stmt = (
            sa.select(LLMOpsExperimentVariantModel)
            .where(LLMOpsExperimentVariantModel.variant_id == variant.variant_id)
            .with_for_update()
        )
        res = await session.execute(stmt)
        existing = res.scalar_one_or_none()
        if existing:
            if existing.configuration_checksum == variant.configuration_checksum:
                return variant
            msg = (
                f"Experiment variant {variant.variant_id} already exists with a "
                "different checksum. Variant mutation prohibited."
            )
            raise DuplicateVersionError(msg)

        db_var = LLMOpsExperimentVariantModel(
            variant_id=variant.variant_id,
            experiment_id=variant.experiment_id,
            role=variant.role.value,
            requested_model=variant.requested_model,
            actual_model=variant.actual_model,
            provider=variant.provider,
            prompt_version=variant.prompt_version,
            rag_config_version=variant.rag_config_version,
            guardrail_policy_version=variant.guardrail_policy_version,
            runtime_commit_sha=variant.runtime_commit_sha,
            configuration_checksum=variant.configuration_checksum,
            created_at=variant.created_at,
        )
        session.add(db_var)
        await session.flush()
        return variant

    async def get_variant(
        self,
        session: AsyncSession,
        variant_id: str,
    ) -> ExperimentVariantRecord | None:
        """Retrieve variant by ID."""
        stmt = sa.select(LLMOpsExperimentVariantModel).where(
            LLMOpsExperimentVariantModel.variant_id == variant_id
        )
        res = await session.execute(stmt)
        row = res.scalar_one_or_none()
        if not row:
            return None
        return self._var_to_record(row)

    async def list_variants(
        self,
        session: AsyncSession,
        experiment_id: str,
    ) -> list[ExperimentVariantRecord]:
        """List all variants associated with an experiment."""
        stmt = (
            sa.select(LLMOpsExperimentVariantModel)
            .where(LLMOpsExperimentVariantModel.experiment_id == experiment_id)
            .order_by(LLMOpsExperimentVariantModel.created_at.asc())
        )
        res = await session.execute(stmt)
        rows = res.scalars().all()
        return [self._var_to_record(r) for r in rows]

    async def register_dataset_version(
        self,
        session: AsyncSession,
        dataset: DatasetVersionManifest,
    ) -> DatasetVersionManifest:
        """Register an immutable dataset manifest."""
        stmt = (
            sa.select(LLMOpsDatasetVersionModel)
            .where(
                LLMOpsDatasetVersionModel.dataset_id == dataset.dataset_id,
                LLMOpsDatasetVersionModel.version == dataset.version,
            )
            .with_for_update()
        )
        res = await session.execute(stmt)
        existing = res.scalar_one_or_none()
        if existing:
            if existing.checksum == dataset.checksum:
                return dataset
            msg = (
                f"Dataset {dataset.dataset_id} version {dataset.version} already exists with a "
                "different checksum. Dataset mutation prohibited."
            )
            raise DuplicateVersionError(msg)

        cases_payload = [c.model_dump(mode="json") for c in dataset.cases]
        db_ds = LLMOpsDatasetVersionModel(
            dataset_id=dataset.dataset_id,
            version=dataset.version,
            checksum=dataset.checksum,
            description=dataset.description,
            case_count=dataset.case_count,
            categories=dataset.categories,
            schema_definition={"cases": cases_payload, "metadata": dataset.schema_definition},
            created_at=dataset.created_at,
        )
        session.add(db_ds)
        await session.flush()
        return dataset

    async def get_dataset_version(
        self,
        session: AsyncSession,
        dataset_id: str,
        version: str,
    ) -> DatasetVersionManifest | None:
        """Retrieve dataset manifest by ID and version."""
        stmt = sa.select(LLMOpsDatasetVersionModel).where(
            LLMOpsDatasetVersionModel.dataset_id == dataset_id,
            LLMOpsDatasetVersionModel.version == version,
        )
        res = await session.execute(stmt)
        row = res.scalar_one_or_none()
        if not row:
            return None
        cases_data = row.schema_definition.get("cases", [])
        cases = [DatasetCaseRecord(**c) for c in cases_data]
        return DatasetVersionManifest(
            dataset_id=row.dataset_id,
            version=row.version,
            checksum=row.checksum,
            description=row.description,
            case_count=row.case_count,
            categories=row.categories,
            schema_definition=row.schema_definition.get("metadata", {}),
            cases=cases,
            created_at=row.created_at,
        )

    async def create_evaluation_run(
        self,
        session: AsyncSession,
        run: EvaluationRunRecord,
    ) -> EvaluationRunRecord:
        """Create a new evaluation execution run."""
        db_run = LLMOpsEvaluationRunModel(
            evaluation_run_id=run.evaluation_run_id,
            experiment_id=run.experiment_id,
            variant_id=run.variant_id,
            dataset_id=run.dataset_id,
            dataset_version=run.dataset_version,
            gate_policy_id=run.gate_policy_id,
            gate_policy_version=run.gate_policy_version,
            gate_policy_checksum=run.gate_policy_checksum,
            runtime_commit_sha=run.runtime_commit_sha,
            evaluation_mode=run.evaluation_mode.value,
            status=run.status.value,
            case_count=run.case_count,
            passed_cases=run.passed_cases,
            failed_cases=run.failed_cases,
            skipped_cases=run.skipped_cases,
            started_at=run.started_at,
            completed_at=run.completed_at,
            reproducibility_manifest=run.reproducibility_manifest.model_dump(mode="json")
            if run.reproducibility_manifest
            else None,
        )
        session.add(db_run)
        await session.flush()
        return run

    async def complete_evaluation_run(
        self,
        session: AsyncSession,
        evaluation_run_id: str,
        status: EvaluationRunStatus,
        case_count: int,
        passed_cases: int,
        failed_cases: int,
        skipped_cases: int,
        manifest: EvaluationReproducibilityManifest,
    ) -> EvaluationRunRecord:
        """Mark an evaluation run completed with final metrics, manifest, and immutability."""
        stmt = (
            sa.select(LLMOpsEvaluationRunModel)
            .where(LLMOpsEvaluationRunModel.evaluation_run_id == evaluation_run_id)
            .with_for_update()
        )
        res = await session.execute(stmt)
        db_run = res.scalar_one_or_none()
        if not db_run:
            msg = f"Evaluation run {evaluation_run_id} not found."
            raise ArtifactNotFoundError(msg)

        if db_run.status == EvaluationRunStatus.COMPLETED.value:
            msg = f"Evaluation run {evaluation_run_id} is already COMPLETED and immutable."
            raise ImmutableArtifactError(msg)

        db_run.status = status.value
        db_run.case_count = case_count
        db_run.passed_cases = passed_cases
        db_run.failed_cases = failed_cases
        db_run.skipped_cases = skipped_cases
        db_run.completed_at = datetime.now(UTC)
        db_run.reproducibility_manifest = manifest.model_dump(mode="json")
        await session.flush()
        return self._run_to_record(db_run)

    async def get_evaluation_run(
        self,
        session: AsyncSession,
        evaluation_run_id: str,
    ) -> EvaluationRunRecord | None:
        """Retrieve evaluation run record."""
        stmt = sa.select(LLMOpsEvaluationRunModel).where(
            LLMOpsEvaluationRunModel.evaluation_run_id == evaluation_run_id
        )
        res = await session.execute(stmt)
        row = res.scalar_one_or_none()
        if not row:
            return None
        return self._run_to_record(row)

    async def save_case_results(
        self,
        session: AsyncSession,
        evaluation_run_id: str,
        results: list[EvaluationCaseResultRecord],
    ) -> None:
        """Persist per-case evaluation results."""
        if not results:
            return

        db_models = [
            LLMOpsEvaluationCaseResultModel(
                evaluation_run_id=evaluation_run_id,
                case_id=r.case_id,
                variant_id=r.variant_id,
                status=r.status.value,
                latency_ms=r.latency_ms,
                prompt_tokens=r.prompt_tokens,
                completion_tokens=r.completion_tokens,
                total_tokens=r.total_tokens,
                estimated_cost=r.estimated_cost,
                quality_scores=r.quality_scores,
                security_scores=r.security_scores,
                error_code=r.error_code,
                error_message=r.error_message,
                safe_metadata=r.safe_metadata,
                created_at=r.created_at,
            )
            for r in results
        ]
        session.add_all(db_models)
        await session.flush()

    async def get_case_results(
        self,
        session: AsyncSession,
        evaluation_run_id: str,
    ) -> list[EvaluationCaseResultRecord]:
        """Retrieve per-case evaluation results for a run."""
        stmt = (
            sa.select(LLMOpsEvaluationCaseResultModel)
            .where(LLMOpsEvaluationCaseResultModel.evaluation_run_id == evaluation_run_id)
            .order_by(LLMOpsEvaluationCaseResultModel.created_at.asc())
        )
        res = await session.execute(stmt)
        rows = res.scalars().all()
        return [
            EvaluationCaseResultRecord(
                case_id=r.case_id,
                variant_id=r.variant_id,
                status=CaseStatus(r.status),
                latency_ms=r.latency_ms,
                prompt_tokens=r.prompt_tokens,
                completion_tokens=r.completion_tokens,
                total_tokens=r.total_tokens,
                estimated_cost=float(r.estimated_cost) if r.estimated_cost is not None else None,
                quality_scores=r.quality_scores or {},
                security_scores=r.security_scores or {},
                error_code=r.error_code,
                error_message=r.error_message,
                safe_metadata=r.safe_metadata or {},
                created_at=r.created_at,
            )
            for r in rows
        ]

    async def save_metrics(
        self,
        session: AsyncSession,
        evaluation_run_id: str,
        metrics: list[TypedMetricRecord],
    ) -> None:
        """Persist aggregated typed evaluation metrics."""
        if not metrics:
            return

        db_models = [
            LLMOpsEvaluationMetricModel(
                evaluation_run_id=evaluation_run_id,
                dimension=m.dimension.value,
                metric_name=m.metric_name,
                metric_value=m.metric_value,
                sample_count=m.sample_count,
                unit=m.unit,
                direction=m.direction.value,
                is_valid_sample=m.is_valid_sample,
                created_at=datetime.now(UTC),
            )
            for m in metrics
        ]
        session.add_all(db_models)
        await session.flush()

    async def get_metrics(
        self,
        session: AsyncSession,
        evaluation_run_id: str,
    ) -> list[TypedMetricRecord]:
        """Retrieve aggregated metrics for an evaluation run."""
        stmt = (
            sa.select(LLMOpsEvaluationMetricModel)
            .where(LLMOpsEvaluationMetricModel.evaluation_run_id == evaluation_run_id)
            .order_by(
                LLMOpsEvaluationMetricModel.dimension.asc(),
                LLMOpsEvaluationMetricModel.metric_name.asc(),
            )
        )
        res = await session.execute(stmt)
        rows = res.scalars().all()
        return [
            TypedMetricRecord(
                dimension=MetricDimension(r.dimension),
                metric_name=r.metric_name,
                metric_value=r.metric_value,
                sample_count=r.sample_count,
                unit=r.unit,
                direction=MetricDirection(r.direction),
                is_valid_sample=r.is_valid_sample,
            )
            for r in rows
        ]

    async def save_gate_evaluation(
        self,
        session: AsyncSession,
        evaluation_run_id: str,
        gate_result: GateEvaluationResult,
    ) -> None:
        """Persist gate evaluation decision."""
        db_gate = LLMOpsGateEvaluationModel(
            evaluation_run_id=evaluation_run_id,
            gate_policy_id=gate_result.gate_policy_id,
            gate_policy_version=gate_result.gate_policy_version,
            overall_decision=gate_result.overall_decision.value,
            quality_decision=gate_result.quality_decision.value,
            security_decision=gate_result.security_decision.value,
            performance_decision=gate_result.performance_decision.value,
            economics_decision=gate_result.economics_decision.value,
            reliability_decision=gate_result.reliability_decision.value,
            decision_details=gate_result.dimension_details,
            evaluated_at=gate_result.evaluated_at,
        )
        session.add(db_gate)
        await session.flush()

    def _exp_to_record(self, db: LLMOpsExperimentModel) -> ExperimentRecord:
        return ExperimentRecord(
            experiment_id=db.experiment_id,
            name=db.name,
            description=db.description,
            owner=db.owner,
            scope=ScopeType(db.scope),
            tenant_id=str(db.tenant_id) if db.tenant_id else None,
            status=ExperimentStatus(db.status),
            objective=db.objective,
            dataset_id=db.dataset_id,
            dataset_version=db.dataset_version,
            gate_policy_id=db.gate_policy_id,
            gate_policy_version=db.gate_policy_version,
            created_by=db.created_by,
            created_at=db.created_at,
            completed_at=db.completed_at,
            metadata_json=db.metadata_json or {},
        )

    def _var_to_record(self, db: LLMOpsExperimentVariantModel) -> ExperimentVariantRecord:
        return ExperimentVariantRecord(
            variant_id=db.variant_id,
            experiment_id=db.experiment_id,
            role=VariantRole(db.role),
            requested_model=db.requested_model,
            actual_model=db.actual_model,
            provider=db.provider,
            prompt_version=db.prompt_version,
            rag_config_version=db.rag_config_version,
            guardrail_policy_version=db.guardrail_policy_version,
            runtime_commit_sha=db.runtime_commit_sha,
            configuration_checksum=db.configuration_checksum,
            created_at=db.created_at,
        )

    def _run_to_record(self, db: LLMOpsEvaluationRunModel) -> EvaluationRunRecord:
        manifest = None
        if db.reproducibility_manifest:
            manifest = EvaluationReproducibilityManifest(**db.reproducibility_manifest)
        return EvaluationRunRecord(
            evaluation_run_id=db.evaluation_run_id,
            experiment_id=db.experiment_id,
            variant_id=db.variant_id,
            dataset_id=db.dataset_id,
            dataset_version=db.dataset_version,
            gate_policy_id=db.gate_policy_id,
            gate_policy_version=db.gate_policy_version,
            gate_policy_checksum=db.gate_policy_checksum,
            runtime_commit_sha=db.runtime_commit_sha,
            evaluation_mode=EvaluationMode(db.evaluation_mode),
            status=EvaluationRunStatus(db.status),
            case_count=db.case_count,
            passed_cases=db.passed_cases,
            failed_cases=db.failed_cases,
            skipped_cases=db.skipped_cases,
            started_at=db.started_at,
            completed_at=db.completed_at,
            reproducibility_manifest=manifest,
        )
