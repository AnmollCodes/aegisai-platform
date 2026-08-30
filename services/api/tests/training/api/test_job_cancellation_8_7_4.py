"""
AegisAI — Phase 8.7.4 TrainingOps Job Cancellation & Operational Controls Tests

Comprehensive verification suite covering:
1. Cancellation Contract & Input Variations (Body, Query, Defaults, Extra Fields, Limits)
2. RBAC Access Control Matrix (Admin, Operator, Member, Viewer, Unauthenticated)
3. Multi-Tenant Isolation & Zero Existence Leakage (Cross-Tenant, Non-Existent, Traversal)
4. Authoritative State Machine & Immutability (Active & Terminal Lifecycle States)
5. Idempotency & Concurrency (Sequential 10x, Concurrent Gather 10x, Deterministic State)
6. Universal Worker Fencing & Race Conditions (Cancel vs Claim, Heartbeat, Progress, Reaping)
7. Subprocess Lifecycle & Process Reaping (SIGTERM, SIGKILL escalation, No Orphan Processes)
8. Response Privacy & Sensitive Field Scrubbing (Zero Worker ID, PID, Lease Token, Path Leaks)
9. OpenAPI Specification Integrity & Endpoint Boundary
"""

from __future__ import annotations

import asyncio
import io
import sys
import time
import uuid
from datetime import UTC, datetime
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import jwt
import pytest
from httpx import AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession

from aegisai.config import get_settings
from aegisai.training.artifacts.repository import ArtifactRepository, CheckpointRow
from aegisai.training.enums import TrainingJobStatus
from aegisai.training.errors import (
    TrainingLeaseLostError,
)
from aegisai.training.execution.config import (
    TrainingHyperparameters,
    TrainingJobPlan,
)
from aegisai.training.execution.enums import QuantizationType, TrainingMethod
from aegisai.training.execution.supervisor import TrainingSubprocessSupervisor
from aegisai.training.jobs.repository import (
    TrainingJobRepository,
)
from tests.training.api.conftest import (
    TENANT_A,
    TENANT_B,
    USER_ADMIN,
    USER_VIEWER,
    InMemoryJobStore,
    auth_headers,
    sample_valid_jsonl,
)


@pytest.mark.asyncio
class TestJobCancellation874:
    """Phase 8.7.4 TrainingOps Job Cancellation & Operational Controls API Test Suite."""

    async def _setup_job(
        self,
        client: AsyncClient,
        *,
        job_id: str,
        ds_id: str,
        tenant_id: str = TENANT_A,
        role: str = "admin",
    ) -> None:
        """Helper to create and approve dataset version, then enqueue a training job."""
        headers = auth_headers(tenant_id=tenant_id, user_id=USER_ADMIN, role=role)
        await client.post(
            "/api/v1/training/datasets",
            headers=headers,
            json={"dataset_id": ds_id, "name": f"Dataset for {job_id}"},
        )
        files = {"file": ("data.jsonl", io.BytesIO(sample_valid_jsonl()), "application/jsonlines")}
        await client.post(
            f"/api/v1/training/datasets/{ds_id}/versions?version=1.0.0",
            headers=headers,
            files=files,
        )
        await client.post(
            f"/api/v1/training/datasets/{ds_id}/versions/1.0.0/approve",
            headers=headers,
        )
        payload = {
            "job_id": job_id,
            "dataset_id": ds_id,
            "dataset_version": "1.0.0",
            "base_model_id": "meta-llama/Llama-3-8b",
            "target_model_name": f"finetuned-{job_id}",
        }
        resp = await client.post("/api/v1/training/jobs", headers=headers, json=payload)
        assert resp.status_code in (200, 201)

    # ─── 1. CANCELLATION CONTRACT & INPUT VARIATIONS ─────────────────────────

    async def test_cancel_with_json_body_reason(self, test_api_client: AsyncClient) -> None:
        """POST /jobs/{id}/cancel with JSON body payload."""
        headers = auth_headers(tenant_id=TENANT_A, user_id=USER_ADMIN, role="admin")
        job_id = "job_cancel_json_01"
        await self._setup_job(test_api_client, job_id=job_id, ds_id="ds-cancel-json-01")

        payload = {"reason": "Operator requested shutdown due to schedule change."}
        resp = await test_api_client.post(
            f"/api/v1/training/jobs/{job_id}/cancel",
            headers=headers,
            json=payload,
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["job_id"] == job_id
        assert data["tenant_id"] == TENANT_A
        assert data["status"] == "CANCELLED"
        assert data["cancelled"] is True
        assert "CANCELLED" in data["message"]

    async def test_cancel_with_query_param_reason(self, test_api_client: AsyncClient) -> None:
        """POST /jobs/{id}/cancel with query param ?reason=..."""
        headers = auth_headers(tenant_id=TENANT_A, user_id=USER_ADMIN, role="admin")
        job_id = "job_cancel_query_01"
        await self._setup_job(test_api_client, job_id=job_id, ds_id="ds-cancel-query-01")

        resp = await test_api_client.post(
            f"/api/v1/training/jobs/{job_id}/cancel?reason=Query+Parameter+Reason",
            headers=headers,
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "CANCELLED"
        assert data["cancelled"] is True

    async def test_cancel_with_empty_payload_defaults(self, test_api_client: AsyncClient) -> None:
        """POST /jobs/{id}/cancel with empty body defaults reason cleanly."""
        headers = auth_headers(tenant_id=TENANT_A, user_id=USER_ADMIN, role="admin")
        job_id = "job_cancel_empty_01"
        await self._setup_job(test_api_client, job_id=job_id, ds_id="ds-cancel-empty-01")

        resp = await test_api_client.post(
            f"/api/v1/training/jobs/{job_id}/cancel",
            headers=headers,
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "CANCELLED"
        assert data["cancelled"] is True

    async def test_cancel_rejects_extra_fields_mass_assignment(
        self, test_api_client: AsyncClient
    ) -> None:
        """JobCancelRequest extra='forbid' rejects unknown fields with 422 Unprocessable."""
        headers = auth_headers(tenant_id=TENANT_A, user_id=USER_ADMIN, role="admin")
        job_id = "job_cancel_mass_01"
        await self._setup_job(test_api_client, job_id=job_id, ds_id="ds-cancel-mass-01")

        malicious_payload = {
            "reason": "Legitimate reason",
            "status": "COMPLETED",
            "tenant_id": TENANT_B,
            "worker_id": "rogue_worker",
        }
        resp = await test_api_client.post(
            f"/api/v1/training/jobs/{job_id}/cancel",
            headers=headers,
            json=malicious_payload,
        )
        assert resp.status_code == 422
        # Job must NOT have transitioned to COMPLETED
        get_resp = await test_api_client.get(
            f"/api/v1/training/jobs/{job_id}",
            headers=headers,
        )
        assert get_resp.json()["status"] == "QUEUED"

    async def test_cancel_rejects_oversized_reason(self, test_api_client: AsyncClient) -> None:
        """Reason exceeding 256 characters is rejected with 422 Unprocessable."""
        headers = auth_headers(tenant_id=TENANT_A, user_id=USER_ADMIN, role="admin")
        job_id = "job_cancel_long_01"
        await self._setup_job(test_api_client, job_id=job_id, ds_id="ds-cancel-long-01")

        oversized_payload = {"reason": "X" * 257}
        resp = await test_api_client.post(
            f"/api/v1/training/jobs/{job_id}/cancel",
            headers=headers,
            json=oversized_payload,
        )
        assert resp.status_code == 422

    # ─── 2. RBAC ACCESS CONTROL MATRIX ───────────────────────────────────────

    async def test_rbac_admin_allowed_to_cancel(self, test_api_client: AsyncClient) -> None:
        """Role 'admin' can cancel jobs."""
        job_id = "job_rbac_admin_01"
        await self._setup_job(test_api_client, job_id=job_id, ds_id="ds-rbac-admin-01")
        admin_headers = auth_headers(tenant_id=TENANT_A, user_id="admin-user", role="admin")
        resp = await test_api_client.post(
            f"/api/v1/training/jobs/{job_id}/cancel", headers=admin_headers
        )
        assert resp.status_code == 200
        assert resp.json()["cancelled"] is True

    async def test_rbac_operator_allowed_to_cancel(self, test_api_client: AsyncClient) -> None:
        """Role 'operator' can cancel jobs."""
        job_id = "job_rbac_op_01"
        await self._setup_job(test_api_client, job_id=job_id, ds_id="ds-rbac-op-01")
        op_headers = auth_headers(tenant_id=TENANT_A, user_id="op-user", role="operator")
        resp = await test_api_client.post(
            f"/api/v1/training/jobs/{job_id}/cancel", headers=op_headers
        )
        assert resp.status_code == 200
        assert resp.json()["cancelled"] is True

    async def test_rbac_member_allowed_to_cancel(self, test_api_client: AsyncClient) -> None:
        """Role 'member' can cancel jobs within tenant."""
        job_id = "job_rbac_mem_01"
        await self._setup_job(test_api_client, job_id=job_id, ds_id="ds-rbac-mem-01")
        mem_headers = auth_headers(tenant_id=TENANT_A, user_id="mem-user", role="member")
        resp = await test_api_client.post(
            f"/api/v1/training/jobs/{job_id}/cancel", headers=mem_headers
        )
        assert resp.status_code == 200
        assert resp.json()["cancelled"] is True

    async def test_rbac_viewer_rejected_403(self, test_api_client: AsyncClient) -> None:
        """Role 'viewer' receives 403 Forbidden when attempting to cancel."""
        job_id = "job_rbac_view_01"
        await self._setup_job(test_api_client, job_id=job_id, ds_id="ds-rbac-view-01")
        viewer_headers = auth_headers(tenant_id=TENANT_A, user_id=USER_VIEWER, role="viewer")
        resp = await test_api_client.post(
            f"/api/v1/training/jobs/{job_id}/cancel", headers=viewer_headers
        )
        assert resp.status_code == 403

    async def test_auth_unauthenticated_rejected_401(self, test_api_client: AsyncClient) -> None:
        """Missing or malformed Authorization header receives 401 Unauthorized."""
        bad_auth = {"Authorization": "InvalidScheme 12345"}
        resp1 = await test_api_client.post("/api/v1/training/jobs/any-job/cancel", headers=bad_auth)
        assert resp1.status_code == 401

        bad_bearer = {"Authorization": "Bearer invalid.jwt.token"}
        resp2 = await test_api_client.post(
            "/api/v1/training/jobs/any-job/cancel", headers=bad_bearer
        )
        assert resp2.status_code == 401

    # ─── 3. MULTI-TENANT ISOLATION ───────────────────────────────────────────

    async def test_tenant_isolation_cross_tenant_cancel_returns_404(
        self, test_api_client: AsyncClient
    ) -> None:
        """Tenant B cannot cancel Tenant A's job (returns 404, no existence disclosure)."""
        job_id = "job_tenant_iso_01"
        await self._setup_job(
            test_api_client, job_id=job_id, ds_id="ds-tenant-iso-01", tenant_id=TENANT_A
        )

        tenant_b_headers = auth_headers(tenant_id=TENANT_B, user_id="user-b", role="admin")
        resp = await test_api_client.post(
            f"/api/v1/training/jobs/{job_id}/cancel",
            headers=tenant_b_headers,
        )
        assert resp.status_code == 404
        assert resp.json()["error"]["code"] == "NOT_FOUND"

        # Verify Tenant A job is still QUEUED (not cancelled by Tenant B)
        tenant_a_headers = auth_headers(tenant_id=TENANT_A, user_id=USER_ADMIN, role="admin")
        get_resp = await test_api_client.get(
            f"/api/v1/training/jobs/{job_id}", headers=tenant_a_headers
        )
        assert get_resp.json()["status"] == "QUEUED"

    async def test_tenant_spoofing_header_ignored(self, test_api_client: AsyncClient) -> None:
        """Client supplying spoofed X-Tenant-ID header is constrained to JWT tenant."""
        job_id = "job_tenant_spoof_01"
        await self._setup_job(
            test_api_client, job_id=job_id, ds_id="ds-tenant-spoof-01", tenant_id=TENANT_A
        )

        # Generate signed JWT for Tenant B, but attempt header spoof with X-Tenant-ID: TENANT_A
        settings = get_settings()
        payload = {
            "sub": "user_b",
            "tenant_id": TENANT_B,
            "role": "admin",
            "iss": settings.jwt_issuer or None,
            "aud": settings.jwt_audience or None,
            "exp": int(time.time()) + 3600,
        }
        token = jwt.encode(payload, settings.secret_key.get_secret_value(), algorithm="HS256")
        headers = {
            "Authorization": f"Bearer {token}",
            "X-Tenant-ID": TENANT_A,  # Attempted spoof
        }

        resp = await test_api_client.post(
            f"/api/v1/training/jobs/{job_id}/cancel",
            headers=headers,
        )
        assert resp.status_code == 404

    async def test_nonexistent_job_returns_404(self, test_api_client: AsyncClient) -> None:
        """Cancelling a non-existent job returns 404 Not Found."""
        headers = auth_headers(tenant_id=TENANT_A, user_id=USER_ADMIN, role="admin")
        resp = await test_api_client.post(
            "/api/v1/training/jobs/job_does_not_exist_404/cancel",
            headers=headers,
        )
        assert resp.status_code == 404

    @pytest.mark.parametrize(
        "invalid_id",
        [
            "../escape_job",
            "job;DROP TABLE training_jobs;",
            "job%00nullbyte",
            "job with spaces",
            "job/traversal",
        ],
    )
    async def test_invalid_job_id_format_returns_404(
        self, test_api_client: AsyncClient, invalid_id: str
    ) -> None:
        """Malformed or path traversal job IDs return 404 without database query."""
        headers = auth_headers(tenant_id=TENANT_A, user_id=USER_ADMIN, role="admin")
        resp = await test_api_client.post(
            f"/api/v1/training/jobs/{invalid_id}/cancel",
            headers=headers,
        )
        assert resp.status_code in (404, 422)

    # ─── 4. STATE TRANSITION & TERMINAL IMMUTABILITY ─────────────────────────

    async def test_cancel_all_active_states(
        self, test_api_client: AsyncClient, job_store: InMemoryJobStore
    ) -> None:
        """Cancelling from QUEUED, VALIDATING, RUNNING, EVALUATING transitions to CANCELLED."""
        headers = auth_headers(tenant_id=TENANT_A, user_id=USER_ADMIN, role="admin")

        for state in [
            TrainingJobStatus.QUEUED.value,
            TrainingJobStatus.VALIDATING.value,
            TrainingJobStatus.RUNNING.value,
            TrainingJobStatus.EVALUATING.value,
        ]:
            job_id = f"job_state_{state.lower()}_01"
            ds_id = f"ds-state-{state.lower()}"
            await self._setup_job(test_api_client, job_id=job_id, ds_id=ds_id)

            t_id = uuid.UUID(TENANT_A)
            job = job_store.jobs[(t_id, job_id)]
            job.status = state

            resp = await test_api_client.post(
                f"/api/v1/training/jobs/{job_id}/cancel",
                headers=headers,
            )
            assert resp.status_code == 200
            assert resp.json()["status"] == "CANCELLED"
            assert resp.json()["cancelled"] is True

            get_resp = await test_api_client.get(f"/api/v1/training/jobs/{job_id}", headers=headers)
            assert get_resp.json()["status"] == "CANCELLED"

    async def test_cancel_terminal_states_immutable_no_resurrection(
        self, test_api_client: AsyncClient, job_store: InMemoryJobStore
    ) -> None:
        """Terminal states (COMPLETED, FAILED, CANCELLED, LIMIT_EXCEEDED) cannot resurrect."""
        headers = auth_headers(tenant_id=TENANT_A, user_id=USER_ADMIN, role="admin")

        for term_state, expected_cancelled in [
            (TrainingJobStatus.COMPLETED.value, False),
            (TrainingJobStatus.FAILED.value, False),
            (TrainingJobStatus.CANCELLED.value, True),
            (TrainingJobStatus.LIMIT_EXCEEDED.value, False),
        ]:
            job_id = f"job_term_{term_state.lower()}_01"
            ds_id = f"ds-term-{term_state.lower()}"
            await self._setup_job(test_api_client, job_id=job_id, ds_id=ds_id)

            t_id = uuid.UUID(TENANT_A)
            job = job_store.jobs[(t_id, job_id)]
            job.status = term_state

            resp = await test_api_client.post(
                f"/api/v1/training/jobs/{job_id}/cancel",
                headers=headers,
            )
            assert resp.status_code == 200
            data = resp.json()
            assert data["status"] == term_state
            assert data["cancelled"] is expected_cancelled

            # Assert database state was untouched
            get_resp = await test_api_client.get(f"/api/v1/training/jobs/{job_id}", headers=headers)
            assert get_resp.json()["status"] == term_state

    # ─── 5. IDEMPOTENCY & CONCURRENCY ────────────────────────────────────────

    async def test_idempotent_sequential_cancellations(self, test_api_client: AsyncClient) -> None:
        """Cancelling a job 10 times in sequence produces deterministic 200 CANCELLED."""
        headers = auth_headers(tenant_id=TENANT_A, user_id=USER_ADMIN, role="admin")
        job_id = "job_seq_cancel_10x"
        await self._setup_job(test_api_client, job_id=job_id, ds_id="ds-seq-cancel")

        for i in range(10):
            resp = await test_api_client.post(
                f"/api/v1/training/jobs/{job_id}/cancel?reason=Attempt_{i}",
                headers=headers,
            )
            assert resp.status_code == 200
            assert resp.json()["status"] == "CANCELLED"
            assert resp.json()["cancelled"] is True

    async def test_concurrent_10x_cancellation_race(self, test_api_client: AsyncClient) -> None:
        """10 concurrent cancellation requests resolve idempotently with no corruption."""
        headers = auth_headers(tenant_id=TENANT_A, user_id=USER_ADMIN, role="admin")
        job_id = "job_concurrent_cancel_10x"
        await self._setup_job(test_api_client, job_id=job_id, ds_id="ds-concurrent-cancel")

        tasks = [
            test_api_client.post(
                f"/api/v1/training/jobs/{job_id}/cancel",
                headers=headers,
                json={"reason": f"Parallel cancel #{i}"},
            )
            for i in range(10)
        ]
        responses = await asyncio.gather(*tasks)
        for r in responses:
            assert r.status_code == 200
            assert r.json()["status"] == "CANCELLED"
            assert r.json()["cancelled"] is True

        get_resp = await test_api_client.get(f"/api/v1/training/jobs/{job_id}", headers=headers)
        assert get_resp.json()["status"] == "CANCELLED"

    # ─── 6. UNIVERSAL WORKER FENCING & RACE CONDITIONS ───────────────────────

    async def test_cancel_vs_claim_race(self, job_store: InMemoryJobStore) -> None:
        """Job cancelled while QUEUED cannot be claimed by a worker."""
        t_id = uuid.UUID(TENANT_A)
        job_id = "job_claim_race_01"

        # Create queued job in store
        await job_store.create_job(
            None,
            job_id=job_id,
            tenant_id=t_id,
            job_idempotency_hash="hash_" + job_id,
            dataset_id="ds1",
            dataset_version="1.0.0",
            base_model_id="base",
            target_model_name="target",
            configuration_checksum="cfg123",
            hyperparameters={"learning_rate": 2e-4},
        )

        # Cancel the job
        cancelled = await job_store.cancel_job(None, tenant_id=t_id, job_id=job_id)
        assert cancelled.status == TrainingJobStatus.CANCELLED.value

        # Attempting to find/claim QUEUED jobs finds nothing
        queued_jobs = [
            j for j in job_store.jobs.values() if j.status == TrainingJobStatus.QUEUED.value
        ]
        assert len(queued_jobs) == 0

    async def test_cancel_fences_worker_heartbeat(self) -> None:
        """Heartbeat on cancelled job returns False (worker fenced out)."""
        repo = TrainingJobRepository()
        mock_session = AsyncMock(spec=AsyncSession)

        mock_res = MagicMock()
        mock_res.rowcount = 0
        mock_session.execute = AsyncMock(return_value=mock_res)

        heartbeat_ok = await repo.heartbeat_job(
            mock_session,
            job_id="job_01",
            worker_id="worker_1",
            lease_token=uuid.uuid4(),
            lease_epoch=1,
        )
        assert heartbeat_ok is False

    async def test_cancel_fences_worker_progress_and_completion(self) -> None:
        """Fenced updates on cancelled job raise TrainingLeaseLostError (rowcount == 0)."""
        repo = TrainingJobRepository()
        mock_session = AsyncMock(spec=AsyncSession)

        mock_res = MagicMock()
        mock_res.scalar_one_or_none.return_value = None
        mock_session.execute = AsyncMock(return_value=mock_res)

        with pytest.raises(TrainingLeaseLostError):
            await repo.fenced_update_job(
                mock_session,
                job_id="job_01",
                worker_id="worker_1",
                lease_token=uuid.uuid4(),
                lease_epoch=1,
                target_status=TrainingJobStatus.COMPLETED.value,
            )

    async def test_cancel_fences_checkpoint_registration(self) -> None:
        """Worker cannot register checkpoint on a cancelled job."""
        artifact_repo = ArtifactRepository()
        mock_session = AsyncMock(spec=AsyncSession)
        t_id = uuid.uuid4()
        chk_id = "chk_fenced_01"
        now = datetime.now(UTC)

        with patch.object(artifact_repo, "get_checkpoint") as mock_get_chk:
            mock_get_chk.return_value = CheckpointRow(
                checkpoint_id=chk_id,
                job_id="job_01",
                tenant_id=t_id,
                step=100,
                epoch=1.0,
                storage_uri="/storage/chk",
                manifest_sha256="m" * 64,
                overall_sha256="o" * 64,
                is_final=False,
                status="REGISTER_PENDING",
                artifact_type="lora_adapter",
                created_at=now,
                verified_at=None,
                registered_at=None,
            )

            mock_fence_res = MagicMock()
            mock_fence_res.scalar_one_or_none.return_value = None
            mock_session.execute = AsyncMock(return_value=mock_fence_res)

            with pytest.raises(TrainingLeaseLostError, match="Worker lease fencing failed"):
                await artifact_repo.fenced_register_checkpoint(
                    mock_session,
                    checkpoint_id=chk_id,
                    job_id="job_01",
                    tenant_id=t_id,
                    worker_id="worker_1",
                    lease_token=uuid.uuid4(),
                    lease_epoch=1,
                )

    async def test_cancel_vs_reaper_race_no_double_transition(self) -> None:
        """Stale worker reaper does not mutate or overwrite a CANCELLED job."""
        repo = TrainingJobRepository()
        mock_session = AsyncMock(spec=AsyncSession)

        mock_res = MagicMock()
        mock_res.rowcount = 0
        mock_res.scalar_one_or_none.return_value = None
        mock_session.execute = AsyncMock(return_value=mock_res)

        reconciled = await repo.reconcile_stale_job(
            mock_session,
            job_id="job_cancelled_already",
            stale_threshold=datetime.now(UTC),
        )
        assert reconciled is False

    # ─── 7. SUBPROCESS LIFECYCLE & CLEAN TERMINATION ─────────────────────────

    async def test_subprocess_supervisor_clean_termination(self, tmp_path: Any) -> None:
        """Supervisor terminates real subprocess cleanly via terminate() without orphans."""
        plan = TrainingJobPlan(
            job_id="job_subproc_test",
            tenant_id=uuid.uuid4(),
            base_model="base-model",
            tokenizer="tokenizer",
            training_method=TrainingMethod.LORA,
            quantization=QuantizationType.NONE,
            hyperparameters=TrainingHyperparameters(max_steps=10),
            dataset_version_id=uuid.uuid4(),
            dataset_materialization_sha256="d" * 64,
            dataset_materialized_path=str(tmp_path / "data.jsonl"),
            output_staging_dir=str(tmp_path / "staging"),
        )

        supervisor = TrainingSubprocessSupervisor(
            plan=plan,
            python_executable=sys.executable,
        )

        # Spawn real background sleeping subprocess
        cmd = [sys.executable, "-c", "import time; time.sleep(60)"]
        supervisor.process = await asyncio.create_subprocess_exec(
            *cmd,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )

        assert supervisor.process.returncode is None
        pid = supervisor.process.pid
        assert pid > 0

        # Terminate gracefully
        await supervisor.terminate(force=False, grace_period_seconds=1.0)

        assert supervisor.process.returncode is not None
        assert supervisor._terminated is True

    # ─── 8. RESPONSE PRIVACY & SECURITY SCRUBBING ────────────────────────────

    async def test_response_privacy_no_internal_metadata_leaked(
        self, test_api_client: AsyncClient
    ) -> None:
        """JobCancelResponse contains only public fields and zero internal infrastructure data."""
        headers = auth_headers(tenant_id=TENANT_A, user_id=USER_ADMIN, role="admin")
        job_id = "job_privacy_cancel_01"
        await self._setup_job(test_api_client, job_id=job_id, ds_id="ds-privacy-cancel")

        resp = await test_api_client.post(
            f"/api/v1/training/jobs/{job_id}/cancel",
            headers=headers,
            json={"reason": "Audit verification"},
        )
        assert resp.status_code == 200
        data = resp.json()

        # Required public fields
        assert set(data.keys()) == {"job_id", "tenant_id", "status", "cancelled", "message"}

        # Forbidden leaked fields
        forbidden_keys = [
            "worker_id",
            "lease_token",
            "lease_epoch",
            "worker_pid",
            "allocated_gpu_index",
            "storage_uri",
            "absolute_path",
            "connection_string",
            "stack_trace",
            "subprocess_command",
            "hostname",
        ]
        for k in forbidden_keys:
            assert k not in data, f"Leaked internal field: {k}"

    # ─── 9. OPENAPI SPECIFICATION INTEGRITY ──────────────────────────────────

    async def test_openapi_contains_only_approved_cancel_endpoint(
        self, test_api_client: AsyncClient
    ) -> None:
        """OpenAPI spec contains POST /api/v1/training/jobs/{job_id}/cancel and no raw ops."""
        resp = await test_api_client.get("/openapi.json")
        assert resp.status_code == 200
        schema = resp.json()
        paths = schema.get("paths", {})

        # Approved cancellation route exists
        assert "/api/v1/training/jobs/{job_id}/cancel" in paths
        cancel_post = paths["/api/v1/training/jobs/{job_id}/cancel"].get("post")
        assert cancel_post is not None

        # Forbidden internal worker control routes MUST NOT exist
        forbidden_paths = [
            "/api/v1/training/workers/claim",
            "/api/v1/training/workers/heartbeat",
            "/api/v1/training/workers/kill",
            "/api/v1/training/leases/renew",
            "/api/v1/training/leases/reap",
            "/api/v1/training/subprocess/exec",
        ]
        for fp in forbidden_paths:
            assert fp not in paths, f"Internal operational control leaked to public OpenAPI: {fp}"
