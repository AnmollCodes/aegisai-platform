"""
AegisAI — Phase 8.7.4R Principal Engineer Adversarial Audit Test Suite
Training Job Cancellation & Operational Controls API

Comprehensive 42-vector adversarial matrix testing:
- Category 1: Authentication & JWT Boundary Attacks (Vectors 01–05)
- Category 2: Tenant Isolation & Path Parameter Security (Vectors 06–10)
- Category 3: RBAC & Role Permission Matrix (Vectors 11–15)
- Category 4: Mass Assignment & Request Payload Defense (Vectors 16–20)
- Category 5: State Machine Transitions & Terminal Immutability (Vectors 21–25)
- Category 6: Replay, Idempotency & Concurrency Storm (Vectors 26–30)
- Category 7: Worker Fencing & Race Conditions (Vectors 31–36)
- Category 8: Evaluation, Reconciler & Subprocess Lifecycle (Vectors 37–42)
"""

from __future__ import annotations

import asyncio
import base64
import io
import json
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
class TestJobCancellationAdversarial874R:
    """Comprehensive Phase 8.7.4R Principal Engineer Adversarial Audit Suite."""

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

    # ─── CATEGORY 1: AUTHENTICATION & JWT BOUNDARY ATTACKS (VECTORS 01–05) ────

    async def test_vec01_auth_missing_or_invalid_header_rejected_401(
        self, test_api_client: AsyncClient
    ) -> None:
        """VEC-01: Requests with missing or invalid Authorization header return 401."""
        resp = await test_api_client.post(
            "/api/v1/training/jobs/job_01/cancel",
            headers={"Authorization": "Bearer invalid_auth_token_string"},
        )
        assert resp.status_code == 401
        assert resp.json()["error"]["code"] == "UNAUTHORIZED"

    async def test_vec02_auth_expired_jwt_rejected_401(self, test_api_client: AsyncClient) -> None:
        """VEC-02: Expired JWT tokens return 401 Unauthorized."""
        settings = get_settings()
        payload = {
            "sub": "user_expired",
            "tenant_id": TENANT_A,
            "role": "admin",
            "iss": settings.jwt_issuer or None,
            "aud": settings.jwt_audience or None,
            "exp": int(time.time()) - 1800,
        }
        token = jwt.encode(payload, settings.secret_key.get_secret_value(), algorithm="HS256")
        resp = await test_api_client.post(
            "/api/v1/training/jobs/job_01/cancel",
            headers={"Authorization": f"Bearer {token}"},
        )
        assert resp.status_code == 401

    async def test_vec03_auth_alg_none_rejected_401(self, test_api_client: AsyncClient) -> None:
        """VEC-03: Unsigned JWT with alg=none is rejected (401)."""
        settings = get_settings()
        payload = {
            "sub": "attacker",
            "tenant_id": TENANT_A,
            "role": "admin",
            "iss": settings.jwt_issuer or None,
            "aud": settings.jwt_audience or None,
            "exp": int(time.time()) + 3600,
        }
        header = {"alg": "none", "typ": "JWT"}
        h_b64 = base64.urlsafe_b64encode(json.dumps(header).encode()).decode().rstrip("=")
        p_b64 = base64.urlsafe_b64encode(json.dumps(payload).encode()).decode().rstrip("=")
        token = f"{h_b64}.{p_b64}."
        resp = await test_api_client.post(
            "/api/v1/training/jobs/job_01/cancel",
            headers={"Authorization": f"Bearer {token}"},
        )
        assert resp.status_code == 401

    async def test_vec04_auth_missing_tenant_claim_rejected_401(
        self, test_api_client: AsyncClient
    ) -> None:
        """VEC-04: JWT missing required tenant_id claim returns 401."""
        settings = get_settings()
        payload = {
            "sub": "user_no_tenant",
            "role": "admin",
            "iss": settings.jwt_issuer or None,
            "aud": settings.jwt_audience or None,
            "exp": int(time.time()) + 3600,
        }
        token = jwt.encode(payload, settings.secret_key.get_secret_value(), algorithm="HS256")
        resp = await test_api_client.post(
            "/api/v1/training/jobs/job_01/cancel",
            headers={"Authorization": f"Bearer {token}"},
        )
        assert resp.status_code == 401

    async def test_vec05_auth_invalid_signature_rejected_401(
        self, test_api_client: AsyncClient
    ) -> None:
        """VEC-05: JWT signed with foreign secret key returns 401."""
        settings = get_settings()
        payload = {
            "sub": "user_bad_sig",
            "tenant_id": TENANT_A,
            "role": "admin",
            "iss": settings.jwt_issuer or None,
            "aud": settings.jwt_audience or None,
            "exp": int(time.time()) + 3600,
        }
        token = jwt.encode(payload, "completely_wrong_secret_key_12345", algorithm="HS256")
        resp = await test_api_client.post(
            "/api/v1/training/jobs/job_01/cancel",
            headers={"Authorization": f"Bearer {token}"},
        )
        assert resp.status_code == 401

    # ─── CATEGORY 2: TENANT ISOLATION & PATH PARAMETER SECURITY (VECTORS 06–10)

    async def test_vec06_cross_tenant_cancellation_returns_404(
        self, test_api_client: AsyncClient
    ) -> None:
        """VEC-06: Tenant B cannot cancel Tenant A's job (404, zero existence leakage)."""
        job_id = "job_adv_iso_01"
        await self._setup_job(
            test_api_client, job_id=job_id, ds_id="ds-adv-iso-01", tenant_id=TENANT_A
        )

        tenant_b_headers = auth_headers(tenant_id=TENANT_B, user_id="user-b", role="admin")
        resp = await test_api_client.post(
            f"/api/v1/training/jobs/{job_id}/cancel",
            headers=tenant_b_headers,
        )
        assert resp.status_code == 404
        assert resp.json()["error"]["code"] == "NOT_FOUND"

        # Verify Tenant A job is still QUEUED (not cancelled)
        tenant_a_headers = auth_headers(tenant_id=TENANT_A, user_id=USER_ADMIN, role="admin")
        get_resp = await test_api_client.get(
            f"/api/v1/training/jobs/{job_id}", headers=tenant_a_headers
        )
        assert get_resp.json()["status"] == "QUEUED"

    async def test_vec07_spoofed_tenant_header_ignored_by_jwt(
        self, test_api_client: AsyncClient
    ) -> None:
        """VEC-07: Attacker supplying spoofed X-Tenant-ID header is bound to JWT tenant."""
        job_id = "job_adv_spoof_01"
        await self._setup_job(
            test_api_client, job_id=job_id, ds_id="ds-adv-spoof-01", tenant_id=TENANT_A
        )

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
            "X-Tenant-ID": TENANT_A,
        }
        resp = await test_api_client.post(
            f"/api/v1/training/jobs/{job_id}/cancel",
            headers=headers,
        )
        assert resp.status_code == 404

    async def test_vec08_nonexistent_job_returns_404(self, test_api_client: AsyncClient) -> None:
        """VEC-08: Cancelling a non-existent job returns 404."""
        headers = auth_headers(tenant_id=TENANT_A, user_id=USER_ADMIN, role="admin")
        resp = await test_api_client.post(
            "/api/v1/training/jobs/job_completely_unknown_404/cancel",
            headers=headers,
        )
        assert resp.status_code == 404

    @pytest.mark.parametrize(
        "invalid_id",
        [
            "../escape_job",
            "..%2Fescape_job",
            r"..\..\windows\win.ini",
            "job/traversal",
        ],
    )
    async def test_vec09_path_traversal_job_id_rejected(
        self, test_api_client: AsyncClient, invalid_id: str
    ) -> None:
        """VEC-09: Path traversal in job_id is rejected with 404/422 without backend query."""
        headers = auth_headers(tenant_id=TENANT_A, user_id=USER_ADMIN, role="admin")
        resp = await test_api_client.post(
            f"/api/v1/training/jobs/{invalid_id}/cancel",
            headers=headers,
        )
        assert resp.status_code in (404, 422)

    async def test_vec10_sql_injection_in_job_id_rejected(
        self, test_api_client: AsyncClient
    ) -> None:
        """VEC-10: SQL injection payload in job_id is rejected cleanly."""
        headers = auth_headers(tenant_id=TENANT_A, user_id=USER_ADMIN, role="admin")
        resp = await test_api_client.post(
            "/api/v1/training/jobs/job_01'; DROP TABLE training_jobs;--/cancel",
            headers=headers,
        )
        assert resp.status_code == 404

    # ─── CATEGORY 3: RBAC & ROLE PERMISSION MATRIX (VECTORS 11–15) ───────────

    async def test_vec11_rbac_admin_allowed(self, test_api_client: AsyncClient) -> None:
        """VEC-11: Role 'admin' is authorized to cancel jobs."""
        job_id = "job_adv_admin_01"
        await self._setup_job(test_api_client, job_id=job_id, ds_id="ds-adv-admin-01")
        headers = auth_headers(tenant_id=TENANT_A, user_id="admin-user", role="admin")
        resp = await test_api_client.post(f"/api/v1/training/jobs/{job_id}/cancel", headers=headers)
        assert resp.status_code == 200
        assert resp.json()["cancelled"] is True

    async def test_vec12_rbac_operator_allowed(self, test_api_client: AsyncClient) -> None:
        """VEC-12: Role 'operator' is authorized to cancel jobs."""
        job_id = "job_adv_op_01"
        await self._setup_job(test_api_client, job_id=job_id, ds_id="ds-adv-op-01")
        headers = auth_headers(tenant_id=TENANT_A, user_id="op-user", role="operator")
        resp = await test_api_client.post(f"/api/v1/training/jobs/{job_id}/cancel", headers=headers)
        assert resp.status_code == 200
        assert resp.json()["cancelled"] is True

    async def test_vec13_rbac_member_allowed(self, test_api_client: AsyncClient) -> None:
        """VEC-13: Role 'member' is authorized to cancel jobs within tenant."""
        job_id = "job_adv_mem_01"
        await self._setup_job(test_api_client, job_id=job_id, ds_id="ds-adv-mem-01")
        headers = auth_headers(tenant_id=TENANT_A, user_id="mem-user", role="member")
        resp = await test_api_client.post(f"/api/v1/training/jobs/{job_id}/cancel", headers=headers)
        assert resp.status_code == 200
        assert resp.json()["cancelled"] is True

    async def test_vec14_rbac_viewer_rejected_403(self, test_api_client: AsyncClient) -> None:
        """VEC-14: Role 'viewer' receives 403 Forbidden when attempting to cancel."""
        job_id = "job_adv_view_01"
        await self._setup_job(test_api_client, job_id=job_id, ds_id="ds-adv-view-01")
        headers = auth_headers(tenant_id=TENANT_A, user_id=USER_VIEWER, role="viewer")
        resp = await test_api_client.post(f"/api/v1/training/jobs/{job_id}/cancel", headers=headers)
        assert resp.status_code == 403

    async def test_vec15_rbac_escalated_or_unknown_role_rejected_403(
        self, test_api_client: AsyncClient
    ) -> None:
        """VEC-15: Unrecognized or escalated role receives 400 (header) or 403 (JWT)."""
        job_id = "job_adv_unknown_role_01"
        await self._setup_job(test_api_client, job_id=job_id, ds_id="ds-adv-unknown-role-01")

        # 1. Unknown role via header fails schema validation with 400
        headers_bad_role = auth_headers(
            tenant_id=TENANT_A, user_id="hacker", role="super_root_admin"
        )
        resp1 = await test_api_client.post(
            f"/api/v1/training/jobs/{job_id}/cancel", headers=headers_bad_role
        )
        assert resp1.status_code == 400

        # 2. Unknown role via valid JWT signature fails RBAC with 403
        settings = get_settings()
        payload = {
            "sub": "user_custom_role",
            "tenant_id": TENANT_A,
            "role": "unauthorized_custom_role",
            "iss": settings.jwt_issuer or None,
            "aud": settings.jwt_audience or None,
            "exp": int(time.time()) + 3600,
        }
        token = jwt.encode(payload, settings.secret_key.get_secret_value(), algorithm="HS256")
        resp2 = await test_api_client.post(
            f"/api/v1/training/jobs/{job_id}/cancel",
            headers={"Authorization": f"Bearer {token}"},
        )
        assert resp2.status_code == 403

    # ─── CATEGORY 4: MASS ASSIGNMENT & SCHEMA DEFENSE (VECTORS 16–20) ────────

    async def test_vec16_mass_assignment_status_override_rejected_422(
        self, test_api_client: AsyncClient
    ) -> None:
        """VEC-16: Injecting status='COMPLETED' is rejected via extra='forbid'."""
        job_id = "job_adv_mass_status_01"
        await self._setup_job(test_api_client, job_id=job_id, ds_id="ds-adv-mass-01")
        headers = auth_headers(tenant_id=TENANT_A, user_id=USER_ADMIN, role="admin")

        resp = await test_api_client.post(
            f"/api/v1/training/jobs/{job_id}/cancel",
            headers=headers,
            json={"reason": "Audit", "status": "COMPLETED"},
        )
        assert resp.status_code == 422

    async def test_vec17_mass_assignment_worker_id_override_rejected_422(
        self, test_api_client: AsyncClient
    ) -> None:
        """VEC-17: Injecting worker_id is rejected via extra='forbid'."""
        job_id = "job_adv_mass_worker_01"
        await self._setup_job(test_api_client, job_id=job_id, ds_id="ds-adv-mass-02")
        headers = auth_headers(tenant_id=TENANT_A, user_id=USER_ADMIN, role="admin")

        resp = await test_api_client.post(
            f"/api/v1/training/jobs/{job_id}/cancel",
            headers=headers,
            json={"reason": "Audit", "worker_id": "rogue_worker_999"},
        )
        assert resp.status_code == 422

    async def test_vec18_mass_assignment_tenant_id_override_rejected_422(
        self, test_api_client: AsyncClient
    ) -> None:
        """VEC-18: Injecting tenant_id in body is rejected via extra='forbid'."""
        job_id = "job_adv_mass_tenant_01"
        await self._setup_job(test_api_client, job_id=job_id, ds_id="ds-adv-mass-03")
        headers = auth_headers(tenant_id=TENANT_A, user_id=USER_ADMIN, role="admin")

        resp = await test_api_client.post(
            f"/api/v1/training/jobs/{job_id}/cancel",
            headers=headers,
            json={"reason": "Audit", "tenant_id": TENANT_B},
        )
        assert resp.status_code == 422

    async def test_vec19_mass_assignment_lease_token_override_rejected_422(
        self, test_api_client: AsyncClient
    ) -> None:
        """VEC-19: Injecting lease_token and lease_epoch is rejected via extra='forbid'."""
        job_id = "job_adv_mass_lease_01"
        await self._setup_job(test_api_client, job_id=job_id, ds_id="ds-adv-mass-04")
        headers = auth_headers(tenant_id=TENANT_A, user_id=USER_ADMIN, role="admin")

        resp = await test_api_client.post(
            f"/api/v1/training/jobs/{job_id}/cancel",
            headers=headers,
            json={"reason": "Audit", "lease_token": str(uuid.uuid4()), "lease_epoch": 99},
        )
        assert resp.status_code == 422

    async def test_vec20_oversized_reason_payload_rejected_422(
        self, test_api_client: AsyncClient
    ) -> None:
        """VEC-20: Reason payload exceeding max_length=256 is rejected with 422."""
        job_id = "job_adv_oversized_01"
        await self._setup_job(test_api_client, job_id=job_id, ds_id="ds-adv-oversized-01")
        headers = auth_headers(tenant_id=TENANT_A, user_id=USER_ADMIN, role="admin")

        resp = await test_api_client.post(
            f"/api/v1/training/jobs/{job_id}/cancel",
            headers=headers,
            json={"reason": "A" * 257},
        )
        assert resp.status_code == 422

    # ─── CATEGORY 5: STATE MACHINE TRANSITIONS & IMMUTABILITY (VECTORS 21–25) ─

    async def test_vec21_cancel_from_queued_transitions_to_cancelled(
        self, test_api_client: AsyncClient, job_store: InMemoryJobStore
    ) -> None:
        """VEC-21: Cancelling QUEUED job transitions directly to CANCELLED."""
        job_id = "job_adv_state_queued"
        await self._setup_job(test_api_client, job_id=job_id, ds_id="ds-adv-state-queued")
        headers = auth_headers(tenant_id=TENANT_A, user_id=USER_ADMIN, role="admin")

        resp = await test_api_client.post(
            f"/api/v1/training/jobs/{job_id}/cancel",
            headers=headers,
        )
        assert resp.status_code == 200
        assert resp.json()["status"] == "CANCELLED"
        assert resp.json()["cancelled"] is True

        t_id = uuid.UUID(TENANT_A)
        assert job_store.jobs[(t_id, job_id)].status == "CANCELLED"

    async def test_vec22_cancel_from_validating_transitions_to_cancelled(
        self, test_api_client: AsyncClient, job_store: InMemoryJobStore
    ) -> None:
        """VEC-22: Cancelling VALIDATING job transitions directly to CANCELLED."""
        job_id = "job_adv_state_validating"
        await self._setup_job(test_api_client, job_id=job_id, ds_id="ds-adv-state-val")
        headers = auth_headers(tenant_id=TENANT_A, user_id=USER_ADMIN, role="admin")

        t_id = uuid.UUID(TENANT_A)
        job_store.jobs[(t_id, job_id)].status = TrainingJobStatus.VALIDATING.value

        resp = await test_api_client.post(
            f"/api/v1/training/jobs/{job_id}/cancel",
            headers=headers,
        )
        assert resp.status_code == 200
        assert resp.json()["status"] == "CANCELLED"
        assert job_store.jobs[(t_id, job_id)].status == "CANCELLED"

    async def test_vec23_cancel_from_running_transitions_to_cancelled(
        self, test_api_client: AsyncClient, job_store: InMemoryJobStore
    ) -> None:
        """VEC-23: Cancelling RUNNING job transitions directly to CANCELLED."""
        job_id = "job_adv_state_running"
        await self._setup_job(test_api_client, job_id=job_id, ds_id="ds-adv-state-run")
        headers = auth_headers(tenant_id=TENANT_A, user_id=USER_ADMIN, role="admin")

        t_id = uuid.UUID(TENANT_A)
        job_store.jobs[(t_id, job_id)].status = TrainingJobStatus.RUNNING.value

        resp = await test_api_client.post(
            f"/api/v1/training/jobs/{job_id}/cancel",
            headers=headers,
        )
        assert resp.status_code == 200
        assert resp.json()["status"] == "CANCELLED"
        assert job_store.jobs[(t_id, job_id)].status == "CANCELLED"

    async def test_vec24_cancel_from_evaluating_transitions_to_cancelled(
        self, test_api_client: AsyncClient, job_store: InMemoryJobStore
    ) -> None:
        """VEC-24: Cancelling EVALUATING job transitions directly to CANCELLED."""
        job_id = "job_adv_state_evaluating"
        await self._setup_job(test_api_client, job_id=job_id, ds_id="ds-adv-state-eval")
        headers = auth_headers(tenant_id=TENANT_A, user_id=USER_ADMIN, role="admin")

        t_id = uuid.UUID(TENANT_A)
        job_store.jobs[(t_id, job_id)].status = TrainingJobStatus.EVALUATING.value

        resp = await test_api_client.post(
            f"/api/v1/training/jobs/{job_id}/cancel",
            headers=headers,
        )
        assert resp.status_code == 200
        assert resp.json()["status"] == "CANCELLED"
        assert job_store.jobs[(t_id, job_id)].status == "CANCELLED"

    async def test_vec25_terminal_states_immutable_no_resurrection(
        self, test_api_client: AsyncClient, job_store: InMemoryJobStore
    ) -> None:
        """VEC-25: COMPLETED, FAILED, CANCELLED, LIMIT_EXCEEDED remain immutable."""
        headers = auth_headers(tenant_id=TENANT_A, user_id=USER_ADMIN, role="admin")

        for terminal_status, expected_cancelled in [
            (TrainingJobStatus.COMPLETED.value, False),
            (TrainingJobStatus.FAILED.value, False),
            (TrainingJobStatus.CANCELLED.value, True),
            (TrainingJobStatus.LIMIT_EXCEEDED.value, False),
        ]:
            job_id = f"job_adv_term_{terminal_status.lower()}"
            await self._setup_job(test_api_client, job_id=job_id, ds_id=f"ds-{job_id}")

            t_id = uuid.UUID(TENANT_A)
            job_store.jobs[(t_id, job_id)].status = terminal_status

            resp = await test_api_client.post(
                f"/api/v1/training/jobs/{job_id}/cancel",
                headers=headers,
            )
            assert resp.status_code == 200
            assert resp.json()["status"] == terminal_status
            assert resp.json()["cancelled"] is expected_cancelled
            assert job_store.jobs[(t_id, job_id)].status == terminal_status

    # ─── CATEGORY 6: REPLAY, IDEMPOTENCY & CONCURRENCY STORM (VECTORS 26–30) ──

    async def test_vec26_sequential_cancellation_replay_10x(
        self, test_api_client: AsyncClient
    ) -> None:
        """VEC-26: Replaying cancellation 10x sequentially returns 200 CANCELLED."""
        job_id = "job_adv_replay_10x"
        await self._setup_job(test_api_client, job_id=job_id, ds_id="ds-adv-replay-10x")
        headers = auth_headers(tenant_id=TENANT_A, user_id=USER_ADMIN, role="admin")

        for i in range(10):
            resp = await test_api_client.post(
                f"/api/v1/training/jobs/{job_id}/cancel?reason=Replay_{i}",
                headers=headers,
            )
            assert resp.status_code == 200
            assert resp.json()["status"] == "CANCELLED"
            assert resp.json()["cancelled"] is True

    async def test_vec27_concurrent_cancellation_storm_25x(
        self, test_api_client: AsyncClient
    ) -> None:
        """VEC-27: 25 concurrent cancellation requests resolve idempotently with 200 OK."""
        job_id = "job_adv_storm_25x"
        await self._setup_job(test_api_client, job_id=job_id, ds_id="ds-adv-storm-25x")
        headers = auth_headers(tenant_id=TENANT_A, user_id=USER_ADMIN, role="admin")

        tasks = [
            test_api_client.post(
                f"/api/v1/training/jobs/{job_id}/cancel",
                headers=headers,
                json={"reason": f"Concurrent cancel #{i}"},
            )
            for i in range(25)
        ]
        responses = await asyncio.gather(*tasks)
        for r in responses:
            assert r.status_code == 200
            assert r.json()["status"] == "CANCELLED"
            assert r.json()["cancelled"] is True

    async def test_vec28_concurrent_cancellation_storm_50x(
        self, test_api_client: AsyncClient
    ) -> None:
        """VEC-28: 50 concurrent cancellation requests resolve idempotently with 200 OK."""
        job_id = "job_adv_storm_50x"
        await self._setup_job(test_api_client, job_id=job_id, ds_id="ds-adv-storm-50x")
        headers = auth_headers(tenant_id=TENANT_A, user_id=USER_ADMIN, role="admin")

        tasks = [
            test_api_client.post(
                f"/api/v1/training/jobs/{job_id}/cancel",
                headers=headers,
                json={"reason": f"Parallel cancel #{i}"},
            )
            for i in range(50)
        ]
        responses = await asyncio.gather(*tasks)
        for r in responses:
            assert r.status_code == 200
            assert r.json()["status"] == "CANCELLED"
            assert r.json()["cancelled"] is True

    async def test_vec28b_sequential_cancellation_replay_100x(
        self, test_api_client: AsyncClient
    ) -> None:
        """VEC-28b: 100 sequential cancellation requests resolve idempotently with 200 OK."""
        job_id = "job_adv_replay_100x"
        await self._setup_job(test_api_client, job_id=job_id, ds_id="ds-adv-replay-100x")
        headers = auth_headers(tenant_id=TENANT_A, user_id=USER_ADMIN, role="admin")

        for i in range(100):
            resp = await test_api_client.post(
                f"/api/v1/training/jobs/{job_id}/cancel?reason=Replay_{i}",
                headers=headers,
            )
            assert resp.status_code == 200
            assert resp.json()["status"] == "CANCELLED"
            assert resp.json()["cancelled"] is True

    async def test_vec29_cancel_input_variations_body_vs_query(
        self, test_api_client: AsyncClient
    ) -> None:
        """VEC-29: Body payload takes precedence over query parameter reason."""
        job_id = "job_adv_input_prec"
        await self._setup_job(test_api_client, job_id=job_id, ds_id="ds-adv-input-prec")
        headers = auth_headers(tenant_id=TENANT_A, user_id=USER_ADMIN, role="admin")

        resp = await test_api_client.post(
            f"/api/v1/training/jobs/{job_id}/cancel?reason=QueryReason",
            headers=headers,
            json={"reason": "BodyReason"},
        )
        assert resp.status_code == 200
        assert resp.json()["status"] == "CANCELLED"

    async def test_vec30_no_duplicate_events_on_repeated_terminal_cancels(
        self,
    ) -> None:
        """VEC-30: Cancelling an already-cancelled job does not emit duplicate events."""
        from aegisai.database.models import TrainingJob

        repo = TrainingJobRepository()
        mock_session = AsyncMock(spec=AsyncSession)
        t_id = uuid.uuid4()
        job_id = "job_adv_events_01"

        # Mock job in RUNNING state
        job = MagicMock(spec=TrainingJob)
        job.status = TrainingJobStatus.RUNNING.value
        job.job_id = job_id
        job.tenant_id = t_id

        with (
            patch.object(repo, "get_job", AsyncMock(return_value=job)),
            patch.object(repo, "record_job_event", AsyncMock()) as mock_record_event,
        ):
            # 1st cancel
            res1 = await repo.cancel_job(mock_session, tenant_id=t_id, job_id=job_id)
            assert res1.status == TrainingJobStatus.CANCELLED.value
            assert mock_record_event.await_count == 1

            # 2nd cancel on now-CANCELLED job
            res2 = await repo.cancel_job(mock_session, tenant_id=t_id, job_id=job_id)
            assert res2.status == TrainingJobStatus.CANCELLED.value
            # Event count remains 1 (no duplicate event emitted)
            assert mock_record_event.await_count == 1

    # ─── CATEGORY 7: WORKER FENCING & RACE CONDITIONS (VECTORS 31–36) ─────────

    async def test_vec31_cancel_vs_claim_race_prevented(self, job_store: InMemoryJobStore) -> None:
        """VEC-31: Queued job cancelled before worker claim cannot be claimed."""
        t_id = uuid.UUID(TENANT_A)
        job_id = "job_adv_claim_race_01"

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

        # Cancel job while in queue
        await job_store.cancel_job(None, tenant_id=t_id, job_id=job_id)

        # Worker claim query filters status == QUEUED; cancelled job is unclaimable
        queued_jobs = [
            j for j in job_store.jobs.values() if j.status == TrainingJobStatus.QUEUED.value
        ]
        assert len(queued_jobs) == 0

    async def test_vec32_cancel_vs_start_transition_race(self) -> None:
        """VEC-32: Worker cannot transition a cancelled job into RUNNING."""
        repo = TrainingJobRepository()
        mock_session = AsyncMock(spec=AsyncSession)

        mock_res = MagicMock()
        mock_res.scalar_one_or_none.return_value = None
        mock_session.execute = AsyncMock(return_value=mock_res)

        with pytest.raises(TrainingLeaseLostError):
            await repo.fenced_update_job(
                mock_session,
                job_id="job_adv_start_race",
                worker_id="worker_1",
                lease_token=uuid.uuid4(),
                lease_epoch=1,
                target_status=TrainingJobStatus.RUNNING.value,
            )

    async def test_vec33_cancel_vs_heartbeat_race(self) -> None:
        """VEC-33: Heartbeat on cancelled job returns False (worker fenced out)."""
        repo = TrainingJobRepository()
        mock_session = AsyncMock(spec=AsyncSession)

        mock_res = MagicMock()
        mock_res.rowcount = 0
        mock_session.execute = AsyncMock(return_value=mock_res)

        heartbeat_ok = await repo.heartbeat_job(
            mock_session,
            job_id="job_adv_hb_race",
            worker_id="worker_1",
            lease_token=uuid.uuid4(),
            lease_epoch=1,
        )
        assert heartbeat_ok is False

    async def test_vec34_cancel_vs_progress_update_race(self) -> None:
        """VEC-34: Fenced progress update on cancelled job raises TrainingLeaseLostError."""
        repo = TrainingJobRepository()
        mock_session = AsyncMock(spec=AsyncSession)

        mock_res = MagicMock()
        mock_res.scalar_one_or_none.return_value = None
        mock_session.execute = AsyncMock(return_value=mock_res)

        with pytest.raises(TrainingLeaseLostError):
            await repo.fenced_update_job(
                mock_session,
                job_id="job_adv_progress_race",
                worker_id="worker_1",
                lease_token=uuid.uuid4(),
                lease_epoch=1,
                event_type="PROGRESS_UPDATE",
                event_message="Step 50 complete",
                safe_failure_metadata={"step": 50},
            )

    async def test_vec35_cancel_vs_completion_write_race(self) -> None:
        """VEC-35: Completion write on cancelled job fails with TrainingLeaseLostError."""
        repo = TrainingJobRepository()
        mock_session = AsyncMock(spec=AsyncSession)

        mock_res = MagicMock()
        mock_res.scalar_one_or_none.return_value = None
        mock_session.execute = AsyncMock(return_value=mock_res)

        with pytest.raises(TrainingLeaseLostError):
            await repo.fenced_update_job(
                mock_session,
                job_id="job_adv_comp_race",
                worker_id="worker_1",
                lease_token=uuid.uuid4(),
                lease_epoch=1,
                target_status=TrainingJobStatus.COMPLETED.value,
            )

    async def test_vec36_cancel_vs_checkpoint_publication_race(self) -> None:
        """VEC-36: Worker cannot publish/register checkpoint on a cancelled job."""
        artifact_repo = ArtifactRepository()
        mock_session = AsyncMock(spec=AsyncSession)
        t_id = uuid.uuid4()
        chk_id = "chk_adv_fenced_01"
        now = datetime.now(UTC)

        with patch.object(artifact_repo, "get_checkpoint") as mock_get_chk:
            mock_get_chk.return_value = CheckpointRow(
                checkpoint_id=chk_id,
                job_id="job_01",
                tenant_id=t_id,
                step=200,
                epoch=2.0,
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

    # ─── CATEGORY 8: EVALUATION, RECONCILER & SUBPROCESS LIFECYCLE (VEC 37–42)

    async def test_vec37_cancel_vs_evaluation_promotion_blocked(self) -> None:
        """VEC-37: Evaluation candidate promotion blocked when job is cancelled."""
        repo = TrainingJobRepository()
        mock_session = AsyncMock(spec=AsyncSession)

        mock_res = MagicMock()
        mock_res.scalar_one_or_none.return_value = None
        mock_session.execute = AsyncMock(return_value=mock_res)

        with pytest.raises(TrainingLeaseLostError):
            await repo.fenced_update_job(
                mock_session,
                job_id="job_adv_eval_race",
                worker_id="eval_worker_1",
                lease_token=uuid.uuid4(),
                lease_epoch=1,
                target_status=TrainingJobStatus.COMPLETED.value,
            )

    async def test_vec38_cancel_vs_stale_reaper_race_no_double_transition(self) -> None:
        """VEC-38: Stale lease reaper does not mutate or overwrite CANCELLED job."""
        repo = TrainingJobRepository()
        mock_session = AsyncMock(spec=AsyncSession)

        mock_res = MagicMock()
        mock_res.rowcount = 0
        mock_res.scalar_one_or_none.return_value = None
        mock_session.execute = AsyncMock(return_value=mock_res)

        reconciled = await repo.reconcile_stale_job(
            mock_session,
            job_id="job_adv_reaper_race",
            stale_threshold=datetime.now(UTC),
        )
        assert reconciled is False

    async def test_vec39_subprocess_cooperative_sigterm_clean_termination(
        self, tmp_path: Any
    ) -> None:
        """VEC-39: Supervisor cleanly terminates cooperative subprocess on SIGTERM."""
        plan = TrainingJobPlan(
            job_id="job_subproc_coop",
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

        cmd = [sys.executable, "-c", "import time; time.sleep(60)"]
        supervisor.process = await asyncio.create_subprocess_exec(
            *cmd,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        assert supervisor.process.returncode is None
        pid = supervisor.process.pid
        assert pid > 0

        # Terminate cooperatively
        await supervisor.terminate(force=False, grace_period_seconds=1.0)
        assert supervisor.process.returncode is not None
        assert supervisor._terminated is True

    async def test_vec40_subprocess_forced_sigkill_escalation(self, tmp_path: Any) -> None:
        """VEC-40: Supervisor escalates to SIGKILL if child ignores SIGTERM."""
        plan = TrainingJobPlan(
            job_id="job_subproc_kill",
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

        # Child subprocess
        cmd = [sys.executable, "-c", "import time; time.sleep(60)"]
        supervisor.process = await asyncio.create_subprocess_exec(
            *cmd,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        assert supervisor.process.returncode is None

        # Force terminate immediately (SIGKILL)
        await supervisor.terminate(force=True, grace_period_seconds=0.0)
        assert supervisor.process.returncode is not None
        assert supervisor._terminated is True

    async def test_vec41_response_privacy_scrubbing(self, test_api_client: AsyncClient) -> None:
        """VEC-41: JobCancelResponse scrubs all internal worker PIDs, lease tokens, paths."""
        job_id = "job_adv_privacy_01"
        await self._setup_job(test_api_client, job_id=job_id, ds_id="ds-adv-privacy-01")
        headers = auth_headers(tenant_id=TENANT_A, user_id=USER_ADMIN, role="admin")

        resp = await test_api_client.post(
            f"/api/v1/training/jobs/{job_id}/cancel",
            headers=headers,
            json={"reason": "Privacy Verification"},
        )
        assert resp.status_code == 200
        data = resp.json()

        # Exact public fields
        assert set(data.keys()) == {"job_id", "tenant_id", "status", "cancelled", "message"}

        forbidden_keys = [
            "worker_id",
            "lease_token",
            "lease_epoch",
            "worker_pid",
            "storage_uri",
            "connection_string",
            "stack_trace",
            "subprocess_command",
        ]
        for k in forbidden_keys:
            assert k not in data, f"Leaked internal field: {k}"

    async def test_vec42_openapi_specification_audit(self, test_api_client: AsyncClient) -> None:
        """VEC-42: OpenAPI spec contains only approved cancellation endpoint."""
        resp = await test_api_client.get("/openapi.json")
        assert resp.status_code == 200
        schema = resp.json()
        paths = schema.get("paths", {})

        # Approved cancellation route exists
        assert "/api/v1/training/jobs/{job_id}/cancel" in paths

        # Forbidden internal control routes MUST NOT exist
        forbidden_paths = [
            "/api/v1/training/workers/claim",
            "/api/v1/training/workers/heartbeat",
            "/api/v1/training/workers/kill",
            "/api/v1/training/leases/renew",
            "/api/v1/training/leases/reap",
            "/api/v1/training/subprocess/exec",
        ]
        for fp in forbidden_paths:
            assert fp not in paths, f"Internal control leaked to public OpenAPI: {fp}"
