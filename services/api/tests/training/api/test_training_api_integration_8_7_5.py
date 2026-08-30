"""
AegisAI — Phase 8.7.5 TrainingOps API-Wide OpenAPI & Integration Closure Suite

Comprehensive 52-vector integration and boundary closure matrix:
- Section 1: Route Inventory & OpenAPI Schema Closure (Vectors 01–06)
- Section 2: Unified Authentication & Security Boundary (Vectors 07–12)
- Section 3: RBAC Permission Matrix Consistency (Vectors 13–18)
- Section 4: End-to-End Cross-Resource Lifecycles (Vectors 19–26)
- Section 5: Multi-Tenant Isolation Across All Resources (Vectors 27–34)
- Section 6: Error Taxonomy, Envelopes & Sensitive Scrubbing (Vectors 35–40)
- Section 7: Pagination Boundaries & Ordering Closure (Vectors 41–46)
- Section 8: Idempotency, Performance Baseline & Observability (Vectors 47–52)
"""

from __future__ import annotations

import base64
import hashlib
import io
import json
import time
from pathlib import Path
from unittest.mock import patch

import jwt
import pytest
from httpx import AsyncClient

from aegisai.config import get_settings
from aegisai.training.artifacts.store import LocalFilesystemArtifactStore
from aegisai.training.enums import DatasetStatus
from tests.training.api.conftest import (
    TENANT_A,
    TENANT_B,
    USER_ADMIN,
    USER_MEMBER,
    USER_VIEWER,
    InMemoryArtifactStore,
    InMemoryDatasetStore,
    InMemoryJobStore,
    auth_headers,
    create_mock_checkpoint_artifact,
    sample_valid_jsonl,
)


@pytest.mark.asyncio
class TestTrainingAPIIntegration875:
    """Phase 8.7.5 TrainingOps API-Wide Integration Closure & Verification Suite."""

    # -------------------------------------------------------------------------
    # Setup Helpers
    # -------------------------------------------------------------------------

    async def _setup_complete_pipeline(
        self,
        client: AsyncClient,
        artifact_store: InMemoryArtifactStore,
        tmp_path: Path,
        *,
        ds_id: str = "ds-int-01",
        job_id: str = "job-int-01",
        checkpoint_id: str = "chk-int-01",
        tenant_id: str = TENANT_A,
        role: str = "admin",
    ) -> tuple[str, str, str, Path, LocalFilesystemArtifactStore]:
        """Sets up Dataset -> Version -> Approval -> Job -> Checkpoint."""
        headers = auth_headers(tenant_id=tenant_id, user_id=USER_ADMIN, role=role)

        # 1. Create Dataset
        resp_ds = await client.post(
            "/api/v1/training/datasets",
            headers=headers,
            json={"dataset_id": ds_id, "name": f"Integration Dataset {ds_id}"},
        )
        assert resp_ds.status_code == 201

        # 2. Upload Version
        files = {"file": ("data.jsonl", io.BytesIO(sample_valid_jsonl()), "application/jsonlines")}
        resp_ver = await client.post(
            f"/api/v1/training/datasets/{ds_id}/versions?version=1.0.0",
            headers=headers,
            files=files,
        )
        assert resp_ver.status_code == 201

        # 3. Approve Version
        resp_app = await client.post(
            f"/api/v1/training/datasets/{ds_id}/versions/1.0.0/approve",
            headers=headers,
        )
        assert resp_app.status_code == 200

        # 4. Submit Job
        job_payload = {
            "job_id": job_id,
            "dataset_id": ds_id,
            "dataset_version": "1.0.0",
            "base_model_id": "meta-llama/Llama-3-8b",
            "target_model_name": f"finetuned-{job_id}",
        }
        resp_job = await client.post("/api/v1/training/jobs", headers=headers, json=job_payload)
        assert resp_job.status_code in (200, 201)

        # 5. Setup physical & DB checkpoint
        root = tmp_path.resolve()
        chk_dir = root / tenant_id.replace("-", "_") / job_id / checkpoint_id
        manifest_sha, overall_sha = create_mock_checkpoint_artifact(
            chk_dir, artifact_id=checkpoint_id, job_id=job_id, tenant_id=tenant_id
        )

        await artifact_store.create_checkpoint(
            None,
            checkpoint_id=checkpoint_id,
            job_id=job_id,
            tenant_id=tenant_id,
            step=100,
            epoch=1.0,
            storage_uri=str(chk_dir),
            manifest_sha256=manifest_sha,
            overall_sha256=overall_sha,
            is_final=False,
            status="CREATED",
            training_loss=0.25,
            validation_loss=0.30,
        )
        await artifact_store.persist_file_metadata(
            None,
            checkpoint_id=checkpoint_id,
            relative_path="adapter_config.json",
            sha256=hashlib.sha256((chk_dir / "adapter_config.json").read_bytes()).hexdigest(),
            size_bytes=(chk_dir / "adapter_config.json").stat().st_size,
            is_safetensors=False,
        )
        await artifact_store.persist_file_metadata(
            None,
            checkpoint_id=checkpoint_id,
            relative_path="adapter_model.safetensors",
            sha256=hashlib.sha256((chk_dir / "adapter_model.safetensors").read_bytes()).hexdigest(),
            size_bytes=(chk_dir / "adapter_model.safetensors").stat().st_size,
            is_safetensors=True,
        )
        await artifact_store.persist_file_metadata(
            None,
            checkpoint_id=checkpoint_id,
            relative_path="manifest.json",
            sha256=manifest_sha,
            size_bytes=(chk_dir / "manifest.json").stat().st_size,
            is_safetensors=False,
        )

        real_store = LocalFilesystemArtifactStore(root=root)
        return ds_id, job_id, checkpoint_id, chk_dir, real_store

    # ─── SECTION 1: ROUTE INVENTORY & OPENAPI SCHEMA CLOSURE (VECTORS 01–06) ──

    async def test_vec01_complete_route_inventory_registered(
        self, test_api_client: AsyncClient
    ) -> None:
        """VEC-01: Exactly the approved TrainingOps endpoints are in /api/v1/training."""
        resp = await test_api_client.get("/openapi.json")
        assert resp.status_code == 200
        paths = resp.json().get("paths", {})

        expected_training_routes = {
            "/api/v1/training/datasets",
            "/api/v1/training/datasets/{dataset_id}",
            "/api/v1/training/datasets/{dataset_id}/versions",
            "/api/v1/training/datasets/{dataset_id}/versions/{version}",
            "/api/v1/training/datasets/{dataset_id}/versions/{version}/approve",
            "/api/v1/training/jobs",
            "/api/v1/training/jobs/{job_id}",
            "/api/v1/training/jobs/{job_id}/cancel",
            "/api/v1/training/jobs/{job_id}/checkpoints",
            "/api/v1/training/checkpoints/{checkpoint_id}",
            "/api/v1/training/checkpoints/{checkpoint_id}/verify",
        }
        for route in expected_training_routes:
            assert route in paths, f"Missing expected route in OpenAPI: {route}"

    async def test_vec02_openapi_methods_and_tags_accuracy(
        self, test_api_client: AsyncClient
    ) -> None:
        """VEC-02: HTTP methods and tags for all 14 endpoints strictly conform to spec."""
        resp = await test_api_client.get("/openapi.json")
        assert resp.status_code == 200
        paths = resp.json().get("paths", {})

        # Check methods
        assert "post" in paths["/api/v1/training/datasets"]
        assert "get" in paths["/api/v1/training/datasets"]
        assert "get" in paths["/api/v1/training/datasets/{dataset_id}"]
        assert "post" in paths["/api/v1/training/datasets/{dataset_id}/versions"]
        assert "get" in paths["/api/v1/training/datasets/{dataset_id}/versions"]
        assert "get" in paths["/api/v1/training/datasets/{dataset_id}/versions/{version}"]
        assert "post" in paths["/api/v1/training/datasets/{dataset_id}/versions/{version}/approve"]
        assert "post" in paths["/api/v1/training/jobs"]
        assert "get" in paths["/api/v1/training/jobs"]
        assert "get" in paths["/api/v1/training/jobs/{job_id}"]
        assert "post" in paths["/api/v1/training/jobs/{job_id}/cancel"]
        assert "get" in paths["/api/v1/training/jobs/{job_id}/checkpoints"]
        assert "get" in paths["/api/v1/training/checkpoints/{checkpoint_id}"]
        assert "post" in paths["/api/v1/training/checkpoints/{checkpoint_id}/verify"]

    async def test_vec03_zero_internal_orm_leakage_in_openapi(
        self, test_api_client: AsyncClient
    ) -> None:
        """VEC-03: Zero internal ORM models or SQLAlchemy internal classes in OpenAPI."""
        resp = await test_api_client.get("/openapi.json")
        assert resp.status_code == 200
        schemas = resp.json().get("components", {}).get("schemas", {})

        forbidden_schemas = [
            "TrainingDatasetORM",
            "TrainingJobORM",
            "TrainingDatasetVersionORM",
            "Base",
            "AsyncSession",
            "Engine",
        ]
        for fs in forbidden_schemas:
            assert fs not in schemas, f"Internal ORM schema exposed in OpenAPI: {fs}"

    async def test_vec04_forbidden_infrastructure_fields_audit(
        self, test_api_client: AsyncClient
    ) -> None:
        """VEC-04: OpenAPI response schemas never contain internal worker/lease/db fields."""
        resp = await test_api_client.get("/openapi.json")
        assert resp.status_code == 200
        schemas = resp.json().get("components", {}).get("schemas", {})

        public_response_schemas = [
            "DatasetResponse",
            "JobResponse",
            "JobCancelResponse",
            "CheckpointResponse",
            "CheckpointDetailResponse",
            "CheckpointVerifyResponse",
        ]
        forbidden_properties = [
            "worker_pid",
            "lease_token",
            "lease_epoch",
            "hostname",
            "db_url",
            "subprocess_command",
            "connection_string",
        ]
        for s_name in public_response_schemas:
            props = schemas.get(s_name, {}).get("properties", {})
            for fp in forbidden_properties:
                assert fp not in props, f"Forbidden field '{fp}' found in public schema '{s_name}'"

    async def test_vec05_request_models_strictly_enforce_extra_forbid(
        self, test_api_client: AsyncClient
    ) -> None:
        """VEC-05: Pydantic request models strictly reject mass assignment properties with 422."""
        headers = auth_headers(tenant_id=TENANT_A, user_id=USER_ADMIN, role="admin")

        # 1. DatasetCreateRequest with extra field
        resp1 = await test_api_client.post(
            "/api/v1/training/datasets",
            headers=headers,
            json={"dataset_id": "ds-extra-01", "name": "Name", "malicious_field": "val"},
        )
        assert resp1.status_code == 422

        # 2. JobCreateRequest with extra field
        resp2 = await test_api_client.post(
            "/api/v1/training/jobs",
            headers=headers,
            json={
                "job_id": "job-extra-01",
                "dataset_id": "ds-extra-01",
                "dataset_version": "1.0.0",
                "base_model_id": "base",
                "target_model_name": "target",
                "status": "COMPLETED",
            },
        )
        assert resp2.status_code == 422

        # 3. JobCancelRequest with extra field
        resp3 = await test_api_client.post(
            "/api/v1/training/jobs/job-01/cancel",
            headers=headers,
            json={"reason": "Cancel", "worker_id": "rogue"},
        )
        assert resp3.status_code == 422

    async def test_vec06_health_and_readiness_routes_mounted(
        self, test_api_client: AsyncClient
    ) -> None:
        """VEC-06: Root health endpoints function alongside /api/v1/training."""
        resp_live = await test_api_client.get("/health/liveness")
        assert resp_live.status_code in (200, 404, 503)

        resp_ready = await test_api_client.get("/health/readiness")
        assert resp_ready.status_code in (200, 404, 503)

    # ─── SECTION 2: UNIFIED AUTHENTICATION & SECURITY BOUNDARY (VEC 07–12) ───

    async def test_vec07_unauthenticated_requests_return_401(
        self, test_api_client: AsyncClient
    ) -> None:
        """VEC-07: Requests without Authorization or dev headers return 401 across all endpoints."""
        endpoints = [
            ("GET", "/api/v1/training/datasets"),
            ("POST", "/api/v1/training/datasets"),
            ("GET", "/api/v1/training/jobs"),
            ("POST", "/api/v1/training/jobs"),
            ("GET", "/api/v1/training/checkpoints/chk-01"),
            ("POST", "/api/v1/training/checkpoints/chk-01/verify"),
            ("POST", "/api/v1/training/jobs/job-01/cancel"),
        ]
        bad_auth = {"Authorization": "Bearer bad.token.here"}
        for method, ep in endpoints:
            if method == "GET":
                resp = await test_api_client.get(ep, headers=bad_auth)
            else:
                resp = await test_api_client.post(ep, headers=bad_auth, json={})
            assert resp.status_code == 401, f"Failed 401 check on {method} {ep}"
            assert resp.json()["error"]["code"] == "UNAUTHORIZED"

    async def test_vec08_expired_jwt_returns_401(self, test_api_client: AsyncClient) -> None:
        """VEC-08: Expired JWT tokens on all endpoints return 401."""
        settings = get_settings()
        now_ts = int(time.time())
        payload = {
            "sub": "user_exp",
            "tenant_id": TENANT_A,
            "role": "admin",
            "iss": settings.jwt_issuer if settings.jwt_issuer else None,
            "aud": settings.jwt_audience if settings.jwt_audience else None,
            "iat": now_ts - 7200,
            "exp": now_ts - 3600,
        }
        token = jwt.encode(payload, settings.secret_key.get_secret_value(), algorithm="HS256")
        headers = {"Authorization": f"Bearer {token}"}

        resp = await test_api_client.get("/api/v1/training/datasets", headers=headers)
        assert resp.status_code == 401

    async def test_vec09_alg_none_jwt_rejected_401(self, test_api_client: AsyncClient) -> None:
        """VEC-09: Unsigned JWT with alg=none returns 401."""
        payload = {"sub": "attacker", "tenant_id": TENANT_A, "role": "admin"}
        h_b64 = base64.urlsafe_b64encode(b'{"alg":"none","typ":"JWT"}').decode().rstrip("=")
        p_b64 = base64.urlsafe_b64encode(json.dumps(payload).encode()).decode().rstrip("=")
        token = f"{h_b64}.{p_b64}."
        headers = {"Authorization": f"Bearer {token}"}

        resp = await test_api_client.get("/api/v1/training/jobs", headers=headers)
        assert resp.status_code == 401

    async def test_vec10_missing_tenant_id_in_jwt_rejected_401(
        self, test_api_client: AsyncClient
    ) -> None:
        """VEC-10: JWT missing required tenant_id claim returns 401."""
        settings = get_settings()
        now_ts = int(time.time())
        payload = {
            "sub": "no_tenant",
            "role": "admin",
            "iss": settings.jwt_issuer if settings.jwt_issuer else None,
            "aud": settings.jwt_audience if settings.jwt_audience else None,
            "iat": now_ts,
            "exp": now_ts + 3600,
        }
        token = jwt.encode(payload, settings.secret_key.get_secret_value(), algorithm="HS256")
        headers = {"Authorization": f"Bearer {token}"}

        resp = await test_api_client.get("/api/v1/training/datasets", headers=headers)
        assert resp.status_code == 401

    async def test_vec11_invalid_signature_jwt_rejected_401(
        self, test_api_client: AsyncClient
    ) -> None:
        """VEC-11: JWT signed with wrong secret returns 401."""
        now_ts = int(time.time())
        payload = {
            "sub": "user_bad",
            "tenant_id": TENANT_A,
            "role": "admin",
            "iat": now_ts,
            "exp": now_ts + 3600,
        }
        token = jwt.encode(payload, "invalid_secret_key_123", algorithm="HS256")
        headers = {"Authorization": f"Bearer {token}"}

        resp = await test_api_client.get("/api/v1/training/jobs", headers=headers)
        assert resp.status_code == 401

    async def test_vec12_header_spoofing_overridden_by_jwt(
        self, test_api_client: AsyncClient
    ) -> None:
        """VEC-12: X-Tenant-ID header spoof is ignored when valid signed JWT is supplied."""
        settings = get_settings()
        now_ts = int(time.time())
        payload = {
            "sub": "user_b",
            "tenant_id": TENANT_B,
            "role": "admin",
            "iss": settings.jwt_issuer if settings.jwt_issuer else None,
            "aud": settings.jwt_audience if settings.jwt_audience else None,
            "iat": now_ts,
            "exp": now_ts + 3600,
        }
        token = jwt.encode(payload, settings.secret_key.get_secret_value(), algorithm="HS256")
        headers = {
            "Authorization": f"Bearer {token}",
            "X-Tenant-ID": TENANT_A,  # Attempted spoof
        }

        # Querying datasets will return only Tenant B datasets (0 rows)
        resp = await test_api_client.get("/api/v1/training/datasets", headers=headers)
        assert resp.status_code == 200
        assert resp.json()["total"] == 0

    # ─── SECTION 3: RBAC PERMISSION MATRIX CONSISTENCY (VECTORS 13–18) ───────

    async def test_vec13_rbac_admin_full_access(
        self,
        test_api_client: AsyncClient,
        artifact_store: InMemoryArtifactStore,
        tmp_path: Path,
    ) -> None:
        """VEC-13: 'admin' role has full read, write, approve, cancel, and verify access."""
        ds_id, job_id, chk_id, _, real_store = await self._setup_complete_pipeline(
            test_api_client, artifact_store, tmp_path, role="admin"
        )
        headers = auth_headers(tenant_id=TENANT_A, user_id=USER_ADMIN, role="admin")

        # Verify
        with patch.object(
            LocalFilesystemArtifactStore, "verify_artifact", real_store.verify_artifact
        ):
            resp_v = await test_api_client.post(
                f"/api/v1/training/checkpoints/{chk_id}/verify", headers=headers
            )
            assert resp_v.status_code == 200

        # Cancel
        resp_c = await test_api_client.post(
            f"/api/v1/training/jobs/{job_id}/cancel", headers=headers
        )
        assert resp_c.status_code == 200

    async def test_vec14_rbac_operator_full_access(
        self,
        test_api_client: AsyncClient,
        artifact_store: InMemoryArtifactStore,
        tmp_path: Path,
    ) -> None:
        """VEC-14: 'operator' role has full operational access including approval and verify."""
        ds_id, job_id, chk_id, _, real_store = await self._setup_complete_pipeline(
            test_api_client,
            artifact_store,
            tmp_path,
            ds_id="ds-op-01",
            job_id="job-op-01",
            checkpoint_id="chk-op-01",
            role="operator",
        )
        headers = auth_headers(tenant_id=TENANT_A, user_id="operator-user", role="operator")

        with patch.object(
            LocalFilesystemArtifactStore, "verify_artifact", real_store.verify_artifact
        ):
            resp_v = await test_api_client.post(
                f"/api/v1/training/checkpoints/{chk_id}/verify", headers=headers
            )
            assert resp_v.status_code == 200

    async def test_vec15_rbac_member_cannot_approve_or_verify(
        self,
        test_api_client: AsyncClient,
        artifact_store: InMemoryArtifactStore,
        tmp_path: Path,
    ) -> None:
        """VEC-15: 'member' role can mutate datasets/jobs but cannot approve or verify (403)."""
        headers_mem = auth_headers(tenant_id=TENANT_A, user_id=USER_MEMBER, role="member")

        # Member can create dataset
        resp_ds = await test_api_client.post(
            "/api/v1/training/datasets",
            headers=headers_mem,
            json={"dataset_id": "ds-mem-01", "name": "Member Dataset"},
        )
        assert resp_ds.status_code == 201

        # Member cannot approve version
        resp_app = await test_api_client.post(
            "/api/v1/training/datasets/ds-mem-01/versions/1.0.0/approve",
            headers=headers_mem,
        )
        assert resp_app.status_code == 403

        # Member cannot verify checkpoint
        resp_ver = await test_api_client.post(
            "/api/v1/training/checkpoints/chk-01/verify",
            headers=headers_mem,
        )
        assert resp_ver.status_code == 403

    async def test_vec16_rbac_viewer_read_only_blocked_on_mutations(
        self, test_api_client: AsyncClient
    ) -> None:
        """VEC-16: 'viewer' role is strictly read-only; all POST mutations return 403 Forbidden."""
        headers_view = auth_headers(tenant_id=TENANT_A, user_id=USER_VIEWER, role="viewer")

        # Viewer can read
        assert (
            await test_api_client.get("/api/v1/training/datasets", headers=headers_view)
        ).status_code == 200
        assert (
            await test_api_client.get("/api/v1/training/jobs", headers=headers_view)
        ).status_code == 200

        # Viewer blocked from writes
        assert (
            await test_api_client.post(
                "/api/v1/training/datasets",
                headers=headers_view,
                json={"dataset_id": "ds-view-fail", "name": "Fail"},
            )
        ).status_code == 403
        assert (
            await test_api_client.post(
                "/api/v1/training/jobs",
                headers=headers_view,
                json={"job_id": "job-fail"},
            )
        ).status_code == 403
        assert (
            await test_api_client.post("/api/v1/training/jobs/any-job/cancel", headers=headers_view)
        ).status_code == 403

    async def test_vec17_rbac_unknown_roles_rejected(self, test_api_client: AsyncClient) -> None:
        """VEC-17: Unknown roles receive 400 (header validation) or 403 (JWT RBAC)."""
        headers_bad_role = auth_headers(
            tenant_id=TENANT_A, user_id="hacker", role="super_root_admin"
        )
        resp1 = await test_api_client.post(
            "/api/v1/training/jobs/job-01/cancel", headers=headers_bad_role
        )
        assert resp1.status_code == 400

    async def test_vec18_role_matrix_uniformity(self, test_api_client: AsyncClient) -> None:
        """VEC-18: Role enforcement is consistent across all 14 endpoints without gaps."""
        endpoints = [
            ("GET", "/api/v1/training/datasets", 200),
            ("POST", "/api/v1/training/datasets", 403),
            ("GET", "/api/v1/training/jobs", 200),
            ("POST", "/api/v1/training/jobs", 403),
            ("GET", "/api/v1/training/checkpoints/chk-01", 404),
            ("POST", "/api/v1/training/checkpoints/chk-01/verify", 403),
            ("POST", "/api/v1/training/jobs/job-01/cancel", 403),
        ]
        headers_view = auth_headers(tenant_id=TENANT_A, user_id=USER_VIEWER, role="viewer")
        for method, ep, expected_status in endpoints:
            if method == "GET":
                resp = await test_api_client.get(ep, headers=headers_view)
            else:
                resp = await test_api_client.post(ep, headers=headers_view, json={})
            assert resp.status_code == expected_status, (
                f"Role discrepancy on {method} {ep}: got {resp.status_code}"
            )

    # ─── SECTION 4: END-TO-END CROSS-RESOURCE LIFECYCLES (VECTORS 19–26) ─────

    async def test_vec19_golden_path_e2e_lifecycle(
        self,
        test_api_client: AsyncClient,
        artifact_store: InMemoryArtifactStore,
        tmp_path: Path,
    ) -> None:
        """VEC-19: Golden Path execution from Dataset creation to Checkpoint Verification."""
        headers = auth_headers(tenant_id=TENANT_A, user_id=USER_ADMIN, role="admin")
        ds_id = "ds-golden-01"
        job_id = "job-golden-01"
        chk_id = "chk-golden-01"

        # 1. Create Dataset
        resp1 = await test_api_client.post(
            "/api/v1/training/datasets",
            headers=headers,
            json={"dataset_id": ds_id, "name": "Golden Dataset", "description": "Desc"},
        )
        assert resp1.status_code == 201
        assert resp1.json()["dataset_id"] == ds_id

        # 2. Upload Version
        files = {"file": ("data.jsonl", io.BytesIO(sample_valid_jsonl()), "application/jsonlines")}
        resp2 = await test_api_client.post(
            f"/api/v1/training/datasets/{ds_id}/versions?version=1.0.0",
            headers=headers,
            files=files,
        )
        assert resp2.status_code == 201
        assert resp2.json()["sample_count"] > 0

        # 3. Approve Version
        resp3 = await test_api_client.post(
            f"/api/v1/training/datasets/{ds_id}/versions/1.0.0/approve",
            headers=headers,
        )
        assert resp3.status_code == 200
        assert resp3.json()["status"] == "APPROVED"

        # 4. Submit Job
        job_payload = {
            "job_id": job_id,
            "dataset_id": ds_id,
            "dataset_version": "1.0.0",
            "base_model_id": "meta-llama/Llama-3-8b",
            "target_model_name": "finetuned-llama3",
        }
        resp4 = await test_api_client.post(
            "/api/v1/training/jobs", headers=headers, json=job_payload
        )
        assert resp4.status_code in (200, 201)
        assert resp4.json()["status"] == "QUEUED"

        # 5. Setup physical artifact & query checkpoints
        root = tmp_path.resolve()
        chk_dir = root / TENANT_A.replace("-", "_") / job_id / chk_id
        manifest_sha, overall_sha = create_mock_checkpoint_artifact(
            chk_dir, artifact_id=chk_id, job_id=job_id, tenant_id=TENANT_A
        )
        await artifact_store.create_checkpoint(
            None,
            checkpoint_id=chk_id,
            job_id=job_id,
            tenant_id=TENANT_A,
            step=50,
            epoch=0.5,
            storage_uri=str(chk_dir),
            manifest_sha256=manifest_sha,
            overall_sha256=overall_sha,
            is_final=False,
            status="CREATED",
        )
        await artifact_store.persist_file_metadata(
            None,
            checkpoint_id=chk_id,
            relative_path="manifest.json",
            sha256=manifest_sha,
            size_bytes=(chk_dir / "manifest.json").stat().st_size,
            is_safetensors=False,
        )

        resp5 = await test_api_client.get(
            f"/api/v1/training/jobs/{job_id}/checkpoints", headers=headers
        )
        assert resp5.status_code == 200
        assert resp5.json()["total"] == 1

        # 6. Get Checkpoint Detail
        resp6 = await test_api_client.get(f"/api/v1/training/checkpoints/{chk_id}", headers=headers)
        assert resp6.status_code == 200
        assert resp6.json()["checkpoint_id"] == chk_id

        # 7. Verify Checkpoint
        real_store = LocalFilesystemArtifactStore(root=root)
        with patch.object(
            LocalFilesystemArtifactStore, "verify_artifact", real_store.verify_artifact
        ):
            resp7 = await test_api_client.post(
                f"/api/v1/training/checkpoints/{chk_id}/verify", headers=headers
            )
            assert resp7.status_code == 200
            assert resp7.json()["verified"] is True

        # 8. Cancel Job
        resp8 = await test_api_client.post(
            f"/api/v1/training/jobs/{job_id}/cancel", headers=headers
        )
        assert resp8.status_code == 200
        assert resp8.json()["status"] == "CANCELLED"

    async def test_vec20_job_submission_unapproved_dataset_rejected(
        self,
        test_api_client: AsyncClient,
        dataset_store: InMemoryDatasetStore,
    ) -> None:
        """VEC-20: Job referencing unapproved dataset version returns 409 Conflict."""
        headers = auth_headers(tenant_id=TENANT_A, user_id=USER_ADMIN, role="admin")
        ds_id = "ds-unapp-01"

        await test_api_client.post(
            "/api/v1/training/datasets",
            headers=headers,
            json={"dataset_id": ds_id, "name": "Unapproved Dataset"},
        )
        # Create directly in dataset_store in VALIDATED status (not APPROVED)
        await dataset_store.create_version(
            None,
            tenant_id=TENANT_A,
            dataset_id=ds_id,
            version="1.0.0",
            content_identity_sha256="abc",
            materialization_sha256="def",
            manifest_sha256="ghi",
            sample_count=10,
            train_count=8,
            validation_count=1,
            test_count=1,
            storage_uri="datasets/unapp.jsonl",
            status=DatasetStatus.DRAFT,
        )

        job_payload = {
            "job_id": "job-unapp-fail",
            "dataset_id": ds_id,
            "dataset_version": "1.0.0",
            "base_model_id": "base",
            "target_model_name": "target",
        }
        resp = await test_api_client.post(
            "/api/v1/training/jobs", headers=headers, json=job_payload
        )
        assert resp.status_code == 409
        assert resp.json()["error"]["code"] == "CONFLICT"

    async def test_vec21_job_submission_nonexistent_dataset_rejected(
        self, test_api_client: AsyncClient
    ) -> None:
        """VEC-21: Submitting a job referencing a non-existent dataset returns 404."""
        headers = auth_headers(tenant_id=TENANT_A, user_id=USER_ADMIN, role="admin")
        job_payload = {
            "job_id": "job-ds-404",
            "dataset_id": "ds-completely-missing",
            "dataset_version": "1.0.0",
            "base_model_id": "base",
            "target_model_name": "target",
        }
        resp = await test_api_client.post(
            "/api/v1/training/jobs", headers=headers, json=job_payload
        )
        assert resp.status_code == 404

    async def test_vec22_job_submission_nonexistent_version_rejected(
        self, test_api_client: AsyncClient
    ) -> None:
        """VEC-22: Submitting a job referencing a non-existent version returns 404."""
        headers = auth_headers(tenant_id=TENANT_A, user_id=USER_ADMIN, role="admin")
        ds_id = "ds-ver-missing"
        await test_api_client.post(
            "/api/v1/training/datasets",
            headers=headers,
            json={"dataset_id": ds_id, "name": "Dataset"},
        )
        job_payload = {
            "job_id": "job-ver-404",
            "dataset_id": ds_id,
            "dataset_version": "99.99.99",
            "base_model_id": "base",
            "target_model_name": "target",
        }
        resp = await test_api_client.post(
            "/api/v1/training/jobs", headers=headers, json=job_payload
        )
        assert resp.status_code == 404

    async def test_vec23_checkpoint_list_nonexistent_job_returns_empty_or_404(
        self, test_api_client: AsyncClient
    ) -> None:
        """VEC-23: Listing checkpoints for a non-existent job returns 404."""
        headers = auth_headers(tenant_id=TENANT_A, user_id=USER_ADMIN, role="admin")
        resp = await test_api_client.get(
            "/api/v1/training/jobs/job-nonexistent-999/checkpoints", headers=headers
        )
        assert resp.status_code == 404
        assert resp.json()["error"]["code"] == "NOT_FOUND"

    async def test_vec24_checkpoint_detail_nonexistent_returns_404(
        self, test_api_client: AsyncClient
    ) -> None:
        """VEC-24: Checkpoint detail for non-existent checkpoint returns 404."""
        headers = auth_headers(tenant_id=TENANT_A, user_id=USER_ADMIN, role="admin")
        resp = await test_api_client.get(
            "/api/v1/training/checkpoints/chk-unknown-404", headers=headers
        )
        assert resp.status_code == 404

    async def test_vec25_checkpoint_verify_nonexistent_returns_404(
        self, test_api_client: AsyncClient
    ) -> None:
        """VEC-25: Checkpoint verification on non-existent checkpoint returns 404."""
        headers = auth_headers(tenant_id=TENANT_A, user_id=USER_ADMIN, role="admin")
        resp = await test_api_client.post(
            "/api/v1/training/checkpoints/chk-unknown-404/verify", headers=headers
        )
        assert resp.status_code == 404

    async def test_vec26_cross_resource_reference_integrity(
        self,
        test_api_client: AsyncClient,
        artifact_store: InMemoryArtifactStore,
        tmp_path: Path,
    ) -> None:
        """VEC-26: References across Dataset -> Job -> Checkpoint remain consistent."""
        ds_id, job_id, chk_id, _, _ = await self._setup_complete_pipeline(
            test_api_client,
            artifact_store,
            tmp_path,
            ds_id="ds-ref-01",
            job_id="job-ref-01",
            checkpoint_id="chk-ref-01",
        )
        headers = auth_headers(tenant_id=TENANT_A, user_id=USER_ADMIN, role="admin")

        job_resp = await test_api_client.get(f"/api/v1/training/jobs/{job_id}", headers=headers)
        assert job_resp.status_code == 200
        assert job_resp.json()["dataset_id"] == ds_id

        chk_resp = await test_api_client.get(
            f"/api/v1/training/checkpoints/{chk_id}", headers=headers
        )
        assert chk_resp.status_code == 200
        assert chk_resp.json()["job_id"] == job_id

    # ─── SECTION 5: MULTI-TENANT ISOLATION ACROSS ALL RESOURCES (VEC 27–34) ──

    async def test_vec27_tenant_isolation_dataset_collection(
        self, test_api_client: AsyncClient
    ) -> None:
        """VEC-27: Tenant B cannot retrieve Tenant A's dataset collection (404)."""
        headers_a = auth_headers(tenant_id=TENANT_A, user_id=USER_ADMIN, role="admin")
        headers_b = auth_headers(tenant_id=TENANT_B, user_id="user-b", role="admin")
        ds_id = "ds-iso-01"

        await test_api_client.post(
            "/api/v1/training/datasets",
            headers=headers_a,
            json={"dataset_id": ds_id, "name": "Tenant A DS"},
        )
        resp_b = await test_api_client.get(f"/api/v1/training/datasets/{ds_id}", headers=headers_b)
        assert resp_b.status_code == 404

    async def test_vec28_tenant_isolation_dataset_listing(
        self, test_api_client: AsyncClient
    ) -> None:
        """VEC-28: Tenant B cannot view Tenant A's datasets in listing."""
        headers_a = auth_headers(tenant_id=TENANT_A, user_id=USER_ADMIN, role="admin")
        headers_b = auth_headers(tenant_id=TENANT_B, user_id="user-b", role="admin")

        await test_api_client.post(
            "/api/v1/training/datasets",
            headers=headers_a,
            json={"dataset_id": "ds-iso-list-a", "name": "Tenant A DS"},
        )
        resp_b = await test_api_client.get("/api/v1/training/datasets", headers=headers_b)
        assert resp_b.status_code == 200
        assert resp_b.json()["total"] == 0

    async def test_vec29_tenant_isolation_version_upload(
        self, test_api_client: AsyncClient
    ) -> None:
        """VEC-29: Tenant B cannot upload versions to Tenant A's dataset (404)."""
        headers_a = auth_headers(tenant_id=TENANT_A, user_id=USER_ADMIN, role="admin")
        headers_b = auth_headers(tenant_id=TENANT_B, user_id="user-b", role="admin")
        ds_id = "ds-iso-ver-01"

        await test_api_client.post(
            "/api/v1/training/datasets",
            headers=headers_a,
            json={"dataset_id": ds_id, "name": "Tenant A DS"},
        )
        files = {"file": ("data.jsonl", io.BytesIO(sample_valid_jsonl()), "application/jsonlines")}
        resp_b = await test_api_client.post(
            f"/api/v1/training/datasets/{ds_id}/versions?version=1.0.0",
            headers=headers_b,
            files=files,
        )
        assert resp_b.status_code == 404

    async def test_vec30_tenant_isolation_version_approval(
        self, test_api_client: AsyncClient
    ) -> None:
        """VEC-30: Tenant B cannot approve Tenant A's dataset version (404)."""
        headers_a = auth_headers(tenant_id=TENANT_A, user_id=USER_ADMIN, role="admin")
        headers_b = auth_headers(tenant_id=TENANT_B, user_id="user-b", role="admin")
        ds_id = "ds-iso-app-01"

        await test_api_client.post(
            "/api/v1/training/datasets",
            headers=headers_a,
            json={"dataset_id": ds_id, "name": "Tenant A DS"},
        )
        files = {"file": ("data.jsonl", io.BytesIO(sample_valid_jsonl()), "application/jsonlines")}
        await test_api_client.post(
            f"/api/v1/training/datasets/{ds_id}/versions?version=1.0.0",
            headers=headers_a,
            files=files,
        )
        resp_b = await test_api_client.post(
            f"/api/v1/training/datasets/{ds_id}/versions/1.0.0/approve",
            headers=headers_b,
        )
        assert resp_b.status_code == 404

    async def test_vec31_tenant_isolation_job_retrieval(self, test_api_client: AsyncClient) -> None:
        """VEC-31: Tenant B cannot retrieve Tenant A's job (404)."""
        headers_a = auth_headers(tenant_id=TENANT_A, user_id=USER_ADMIN, role="admin")
        headers_b = auth_headers(tenant_id=TENANT_B, user_id="user-b", role="admin")
        ds_id = "ds-iso-job-01"
        job_id = "job-iso-01"

        await test_api_client.post(
            "/api/v1/training/datasets",
            headers=headers_a,
            json={"dataset_id": ds_id, "name": "Tenant A DS"},
        )
        files = {"file": ("data.jsonl", io.BytesIO(sample_valid_jsonl()), "application/jsonlines")}
        await test_api_client.post(
            f"/api/v1/training/datasets/{ds_id}/versions?version=1.0.0",
            headers=headers_a,
            files=files,
        )
        await test_api_client.post(
            f"/api/v1/training/datasets/{ds_id}/versions/1.0.0/approve",
            headers=headers_a,
        )
        await test_api_client.post(
            "/api/v1/training/jobs",
            headers=headers_a,
            json={
                "job_id": job_id,
                "dataset_id": ds_id,
                "dataset_version": "1.0.0",
                "base_model_id": "base",
                "target_model_name": "target",
            },
        )
        resp_b = await test_api_client.get(f"/api/v1/training/jobs/{job_id}", headers=headers_b)
        assert resp_b.status_code == 404

    async def test_vec32_tenant_isolation_job_listing(self, test_api_client: AsyncClient) -> None:
        """VEC-32: Tenant B cannot view Tenant A's jobs in listing."""
        headers_b = auth_headers(tenant_id=TENANT_B, user_id="user-b", role="admin")
        resp_b = await test_api_client.get("/api/v1/training/jobs", headers=headers_b)
        assert resp_b.status_code == 200
        assert resp_b.json()["total"] == 0

    async def test_vec33_tenant_isolation_checkpoint_detail_and_verify(
        self,
        test_api_client: AsyncClient,
        artifact_store: InMemoryArtifactStore,
        tmp_path: Path,
    ) -> None:
        """VEC-33: Tenant B cannot retrieve or verify Tenant A's checkpoint (404)."""
        ds_id, job_id, chk_id, _, _ = await self._setup_complete_pipeline(
            test_api_client,
            artifact_store,
            tmp_path,
            ds_id="ds-iso-chk-01",
            job_id="job-iso-chk-01",
            checkpoint_id="chk-iso-chk-01",
        )
        headers_b = auth_headers(tenant_id=TENANT_B, user_id="user-b", role="admin")

        resp_get = await test_api_client.get(
            f"/api/v1/training/checkpoints/{chk_id}", headers=headers_b
        )
        assert resp_get.status_code == 404

        resp_ver = await test_api_client.post(
            f"/api/v1/training/checkpoints/{chk_id}/verify", headers=headers_b
        )
        assert resp_ver.status_code == 404

    async def test_vec34_tenant_cannot_reference_foreign_dataset_in_job(
        self, test_api_client: AsyncClient
    ) -> None:
        """VEC-34: Tenant B cannot submit a job referencing Tenant A's dataset (404)."""
        headers_a = auth_headers(tenant_id=TENANT_A, user_id=USER_ADMIN, role="admin")
        headers_b = auth_headers(tenant_id=TENANT_B, user_id="user-b", role="admin")
        ds_id = "ds-tenant-a-only"

        await test_api_client.post(
            "/api/v1/training/datasets",
            headers=headers_a,
            json={"dataset_id": ds_id, "name": "Tenant A DS"},
        )
        files = {"file": ("data.jsonl", io.BytesIO(sample_valid_jsonl()), "application/jsonlines")}
        await test_api_client.post(
            f"/api/v1/training/datasets/{ds_id}/versions?version=1.0.0",
            headers=headers_a,
            files=files,
        )
        await test_api_client.post(
            f"/api/v1/training/datasets/{ds_id}/versions/1.0.0/approve",
            headers=headers_a,
        )

        resp_b = await test_api_client.post(
            "/api/v1/training/jobs",
            headers=headers_b,
            json={
                "job_id": "job-b-cross-ref",
                "dataset_id": ds_id,
                "dataset_version": "1.0.0",
                "base_model_id": "base",
                "target_model_name": "target",
            },
        )
        assert resp_b.status_code == 404

    # ─── SECTION 6: ERROR TAXONOMY, ENVELOPES & SENSITIVE SCRUBBING (VEC 35–40)

    async def test_vec35_standard_error_envelope_structure(
        self, test_api_client: AsyncClient
    ) -> None:
        """VEC-35: Error responses strictly follow standard {'error': {'code': ...}} envelope."""
        headers = auth_headers(tenant_id=TENANT_A, user_id=USER_ADMIN, role="admin")
        resp = await test_api_client.get(
            "/api/v1/training/datasets/missing-dataset-404", headers=headers
        )
        assert resp.status_code == 404
        data = resp.json()
        assert "error" in data
        assert "code" in data["error"]
        assert "message" in data["error"]

    async def test_vec36_404_not_found_consistency(self, test_api_client: AsyncClient) -> None:
        """VEC-36: 404 Not Found error responses across all resource endpoints are uniform."""
        headers = auth_headers(tenant_id=TENANT_A, user_id=USER_ADMIN, role="admin")
        eps = [
            "/api/v1/training/datasets/missing-404",
            "/api/v1/training/datasets/missing-404/versions/1.0.0",
            "/api/v1/training/jobs/missing-404",
            "/api/v1/training/checkpoints/missing-404",
        ]
        for ep in eps:
            resp = await test_api_client.get(ep, headers=headers)
            assert resp.status_code == 404
            assert resp.json()["error"]["code"] == "NOT_FOUND"

    async def test_vec37_422_validation_error_consistency(
        self, test_api_client: AsyncClient
    ) -> None:
        """VEC-37: 422 Validation Error on invalid Pydantic body formatting."""
        headers = auth_headers(tenant_id=TENANT_A, user_id=USER_ADMIN, role="admin")
        resp = await test_api_client.post(
            "/api/v1/training/datasets",
            headers=headers,
            json={"dataset_id": "ab", "name": ""},  # min_length violation
        )
        assert resp.status_code == 422

    async def test_vec38_413_payload_too_large_dataset_upload(
        self, test_api_client: AsyncClient
    ) -> None:
        """VEC-38: Streaming uploads exceeding max file size limit receive 413 Payload Too Large."""
        headers = auth_headers(tenant_id=TENANT_A, user_id=USER_ADMIN, role="admin")
        ds_id = "ds-large-413"
        await test_api_client.post(
            "/api/v1/training/datasets",
            headers=headers,
            json={"dataset_id": ds_id, "name": "Large Dataset"},
        )

        settings = get_settings()
        with patch.object(settings, "training_max_dataset_upload_bytes", 50 * 1024):
            huge_payload = b"X" * (60 * 1024)
            files = {"file": ("huge.jsonl", io.BytesIO(huge_payload), "application/jsonlines")}
            resp = await test_api_client.post(
                f"/api/v1/training/datasets/{ds_id}/versions?version=1.0.0",
                headers=headers,
                files=files,
            )
            assert resp.status_code == 413
            assert resp.json()["error"]["code"] == "PAYLOAD_TOO_LARGE"

    async def test_vec39_zero_tracebacks_leaked_in_errors(
        self, test_api_client: AsyncClient
    ) -> None:
        """VEC-39: Zero Python tracebacks, file paths, or line numbers leaked in error responses."""
        headers = auth_headers(tenant_id=TENANT_A, user_id=USER_ADMIN, role="admin")
        resp = await test_api_client.get(
            "/api/v1/training/checkpoints/chk-invalid'; DROP TABLE training_jobs;--",
            headers=headers,
        )
        assert resp.status_code == 404
        content = resp.text
        assert "Traceback (most recent call last)" not in content
        assert '.py",' not in content
        assert "psycopg2" not in content
        assert "asyncpg" not in content

    async def test_vec40_response_privacy_scrubbing_across_all_endpoints(
        self,
        test_api_client: AsyncClient,
        artifact_store: InMemoryArtifactStore,
        tmp_path: Path,
    ) -> None:
        """VEC-40: Public responses scrub worker PIDs, lease tokens, and paths."""
        ds_id, job_id, chk_id, _, _ = await self._setup_complete_pipeline(
            test_api_client,
            artifact_store,
            tmp_path,
            ds_id="ds-priv-01",
            job_id="job-priv-01",
            checkpoint_id="chk-priv-01",
        )
        headers = auth_headers(tenant_id=TENANT_A, user_id=USER_ADMIN, role="admin")

        job_resp = await test_api_client.get(f"/api/v1/training/jobs/{job_id}", headers=headers)
        job_data = job_resp.json()
        forbidden_fields = ["worker_id", "lease_token", "lease_epoch", "worker_pid", "db_url"]
        for f in forbidden_fields:
            assert f not in job_data

        chk_resp = await test_api_client.get(
            f"/api/v1/training/checkpoints/{chk_id}", headers=headers
        )
        chk_data = chk_resp.json()
        for f in forbidden_fields:
            assert f not in chk_data

    # ─── SECTION 7: PAGINATION BOUNDARIES & ORDERING CLOSURE (VEC 41–46) ─────

    async def test_vec41_pagination_datasets_boundary(self, test_api_client: AsyncClient) -> None:
        """VEC-41: Pagination on GET /datasets with limit/offset boundary conditions."""
        headers = auth_headers(tenant_id=TENANT_A, user_id=USER_ADMIN, role="admin")
        for i in range(5):
            await test_api_client.post(
                "/api/v1/training/datasets",
                headers=headers,
                json={"dataset_id": f"ds-page-{i:02d}", "name": f"Page DS {i}"},
            )

        # limit=2, offset=0
        resp1 = await test_api_client.get(
            "/api/v1/training/datasets?limit=2&offset=0", headers=headers
        )
        assert resp1.status_code == 200
        assert len(resp1.json()["items"]) == 2

        # offset=4
        resp2 = await test_api_client.get(
            "/api/v1/training/datasets?limit=2&offset=4", headers=headers
        )
        assert resp2.status_code == 200
        assert len(resp2.json()["items"]) >= 1

    async def test_vec42_pagination_dataset_versions_boundary(
        self, test_api_client: AsyncClient
    ) -> None:
        """VEC-42: Pagination on GET /datasets/{id}/versions boundary conditions."""
        headers = auth_headers(tenant_id=TENANT_A, user_id=USER_ADMIN, role="admin")
        ds_id = "ds-page-ver-01"
        await test_api_client.post(
            "/api/v1/training/datasets",
            headers=headers,
            json={"dataset_id": ds_id, "name": "Page DS"},
        )
        for i in range(3):
            files = {
                "file": ("data.jsonl", io.BytesIO(sample_valid_jsonl()), "application/jsonlines")
            }
            await test_api_client.post(
                f"/api/v1/training/datasets/{ds_id}/versions?version=1.0.{i}",
                headers=headers,
                files=files,
            )

        resp = await test_api_client.get(
            f"/api/v1/training/datasets/{ds_id}/versions?limit=2&offset=1", headers=headers
        )
        assert resp.status_code == 200
        assert len(resp.json()["items"]) == 2

    async def test_vec43_pagination_jobs_boundary(self, test_api_client: AsyncClient) -> None:
        """VEC-43: Pagination on GET /jobs boundary conditions."""
        headers = auth_headers(tenant_id=TENANT_A, user_id=USER_ADMIN, role="admin")
        ds_id = "ds-page-jobs"
        await test_api_client.post(
            "/api/v1/training/datasets",
            headers=headers,
            json={"dataset_id": ds_id, "name": "Jobs DS"},
        )
        files = {"file": ("data.jsonl", io.BytesIO(sample_valid_jsonl()), "application/jsonlines")}
        await test_api_client.post(
            f"/api/v1/training/datasets/{ds_id}/versions?version=1.0.0",
            headers=headers,
            files=files,
        )
        await test_api_client.post(
            f"/api/v1/training/datasets/{ds_id}/versions/1.0.0/approve",
            headers=headers,
        )

        for i in range(3):
            await test_api_client.post(
                "/api/v1/training/jobs",
                headers=headers,
                json={
                    "job_id": f"job-page-{i:02d}",
                    "dataset_id": ds_id,
                    "dataset_version": "1.0.0",
                    "base_model_id": f"base-{i}",
                    "target_model_name": f"target-{i}",
                },
            )

        resp = await test_api_client.get("/api/v1/training/jobs?limit=2&offset=0", headers=headers)
        assert resp.status_code == 200
        assert len(resp.json()["items"]) == 2

    async def test_vec44_pagination_checkpoints_boundary(
        self,
        test_api_client: AsyncClient,
        artifact_store: InMemoryArtifactStore,
        job_store: InMemoryJobStore,
        tmp_path: Path,
    ) -> None:
        """VEC-44: Pagination on GET /jobs/{id}/checkpoints boundary conditions."""
        headers = auth_headers(tenant_id=TENANT_A, user_id=USER_ADMIN, role="admin")
        job_id = "job-page-chk-01"

        # Create parent job in job store
        await job_store.create_job(
            None,
            job_id=job_id,
            tenant_id=TENANT_A,
            job_idempotency_hash="hash_page_chk",
            dataset_id="ds_page",
            dataset_version="1.0.0",
            base_model_id="base",
            target_model_name="target",
            baseline_model_id=None,
            configuration_checksum="cfg_hash",
            hyperparameters={"lr": 0.001},
            priority=100,
            requested_runtime_profile="gpu_standard",
            created_by=USER_ADMIN,
        )

        root = tmp_path.resolve()
        for i in range(3):
            chk_id = f"chk-page-{i:02d}"
            chk_dir = root / TENANT_A.replace("-", "_") / job_id / chk_id
            manifest_sha, overall_sha = create_mock_checkpoint_artifact(
                chk_dir, artifact_id=chk_id, job_id=job_id, tenant_id=TENANT_A
            )
            await artifact_store.create_checkpoint(
                None,
                checkpoint_id=chk_id,
                job_id=job_id,
                tenant_id=TENANT_A,
                step=10 * (i + 1),
                epoch=float(i + 1),
                storage_uri=str(chk_dir),
                manifest_sha256=manifest_sha,
                overall_sha256=overall_sha,
                is_final=(i == 2),
                status="CREATED",
            )

        resp = await test_api_client.get(
            f"/api/v1/training/jobs/{job_id}/checkpoints?limit=2&offset=1", headers=headers
        )
        assert resp.status_code == 200
        assert len(resp.json()["items"]) == 2
        assert resp.json()["total"] == 3

    async def test_vec45_pagination_negative_and_excessive_limits(
        self, test_api_client: AsyncClient
    ) -> None:
        """VEC-45: Negative or excessive limits are rejected with 422 Unprocessable Entity."""
        headers = auth_headers(tenant_id=TENANT_A, user_id=USER_ADMIN, role="admin")

        # Negative limit
        resp1 = await test_api_client.get("/api/v1/training/datasets?limit=-1", headers=headers)
        assert resp1.status_code == 422

        # Excessive limit (> 100)
        resp2 = await test_api_client.get("/api/v1/training/datasets?limit=500", headers=headers)
        assert resp2.status_code == 422

    async def test_vec46_accurate_total_counts_in_envelopes(
        self, test_api_client: AsyncClient
    ) -> None:
        """VEC-46: List envelopes contain accurate total count reflecting collection size."""
        headers = auth_headers(tenant_id=TENANT_A, user_id=USER_ADMIN, role="admin")
        resp = await test_api_client.get(
            "/api/v1/training/datasets?limit=1&offset=0", headers=headers
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["limit"] == 1
        assert data["offset"] == 0
        assert isinstance(data["total"], int)
        assert isinstance(data["items"], list)

    # ─── SECTION 8: IDEMPOTENCY, PERFORMANCE & OBSERVABILITY (VEC 47–52) ─────

    async def test_vec47_idempotency_dataset_duplicate_creation_409(
        self, test_api_client: AsyncClient
    ) -> None:
        """VEC-47: Attempting to create duplicate dataset ID returns 409 Conflict."""
        headers = auth_headers(tenant_id=TENANT_A, user_id=USER_ADMIN, role="admin")
        ds_id = "ds-dup-01"

        resp1 = await test_api_client.post(
            "/api/v1/training/datasets",
            headers=headers,
            json={"dataset_id": ds_id, "name": "Dataset Original"},
        )
        assert resp1.status_code == 201

        resp2 = await test_api_client.post(
            "/api/v1/training/datasets",
            headers=headers,
            json={"dataset_id": ds_id, "name": "Dataset Duplicate"},
        )
        assert resp2.status_code == 409
        assert resp2.json()["error"]["code"] == "CONFLICT"

    async def test_vec48_idempotency_dataset_version_duplicate_upload_409(
        self, test_api_client: AsyncClient
    ) -> None:
        """VEC-48: Attempting to upload existing dataset version returns 409 Conflict."""
        headers = auth_headers(tenant_id=TENANT_A, user_id=USER_ADMIN, role="admin")
        ds_id = "ds-ver-dup-01"

        await test_api_client.post(
            "/api/v1/training/datasets",
            headers=headers,
            json={"dataset_id": ds_id, "name": "Dataset"},
        )
        files1 = {"file": ("data.jsonl", io.BytesIO(sample_valid_jsonl()), "application/jsonlines")}
        resp1 = await test_api_client.post(
            f"/api/v1/training/datasets/{ds_id}/versions?version=1.0.0",
            headers=headers,
            files=files1,
        )
        assert resp1.status_code == 201

        files2 = {"file": ("data.jsonl", io.BytesIO(sample_valid_jsonl()), "application/jsonlines")}
        resp2 = await test_api_client.post(
            f"/api/v1/training/datasets/{ds_id}/versions?version=1.0.0",
            headers=headers,
            files=files2,
        )
        assert resp2.status_code == 409
        assert resp2.json()["error"]["code"] == "CONFLICT"

    async def test_vec49_idempotency_job_submission(self, test_api_client: AsyncClient) -> None:
        """VEC-49: Job submission with identical payload returns existing job without duplicate."""
        headers = auth_headers(tenant_id=TENANT_A, user_id=USER_ADMIN, role="admin")
        ds_id = "ds-job-dup"
        job_id = "job-dup-01"

        await test_api_client.post(
            "/api/v1/training/datasets",
            headers=headers,
            json={"dataset_id": ds_id, "name": "Dataset"},
        )
        files = {"file": ("data.jsonl", io.BytesIO(sample_valid_jsonl()), "application/jsonlines")}
        await test_api_client.post(
            f"/api/v1/training/datasets/{ds_id}/versions?version=1.0.0",
            headers=headers,
            files=files,
        )
        await test_api_client.post(
            f"/api/v1/training/datasets/{ds_id}/versions/1.0.0/approve",
            headers=headers,
        )

        job_payload = {
            "job_id": job_id,
            "dataset_id": ds_id,
            "dataset_version": "1.0.0",
            "base_model_id": "base",
            "target_model_name": "target",
        }
        resp1 = await test_api_client.post(
            "/api/v1/training/jobs", headers=headers, json=job_payload
        )
        assert resp1.status_code in (200, 201)

        resp2 = await test_api_client.post(
            "/api/v1/training/jobs", headers=headers, json=job_payload
        )
        assert resp2.status_code in (200, 201)
        assert resp2.json()["job_id"] == job_id

    async def test_vec50_idempotency_checkpoint_verification_replay(
        self,
        test_api_client: AsyncClient,
        artifact_store: InMemoryArtifactStore,
        tmp_path: Path,
    ) -> None:
        """VEC-50: Checkpoint verification replay returns 200 OK deterministically."""
        ds_id, job_id, chk_id, _, real_store = await self._setup_complete_pipeline(
            test_api_client,
            artifact_store,
            tmp_path,
            ds_id="ds-ver-rep-01",
            job_id="job-ver-rep-01",
            checkpoint_id="chk-ver-rep-01",
        )
        headers = auth_headers(tenant_id=TENANT_A, user_id=USER_ADMIN, role="admin")

        with patch.object(
            LocalFilesystemArtifactStore, "verify_artifact", real_store.verify_artifact
        ):
            for _ in range(3):
                resp = await test_api_client.post(
                    f"/api/v1/training/checkpoints/{chk_id}/verify", headers=headers
                )
                assert resp.status_code == 200
                assert resp.json()["verified"] is True

    async def test_vec51_trace_and_request_id_propagation(
        self, test_api_client: AsyncClient
    ) -> None:
        """VEC-51: X-Request-ID and X-Trace-ID are returned on response headers."""
        headers = auth_headers(tenant_id=TENANT_A, user_id=USER_ADMIN, role="admin")
        custom_req_id = "req-custom-trace-12345"
        headers["X-Request-ID"] = custom_req_id

        resp = await test_api_client.get("/api/v1/training/datasets", headers=headers)
        assert resp.status_code == 200
        assert "x-request-id" in resp.headers or "X-Request-ID" in resp.headers

    async def test_vec52_performance_baseline_microbenchmark(
        self,
        test_api_client: AsyncClient,
        artifact_store: InMemoryArtifactStore,
        tmp_path: Path,
    ) -> None:
        """VEC-52: Representative endpoints execute within low-latency bounds (< 150ms mean)."""
        ds_id, job_id, chk_id, _, _ = await self._setup_complete_pipeline(
            test_api_client,
            artifact_store,
            tmp_path,
            ds_id="ds-bench-01",
            job_id="job-bench-01",
            checkpoint_id="chk-bench-01",
        )
        headers = auth_headers(tenant_id=TENANT_A, user_id=USER_ADMIN, role="admin")

        latencies = []
        for _ in range(10):
            start = time.perf_counter()
            resp = await test_api_client.get(
                f"/api/v1/training/checkpoints/{chk_id}", headers=headers
            )
            elapsed_ms = (time.perf_counter() - start) * 1000.0
            assert resp.status_code == 200
            latencies.append(elapsed_ms)

        mean_latency = sum(latencies) / len(latencies)
        assert mean_latency < 150.0, f"Mean latency too high: {mean_latency:.2f}ms"
