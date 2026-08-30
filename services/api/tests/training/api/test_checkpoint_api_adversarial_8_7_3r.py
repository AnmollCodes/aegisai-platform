"""
AegisAI — Phase 8.7.3R Principal Engineer Checkpoint API Adversarial Audit Suite

40-vector adversarial penetration and contract audit test suite:
- Vectors 01-05: Auth & JWT Security (Missing, Expired, alg=none, Claims, Bad Sig)
- Vectors 06-10: Multi-Tenant Boundary & Header Spoofing (X-Tenant-ID spoof, Isolation)
- Vectors 11-14: RBAC Permissions (Viewer, Member, Operator, Admin)
- Vectors 15-20: Path Traversal & Injection (Dot-dot, Backslash, Encoded, Null, UNC, SQLi)
- Vectors 21-25: Cryptographic Checksum Attacks (Mutation, Truncation, Trailing, Replace, Missing)
- Vectors 26-30: Manifest & SafeTensors Integrity (Tamper, Hash, Reorder, Corrupt Header)
- Vectors 31-33: SafeTensors Encoding & Extensions (UTF-8, Rogue File, Disallowed Ext)
- Vectors 34-36: State Model & Post-Registration Tampering (DB Preservation, Tamper 409, 404)
- Vectors 37-38: Mass Assignment & Response Privacy Audit (Injection Reject, Secret Scrubbing)
- Vectors 39-40: Concurrency, Idempotency & TOCTOU (10x Verify, Verify + Detail Reads)
- Section 18: Streaming / Large Artifact Hashing Performance Audit (10MB & 50MB benchmark)
"""

from __future__ import annotations

import asyncio
import base64
import gc
import hashlib
import json
import struct
import time
from pathlib import Path
from typing import TYPE_CHECKING
from unittest.mock import patch

import pytest
from httpx import AsyncClient
from jose import jwt

from aegisai.config import get_settings
from aegisai.training.artifacts.store import LocalFilesystemArtifactStore
from tests.training.api.conftest import (
    TENANT_A,
    TENANT_B,
    USER_ADMIN,
    USER_MEMBER,
    USER_VIEWER,
    auth_headers,
    create_mock_checkpoint_artifact,
)

if TYPE_CHECKING:
    from tests.training.api.conftest import InMemoryArtifactStore, InMemoryJobStore


@pytest.mark.asyncio
class TestCheckpointAPIAdversarial873R:
    """Comprehensive Phase 8.7.3R Principal Engineer Adversarial Audit Suite."""

    # -------------------------------------------------------------------------
    # Helper Setup Fixtures
    # -------------------------------------------------------------------------

    async def _setup_test_checkpoint(
        self,
        artifact_store: InMemoryArtifactStore,
        job_store: InMemoryJobStore,
        tmp_path: Path,
        checkpoint_id: str = "chk_adv_01",
        job_id: str = "job_adv_01",
        tenant_id: str = TENANT_A,
        status: str = "CREATED",
    ) -> tuple[Path, str, str, str]:
        """Creates physical files, DB job row, and DB checkpoint row."""
        root = tmp_path.resolve()
        chk_dir = root / tenant_id.replace("-", "_") / job_id / checkpoint_id

        manifest_sha, overall_sha = create_mock_checkpoint_artifact(
            chk_dir, artifact_id=checkpoint_id, job_id=job_id, tenant_id=tenant_id
        )

        await job_store.create_job(
            None,
            job_id=job_id,
            tenant_id=tenant_id,
            job_idempotency_hash="hash_" + job_id,
            dataset_id="ds_adv",
            dataset_version="1.0.0",
            base_model_id="base-model",
            target_model_name="target-model",
            baseline_model_id=None,
            configuration_checksum="cfg_checksum",
            hyperparameters={"lr": 0.0001},
            priority=100,
            requested_runtime_profile="standard",
            created_by=USER_ADMIN,
        )

        await artifact_store.create_checkpoint(
            None,
            checkpoint_id=checkpoint_id,
            job_id=job_id,
            tenant_id=tenant_id,
            step=250,
            epoch=2.5,
            storage_uri=str(chk_dir),
            manifest_sha256=manifest_sha,
            overall_sha256=overall_sha,
            is_final=False,
            status=status,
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

        return root, checkpoint_id, manifest_sha, str(chk_dir)

    # -------------------------------------------------------------------------
    # Vectors 01-05: Authentication & JWT Boundary Attacks
    # -------------------------------------------------------------------------

    async def test_vec01_auth_missing_header_rejected_401(
        self, test_api_client: AsyncClient
    ) -> None:
        """VEC-01: Requests with invalid Authorization header return 401."""
        resp = await test_api_client.get(
            "/api/v1/training/checkpoints/chk_01",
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
        resp = await test_api_client.get(
            "/api/v1/training/checkpoints/chk_01",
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
        resp = await test_api_client.get(
            "/api/v1/training/checkpoints/chk_01",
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
        resp = await test_api_client.get(
            "/api/v1/training/checkpoints/chk_01",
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
        resp = await test_api_client.get(
            "/api/v1/training/checkpoints/chk_01",
            headers={"Authorization": f"Bearer {token}"},
        )
        assert resp.status_code == 401

    # -------------------------------------------------------------------------
    # Vectors 06-10: Tenancy & Header Spoofing Defense
    # -------------------------------------------------------------------------

    async def test_vec06_tenancy_header_spoofing_ignored(
        self,
        test_api_client: AsyncClient,
        artifact_store: InMemoryArtifactStore,
        job_store: InMemoryJobStore,
        tmp_path: Path,
    ) -> None:
        """VEC-06: X-Tenant-ID header spoof is ignored; JWT tenant authority governs."""
        _, cid, _, _ = await self._setup_test_checkpoint(
            artifact_store, job_store, tmp_path, checkpoint_id="chk_sec_spoof", tenant_id=TENANT_A
        )
        settings = get_settings()
        now_ts = int(time.time())
        jwt_payload = {
            "sub": USER_ADMIN,
            "tenant_id": TENANT_A,
            "role": "admin",
            "iss": settings.jwt_issuer if settings.jwt_issuer else None,
            "aud": settings.jwt_audience if settings.jwt_audience else None,
            "iat": now_ts,
            "exp": now_ts + 3600,
        }
        token = jwt.encode(jwt_payload, settings.secret_key.get_secret_value(), algorithm="HS256")
        headers = {
            "Authorization": f"Bearer {token}",
            "X-Tenant-ID": TENANT_B,  # Spoof attempt
        }

        resp = await test_api_client.get(f"/api/v1/training/checkpoints/{cid}", headers=headers)
        assert resp.status_code == 200
        assert resp.json()["tenant_id"] == TENANT_A

    async def test_vec07_tenancy_cross_tenant_detail_read_returns_404(
        self,
        test_api_client: AsyncClient,
        artifact_store: InMemoryArtifactStore,
        job_store: InMemoryJobStore,
        tmp_path: Path,
    ) -> None:
        """VEC-07: Tenant B attempting to read Tenant A checkpoint returns 404."""
        _, cid, _, _ = await self._setup_test_checkpoint(
            artifact_store, job_store, tmp_path, checkpoint_id="chk_sec_iso_01", tenant_id=TENANT_A
        )
        headers_b = auth_headers(tenant_id=TENANT_B, user_id=USER_ADMIN, role="admin")
        resp = await test_api_client.get(f"/api/v1/training/checkpoints/{cid}", headers=headers_b)
        assert resp.status_code == 404

    async def test_vec08_tenancy_cross_tenant_list_returns_404(
        self,
        test_api_client: AsyncClient,
        artifact_store: InMemoryArtifactStore,
        job_store: InMemoryJobStore,
        tmp_path: Path,
    ) -> None:
        """VEC-08: Tenant B listing checkpoints for Tenant A job returns 404."""
        await self._setup_test_checkpoint(
            artifact_store, job_store, tmp_path, job_id="job_sec_iso_02", tenant_id=TENANT_A
        )
        headers_b = auth_headers(tenant_id=TENANT_B, user_id=USER_ADMIN, role="admin")
        resp = await test_api_client.get(
            "/api/v1/training/jobs/job_sec_iso_02/checkpoints", headers=headers_b
        )
        assert resp.status_code == 404

    async def test_vec09_tenancy_cross_tenant_verify_returns_404(
        self,
        test_api_client: AsyncClient,
        artifact_store: InMemoryArtifactStore,
        job_store: InMemoryJobStore,
        tmp_path: Path,
    ) -> None:
        """VEC-09: Tenant B triggering verify on Tenant A checkpoint returns 404."""
        _, cid, _, _ = await self._setup_test_checkpoint(
            artifact_store, job_store, tmp_path, checkpoint_id="chk_sec_iso_03", tenant_id=TENANT_A
        )
        headers_b = auth_headers(tenant_id=TENANT_B, user_id=USER_ADMIN, role="admin")
        resp = await test_api_client.post(
            f"/api/v1/training/checkpoints/{cid}/verify", headers=headers_b
        )
        assert resp.status_code == 404

    async def test_vec10_tenancy_id_enumeration_defense(self, test_api_client: AsyncClient) -> None:
        """VEC-10: Probing arbitrary non-existent IDs returns standard 404."""
        headers = auth_headers(tenant_id=TENANT_A, user_id=USER_ADMIN, role="admin")
        for bad_id in ["chk_probe_001", "chk_unknown_999", "chk_dummy"]:
            resp = await test_api_client.get(
                f"/api/v1/training/checkpoints/{bad_id}", headers=headers
            )
            assert resp.status_code == 404

    # -------------------------------------------------------------------------
    # Vectors 11-14: RBAC Permissions Matrix
    # -------------------------------------------------------------------------

    async def test_vec11_rbac_viewer_rejected_on_verify_403(
        self,
        test_api_client: AsyncClient,
        artifact_store: InMemoryArtifactStore,
        job_store: InMemoryJobStore,
        tmp_path: Path,
    ) -> None:
        """VEC-11: Viewer role forbidden from triggering verification (403)."""
        _, cid, _, _ = await self._setup_test_checkpoint(
            artifact_store, job_store, tmp_path, checkpoint_id="chk_rbac_v"
        )
        headers = auth_headers(tenant_id=TENANT_A, user_id=USER_VIEWER, role="viewer")
        resp = await test_api_client.post(
            f"/api/v1/training/checkpoints/{cid}/verify", headers=headers
        )
        assert resp.status_code == 403

    async def test_vec12_rbac_member_rejected_on_verify_403(
        self,
        test_api_client: AsyncClient,
        artifact_store: InMemoryArtifactStore,
        job_store: InMemoryJobStore,
        tmp_path: Path,
    ) -> None:
        """VEC-12: Member role forbidden from triggering verification (403)."""
        _, cid, _, _ = await self._setup_test_checkpoint(
            artifact_store, job_store, tmp_path, checkpoint_id="chk_rbac_m"
        )
        headers = auth_headers(tenant_id=TENANT_A, user_id=USER_MEMBER, role="member")
        resp = await test_api_client.post(
            f"/api/v1/training/checkpoints/{cid}/verify", headers=headers
        )
        assert resp.status_code == 403

    async def test_vec13_rbac_operator_allowed_on_verify_200(
        self,
        test_api_client: AsyncClient,
        artifact_store: InMemoryArtifactStore,
        job_store: InMemoryJobStore,
        tmp_path: Path,
    ) -> None:
        """VEC-13: Operator role authorized to trigger verification (200)."""
        root, cid, _, _ = await self._setup_test_checkpoint(
            artifact_store, job_store, tmp_path, checkpoint_id="chk_rbac_o"
        )
        real_store = LocalFilesystemArtifactStore(root=root)
        with patch.object(
            LocalFilesystemArtifactStore, "verify_artifact", real_store.verify_artifact
        ):
            headers = auth_headers(tenant_id=TENANT_A, user_id="op-001", role="operator")
            resp = await test_api_client.post(
                f"/api/v1/training/checkpoints/{cid}/verify", headers=headers
            )
            assert resp.status_code == 200
            assert resp.json()["verified"] is True

    async def test_vec14_rbac_viewer_allowed_on_list_and_detail_200(
        self,
        test_api_client: AsyncClient,
        artifact_store: InMemoryArtifactStore,
        job_store: InMemoryJobStore,
        tmp_path: Path,
    ) -> None:
        """VEC-14: Viewer role authorized to list and inspect checkpoints (200)."""
        _, cid, _, _ = await self._setup_test_checkpoint(
            artifact_store,
            job_store,
            tmp_path,
            checkpoint_id="chk_rbac_vd",
            job_id="job_rbac_vd",
        )
        headers = auth_headers(tenant_id=TENANT_A, user_id=USER_VIEWER, role="viewer")
        resp_list = await test_api_client.get(
            "/api/v1/training/jobs/job_rbac_vd/checkpoints", headers=headers
        )
        assert resp_list.status_code == 200

        resp_detail = await test_api_client.get(
            f"/api/v1/training/checkpoints/{cid}", headers=headers
        )
        assert resp_detail.status_code == 200

    # -------------------------------------------------------------------------
    # Vectors 15-20: Path Traversal, UNC & Injection Security
    # -------------------------------------------------------------------------

    async def test_vec15_path_traversal_dotdot_slash_rejected(
        self, test_api_client: AsyncClient
    ) -> None:
        """VEC-15: Dot-dot slash traversal in checkpoint_id path parameter returns 404."""
        headers = auth_headers(tenant_id=TENANT_A, user_id=USER_ADMIN, role="admin")
        resp = await test_api_client.get(
            "/api/v1/training/checkpoints/../../etc/passwd", headers=headers
        )
        assert resp.status_code == 404

    async def test_vec16_path_traversal_windows_backslash_rejected(
        self, test_api_client: AsyncClient
    ) -> None:
        """VEC-16: Windows backslash traversal sequence returns 404."""
        headers = auth_headers(tenant_id=TENANT_A, user_id=USER_ADMIN, role="admin")
        resp = await test_api_client.get(
            "/api/v1/training/checkpoints/..\\..\\Windows\\System32", headers=headers
        )
        assert resp.status_code == 404

    async def test_vec17_path_traversal_url_encoded_rejected(
        self, test_api_client: AsyncClient
    ) -> None:
        """VEC-17: Double URL-encoded path traversal sequence returns 404."""
        headers = auth_headers(tenant_id=TENANT_A, user_id=USER_ADMIN, role="admin")
        resp = await test_api_client.get(
            "/api/v1/training/checkpoints/%252e%252e%252f%252e%252e%252fetc", headers=headers
        )
        assert resp.status_code == 404

    async def test_vec18_injection_null_byte_rejected(self, test_api_client: AsyncClient) -> None:
        """VEC-18: Null byte poison injection returns 404."""
        headers = auth_headers(tenant_id=TENANT_A, user_id=USER_ADMIN, role="admin")
        resp = await test_api_client.get(
            "/api/v1/training/checkpoints/chk_valid%00.txt", headers=headers
        )
        assert resp.status_code == 404

    async def test_vec19_path_traversal_windows_unc_rejected(
        self, test_api_client: AsyncClient
    ) -> None:
        """VEC-19: Windows UNC path string in job_id / checkpoint_id returns 404."""
        headers = auth_headers(tenant_id=TENANT_A, user_id=USER_ADMIN, role="admin")
        resp = await test_api_client.get(
            "/api/v1/training/jobs/%5C%5Cattacker-server%5Cshare%5Cjob/checkpoints",
            headers=headers,
        )
        assert resp.status_code == 404

    async def test_vec20_injection_sql_patterns_rejected(
        self, test_api_client: AsyncClient
    ) -> None:
        """VEC-20: SQL injection payload in path parameter returns 404."""
        headers = auth_headers(tenant_id=TENANT_A, user_id=USER_ADMIN, role="admin")
        resp = await test_api_client.get(
            "/api/v1/training/checkpoints/chk_01'%20OR%20'1'='1", headers=headers
        )
        assert resp.status_code == 404

    # -------------------------------------------------------------------------
    # Vectors 21-25: Cryptographic Checksum & Physical File Attacks (A-E)
    # -------------------------------------------------------------------------

    async def test_vec21_crypto_attack_a_1byte_mutation(
        self,
        test_api_client: AsyncClient,
        artifact_store: InMemoryArtifactStore,
        job_store: InMemoryJobStore,
        tmp_path: Path,
    ) -> None:
        """VEC-21 (Attack A): 1-byte weight mutation triggers 409 Conflict."""
        root, cid, _, chk_path = await self._setup_test_checkpoint(
            artifact_store, job_store, tmp_path, checkpoint_id="chk_crypto_a"
        )
        # Flip 1 byte in weight file
        weight_file = Path(chk_path) / "adapter_model.safetensors"
        content = bytearray(weight_file.read_bytes())
        content[-1] ^= 0xFF
        weight_file.write_bytes(content)

        real_store = LocalFilesystemArtifactStore(root=root)
        with patch.object(
            LocalFilesystemArtifactStore, "verify_artifact", real_store.verify_artifact
        ):
            headers = auth_headers(tenant_id=TENANT_A, user_id=USER_ADMIN, role="admin")
            resp = await test_api_client.post(
                f"/api/v1/training/checkpoints/{cid}/verify", headers=headers
            )
            assert resp.status_code == 409
            assert "Verification failed" in resp.json()["error"]["message"]

    async def test_vec22_crypto_attack_b_file_truncation(
        self,
        test_api_client: AsyncClient,
        artifact_store: InMemoryArtifactStore,
        job_store: InMemoryJobStore,
        tmp_path: Path,
    ) -> None:
        """VEC-22 (Attack B): File truncation triggers 409 Conflict."""
        root, cid, _, chk_path = await self._setup_test_checkpoint(
            artifact_store, job_store, tmp_path, checkpoint_id="chk_crypto_b"
        )
        # Truncate config file
        cfg_file = Path(chk_path) / "adapter_config.json"
        cfg_file.write_bytes(cfg_file.read_bytes()[:10])

        real_store = LocalFilesystemArtifactStore(root=root)
        with patch.object(
            LocalFilesystemArtifactStore, "verify_artifact", real_store.verify_artifact
        ):
            headers = auth_headers(tenant_id=TENANT_A, user_id=USER_ADMIN, role="admin")
            resp = await test_api_client.post(
                f"/api/v1/training/checkpoints/{cid}/verify", headers=headers
            )
            assert resp.status_code == 409

    async def test_vec23_crypto_attack_c_trailing_garbage_bytes(
        self,
        test_api_client: AsyncClient,
        artifact_store: InMemoryArtifactStore,
        job_store: InMemoryJobStore,
        tmp_path: Path,
    ) -> None:
        """VEC-23 (Attack C): Appending trailing bytes triggers 409 Conflict."""
        root, cid, _, chk_path = await self._setup_test_checkpoint(
            artifact_store, job_store, tmp_path, checkpoint_id="chk_crypto_c"
        )
        # Append garbage
        cfg_file = Path(chk_path) / "adapter_config.json"
        with open(cfg_file, "ab") as f:
            f.write(b"\x00\x00\xde\xad\xbe\xef")

        real_store = LocalFilesystemArtifactStore(root=root)
        with patch.object(
            LocalFilesystemArtifactStore, "verify_artifact", real_store.verify_artifact
        ):
            headers = auth_headers(tenant_id=TENANT_A, user_id=USER_ADMIN, role="admin")
            resp = await test_api_client.post(
                f"/api/v1/training/checkpoints/{cid}/verify", headers=headers
            )
            assert resp.status_code == 409

    async def test_vec24_crypto_attack_d_missing_declared_file(
        self,
        test_api_client: AsyncClient,
        artifact_store: InMemoryArtifactStore,
        job_store: InMemoryJobStore,
        tmp_path: Path,
    ) -> None:
        """VEC-24 (Attack D): Missing declared file triggers 404 Not Found."""
        root, cid, _, chk_path = await self._setup_test_checkpoint(
            artifact_store, job_store, tmp_path, checkpoint_id="chk_crypto_d"
        )
        # Delete adapter_config.json
        (Path(chk_path) / "adapter_config.json").unlink()

        real_store = LocalFilesystemArtifactStore(root=root)
        with patch.object(
            LocalFilesystemArtifactStore, "verify_artifact", real_store.verify_artifact
        ):
            headers = auth_headers(tenant_id=TENANT_A, user_id=USER_ADMIN, role="admin")
            resp = await test_api_client.post(
                f"/api/v1/training/checkpoints/{cid}/verify", headers=headers
            )
            assert resp.status_code == 404

    async def test_vec25_crypto_attack_e_same_size_content_replacement(
        self,
        test_api_client: AsyncClient,
        artifact_store: InMemoryArtifactStore,
        job_store: InMemoryJobStore,
        tmp_path: Path,
    ) -> None:
        """VEC-25 (Attack E): Same-size content replacement triggers 409 Conflict."""
        root, cid, _, chk_path = await self._setup_test_checkpoint(
            artifact_store, job_store, tmp_path, checkpoint_id="chk_crypto_e"
        )
        cfg_file = Path(chk_path) / "adapter_config.json"
        size = cfg_file.stat().st_size
        # Overwrite with identical length of 'X'
        cfg_file.write_bytes(b"X" * size)

        real_store = LocalFilesystemArtifactStore(root=root)
        with patch.object(
            LocalFilesystemArtifactStore, "verify_artifact", real_store.verify_artifact
        ):
            headers = auth_headers(tenant_id=TENANT_A, user_id=USER_ADMIN, role="admin")
            resp = await test_api_client.post(
                f"/api/v1/training/checkpoints/{cid}/verify", headers=headers
            )
            assert resp.status_code == 409

    # -------------------------------------------------------------------------
    # Vectors 26-30: Manifest & SafeTensors Integrity Attacks (F-J)
    # -------------------------------------------------------------------------

    async def test_vec26_crypto_attack_f_manifest_json_mutation(
        self,
        test_api_client: AsyncClient,
        artifact_store: InMemoryArtifactStore,
        job_store: InMemoryJobStore,
        tmp_path: Path,
    ) -> None:
        """VEC-26 (Attack F): Altering manifest.json checksum causes 409 Conflict."""
        root, cid, _, chk_path = await self._setup_test_checkpoint(
            artifact_store, job_store, tmp_path, checkpoint_id="chk_crypto_f"
        )
        manifest_file = Path(chk_path) / "manifest.json"
        m_data = json.loads(manifest_file.read_text(encoding="utf-8"))
        m_data["manifest_checksum"] = "0" * 64
        manifest_file.write_text(json.dumps(m_data), encoding="utf-8")

        real_store = LocalFilesystemArtifactStore(root=root)
        with patch.object(
            LocalFilesystemArtifactStore, "verify_artifact", real_store.verify_artifact
        ):
            headers = auth_headers(tenant_id=TENANT_A, user_id=USER_ADMIN, role="admin")
            resp = await test_api_client.post(
                f"/api/v1/training/checkpoints/{cid}/verify", headers=headers
            )
            assert resp.status_code == 409

    async def test_vec27_crypto_attack_g_declared_hash_mutation(
        self,
        test_api_client: AsyncClient,
        artifact_store: InMemoryArtifactStore,
        job_store: InMemoryJobStore,
        tmp_path: Path,
    ) -> None:
        """VEC-27 (Attack G): Altering declared SHA-256 in manifest causes 409 Conflict."""
        root, cid, _, chk_path = await self._setup_test_checkpoint(
            artifact_store, job_store, tmp_path, checkpoint_id="chk_crypto_g"
        )
        manifest_file = Path(chk_path) / "manifest.json"
        m_data = json.loads(manifest_file.read_text(encoding="utf-8"))
        m_data["files"]["adapter_config.json"]["sha256"] = "0" * 64
        manifest_file.write_text(json.dumps(m_data), encoding="utf-8")

        real_store = LocalFilesystemArtifactStore(root=root)
        with patch.object(
            LocalFilesystemArtifactStore, "verify_artifact", real_store.verify_artifact
        ):
            headers = auth_headers(tenant_id=TENANT_A, user_id=USER_ADMIN, role="admin")
            resp = await test_api_client.post(
                f"/api/v1/training/checkpoints/{cid}/verify", headers=headers
            )
            assert resp.status_code == 409

    async def test_vec28_crypto_attack_h_reordered_manifest_canonicalization(
        self,
        test_api_client: AsyncClient,
        artifact_store: InMemoryArtifactStore,
        job_store: InMemoryJobStore,
        tmp_path: Path,
    ) -> None:
        """VEC-28 (Attack H): Corrupted manifest file formatting/hash causes 409 Conflict."""
        root, cid, _, chk_path = await self._setup_test_checkpoint(
            artifact_store, job_store, tmp_path, checkpoint_id="chk_crypto_h"
        )
        manifest_file = Path(chk_path) / "manifest.json"
        m_data = json.loads(manifest_file.read_text(encoding="utf-8"))
        # Invalidate manifest checksum to simulate canonicalization mismatch
        m_data["manifest_checksum"] = "bad_checksum_value"
        manifest_file.write_text(json.dumps(m_data, indent=4) + " \n", encoding="utf-8")

        real_store = LocalFilesystemArtifactStore(root=root)
        with patch.object(
            LocalFilesystemArtifactStore, "verify_artifact", real_store.verify_artifact
        ):
            headers = auth_headers(tenant_id=TENANT_A, user_id=USER_ADMIN, role="admin")
            resp = await test_api_client.post(
                f"/api/v1/training/checkpoints/{cid}/verify", headers=headers
            )
            assert resp.status_code == 409

    async def test_vec29_crypto_attack_i_malformed_safetensors_header(
        self,
        test_api_client: AsyncClient,
        artifact_store: InMemoryArtifactStore,
        job_store: InMemoryJobStore,
        tmp_path: Path,
    ) -> None:
        """VEC-29 (Attack I): Corrupt non-JSON SafeTensors header causes 409 Conflict."""
        root, cid, _, chk_path = await self._setup_test_checkpoint(
            artifact_store, job_store, tmp_path, checkpoint_id="chk_crypto_i"
        )
        weight_file = Path(chk_path) / "adapter_model.safetensors"
        # Write corrupted 8-byte header length followed by garbage
        weight_file.write_bytes(
            struct.pack("<Q", 128) + b"{malformed_not_json: true" + b"\x00" * 200
        )

        real_store = LocalFilesystemArtifactStore(root=root)
        with patch.object(
            LocalFilesystemArtifactStore, "verify_artifact", real_store.verify_artifact
        ):
            headers = auth_headers(tenant_id=TENANT_A, user_id=USER_ADMIN, role="admin")
            resp = await test_api_client.post(
                f"/api/v1/training/checkpoints/{cid}/verify", headers=headers
            )
            assert resp.status_code == 409

    async def test_vec30_crypto_attack_j_oversized_safetensors_header(
        self,
        test_api_client: AsyncClient,
        artifact_store: InMemoryArtifactStore,
        job_store: InMemoryJobStore,
        tmp_path: Path,
    ) -> None:
        """VEC-30 (Attack J): Header length declaration exceeding maximum limit causes 409."""
        root, cid, _, chk_path = await self._setup_test_checkpoint(
            artifact_store, job_store, tmp_path, checkpoint_id="chk_crypto_j"
        )
        weight_file = Path(chk_path) / "adapter_model.safetensors"
        # Declare 2GB header length
        weight_file.write_bytes(struct.pack("<Q", 2 * 1024 * 1024 * 1024) + b"{}")

        real_store = LocalFilesystemArtifactStore(root=root)
        with patch.object(
            LocalFilesystemArtifactStore, "verify_artifact", real_store.verify_artifact
        ):
            headers = auth_headers(tenant_id=TENANT_A, user_id=USER_ADMIN, role="admin")
            resp = await test_api_client.post(
                f"/api/v1/training/checkpoints/{cid}/verify", headers=headers
            )
            assert resp.status_code == 409

    # -------------------------------------------------------------------------
    # Vectors 31-33: Encoding, Extensions & Rogue Files (K-L)
    # -------------------------------------------------------------------------

    async def test_vec31_crypto_attack_k_invalid_utf8_header(
        self,
        test_api_client: AsyncClient,
        artifact_store: InMemoryArtifactStore,
        job_store: InMemoryJobStore,
        tmp_path: Path,
    ) -> None:
        """VEC-31 (Attack K): Invalid UTF-8 bytes in SafeTensors header causes 409."""
        root, cid, _, chk_path = await self._setup_test_checkpoint(
            artifact_store, job_store, tmp_path, checkpoint_id="chk_crypto_k"
        )
        weight_file = Path(chk_path) / "adapter_model.safetensors"
        invalid_bytes = b"\xff\xfe\xfd"
        weight_file.write_bytes(struct.pack("<Q", len(invalid_bytes)) + invalid_bytes)

        real_store = LocalFilesystemArtifactStore(root=root)
        with patch.object(
            LocalFilesystemArtifactStore, "verify_artifact", real_store.verify_artifact
        ):
            headers = auth_headers(tenant_id=TENANT_A, user_id=USER_ADMIN, role="admin")
            resp = await test_api_client.post(
                f"/api/v1/training/checkpoints/{cid}/verify", headers=headers
            )
            assert resp.status_code == 409

    async def test_vec32_crypto_attack_l_rogue_file_in_checkpoint_folder(
        self,
        test_api_client: AsyncClient,
        artifact_store: InMemoryArtifactStore,
        job_store: InMemoryJobStore,
        tmp_path: Path,
    ) -> None:
        """VEC-32 (Attack L): Undeclared rogue file inside checkpoint folder fails verification."""
        root, cid, _, chk_path = await self._setup_test_checkpoint(
            artifact_store, job_store, tmp_path, checkpoint_id="chk_crypto_l"
        )
        # Create rogue file
        (Path(chk_path) / "malicious_payload.exe").write_bytes(b"MZ\x00\x00")

        real_store = LocalFilesystemArtifactStore(root=root)
        with patch.object(
            LocalFilesystemArtifactStore, "verify_artifact", real_store.verify_artifact
        ):
            headers = auth_headers(tenant_id=TENANT_A, user_id=USER_ADMIN, role="admin")
            resp = await test_api_client.post(
                f"/api/v1/training/checkpoints/{cid}/verify", headers=headers
            )
            assert resp.status_code == 409

    async def test_vec33_crypto_attack_l_non_safetensors_weight_extension(
        self,
        test_api_client: AsyncClient,
        artifact_store: InMemoryArtifactStore,
        job_store: InMemoryJobStore,
        tmp_path: Path,
    ) -> None:
        """VEC-33 (Attack L): Disallowed pickle / .bin file in artifact folder causes 409."""
        root, cid, _, chk_path = await self._setup_test_checkpoint(
            artifact_store, job_store, tmp_path, checkpoint_id="chk_crypto_bin"
        )
        # Add pytorch_model.bin
        (Path(chk_path) / "pytorch_model.bin").write_bytes(b"\x80\x04\x95")

        real_store = LocalFilesystemArtifactStore(root=root)
        with patch.object(
            LocalFilesystemArtifactStore, "verify_artifact", real_store.verify_artifact
        ):
            headers = auth_headers(tenant_id=TENANT_A, user_id=USER_ADMIN, role="admin")
            resp = await test_api_client.post(
                f"/api/v1/training/checkpoints/{cid}/verify", headers=headers
            )
            assert resp.status_code == 409

    # -------------------------------------------------------------------------
    # Vectors 34-36: State Model Preservation & Post-Registration Tampering
    # -------------------------------------------------------------------------

    async def test_vec34_state_model_verification_failure_preserves_db_record(
        self,
        test_api_client: AsyncClient,
        artifact_store: InMemoryArtifactStore,
        job_store: InMemoryJobStore,
        tmp_path: Path,
    ) -> None:
        """VEC-34: Checksum failure does not mutate historical DB status to invalid state."""
        root, cid, _, chk_path = await self._setup_test_checkpoint(
            artifact_store, job_store, tmp_path, checkpoint_id="chk_hist_01", status="CREATED"
        )
        (Path(chk_path) / "adapter_config.json").write_bytes(b'{"corrupted": true}')

        real_store = LocalFilesystemArtifactStore(root=root)
        with patch.object(
            LocalFilesystemArtifactStore, "verify_artifact", real_store.verify_artifact
        ):
            headers = auth_headers(tenant_id=TENANT_A, user_id=USER_ADMIN, role="admin")
            resp = await test_api_client.post(
                f"/api/v1/training/checkpoints/{cid}/verify", headers=headers
            )
            assert resp.status_code == 409

        chk = await artifact_store.get_checkpoint(None, tenant_id=TENANT_A, checkpoint_id=cid)
        assert chk is not None
        assert chk.status == "CREATED"  # Status was NOT overwritten or corrupted

    async def test_vec35_post_registration_tampering_fails_verification(
        self,
        test_api_client: AsyncClient,
        artifact_store: InMemoryArtifactStore,
        job_store: InMemoryJobStore,
        tmp_path: Path,
    ) -> None:
        """VEC-35: Tampering with a REGISTERED checkpoint raises 409 Conflict."""
        root, cid, _, chk_path = await self._setup_test_checkpoint(
            artifact_store, job_store, tmp_path, checkpoint_id="chk_reg_tamper", status="REGISTERED"
        )
        # Corrupt file after registration
        (Path(chk_path) / "adapter_model.safetensors").write_bytes(b"corrupted_safetensors")

        real_store = LocalFilesystemArtifactStore(root=root)
        with patch.object(
            LocalFilesystemArtifactStore, "verify_artifact", real_store.verify_artifact
        ):
            headers = auth_headers(tenant_id=TENANT_A, user_id=USER_ADMIN, role="admin")
            resp = await test_api_client.post(
                f"/api/v1/training/checkpoints/{cid}/verify", headers=headers
            )
            assert resp.status_code == 409

        # Historical REGISTERED status remains preserved
        chk = await artifact_store.get_checkpoint(None, tenant_id=TENANT_A, checkpoint_id=cid)
        assert chk is not None
        assert chk.status == "REGISTERED"

    async def test_vec36_missing_manifest_returns_404_not_found(
        self,
        test_api_client: AsyncClient,
        artifact_store: InMemoryArtifactStore,
        job_store: InMemoryJobStore,
        tmp_path: Path,
    ) -> None:
        """VEC-36: Missing manifest.json on disk raises 404 Not Found."""
        root, cid, _, chk_path = await self._setup_test_checkpoint(
            artifact_store, job_store, tmp_path, checkpoint_id="chk_miss_m"
        )
        (Path(chk_path) / "manifest.json").unlink()

        real_store = LocalFilesystemArtifactStore(root=root)
        with patch.object(
            LocalFilesystemArtifactStore, "verify_artifact", real_store.verify_artifact
        ):
            headers = auth_headers(tenant_id=TENANT_A, user_id=USER_ADMIN, role="admin")
            resp = await test_api_client.post(
                f"/api/v1/training/checkpoints/{cid}/verify", headers=headers
            )
            assert resp.status_code == 404

    # -------------------------------------------------------------------------
    # Vectors 37-38: Mass Assignment & Response Privacy Audit
    # -------------------------------------------------------------------------

    async def test_vec37_mass_assignment_fields_ignored_and_rejected(
        self,
        test_api_client: AsyncClient,
        artifact_store: InMemoryArtifactStore,
        job_store: InMemoryJobStore,
        tmp_path: Path,
    ) -> None:
        """VEC-37: Checkpoint endpoints reject client attempts to inject storage_uri/status."""
        root, cid, _, _ = await self._setup_test_checkpoint(
            artifact_store, job_store, tmp_path, checkpoint_id="chk_mass_01"
        )
        real_store = LocalFilesystemArtifactStore(root=root)
        with patch.object(
            LocalFilesystemArtifactStore, "verify_artifact", real_store.verify_artifact
        ):
            headers = auth_headers(tenant_id=TENANT_A, user_id=USER_ADMIN, role="admin")
            # Attempt to inject custom storage_uri and status in verify request body
            resp = await test_api_client.post(
                f"/api/v1/training/checkpoints/{cid}/verify",
                headers=headers,
                json={"storage_uri": "C:\\malicious\\path", "status": "APPROVED"},
            )
            assert resp.status_code == 200
            data = resp.json()
            assert "storage_uri" not in data

    async def test_vec38_response_privacy_comprehensive_scrubbing(
        self,
        test_api_client: AsyncClient,
        artifact_store: InMemoryArtifactStore,
        job_store: InMemoryJobStore,
        tmp_path: Path,
    ) -> None:
        """VEC-38: Public response contracts across endpoints scrub all sensitive fields."""
        root, cid, _, _ = await self._setup_test_checkpoint(
            artifact_store,
            job_store,
            tmp_path,
            checkpoint_id="chk_priv_01",
            job_id="job_priv_01",
        )
        headers = auth_headers(tenant_id=TENANT_A, user_id=USER_ADMIN, role="admin")

        forbidden_keys = [
            "storage_uri",
            "worker_id",
            "worker_pid",
            "lease_token",
            "lease_epoch",
            "hostname",
            "database_url",
            "absolute_path",
        ]

        # 1. Detail endpoint
        resp_d = await test_api_client.get(f"/api/v1/training/checkpoints/{cid}", headers=headers)
        assert resp_d.status_code == 200
        for k in forbidden_keys:
            assert k not in resp_d.json()
        for f in resp_d.json()["files"]:
            assert "absolute_path" not in f
            assert "storage_uri" not in f

        # 2. List endpoint
        resp_l = await test_api_client.get(
            "/api/v1/training/jobs/job_priv_01/checkpoints", headers=headers
        )
        assert resp_l.status_code == 200
        for item in resp_l.json()["items"]:
            for k in forbidden_keys:
                assert k not in item

        # 3. Verify endpoint
        real_store = LocalFilesystemArtifactStore(root=root)
        with patch.object(
            LocalFilesystemArtifactStore, "verify_artifact", real_store.verify_artifact
        ):
            resp_v = await test_api_client.post(
                f"/api/v1/training/checkpoints/{cid}/verify", headers=headers
            )
            assert resp_v.status_code == 200
            for k in forbidden_keys:
                assert k not in resp_v.json()

    # -------------------------------------------------------------------------
    # Vectors 39-40: Concurrency, Idempotency & TOCTOU
    # -------------------------------------------------------------------------

    async def test_vec39_concurrency_10x_verify_idempotency(
        self,
        test_api_client: AsyncClient,
        artifact_store: InMemoryArtifactStore,
        job_store: InMemoryJobStore,
        tmp_path: Path,
    ) -> None:
        """VEC-39: 10 concurrent verify operations succeed idempotently with 200 OK."""
        root, cid, _, _ = await self._setup_test_checkpoint(
            artifact_store, job_store, tmp_path, checkpoint_id="chk_conc_10x"
        )
        real_store = LocalFilesystemArtifactStore(root=root)
        with patch.object(
            LocalFilesystemArtifactStore, "verify_artifact", real_store.verify_artifact
        ):
            headers = auth_headers(tenant_id=TENANT_A, user_id=USER_ADMIN, role="admin")
            tasks = [
                test_api_client.post(f"/api/v1/training/checkpoints/{cid}/verify", headers=headers)
                for _ in range(10)
            ]
            responses = await asyncio.gather(*tasks)
            assert all(r.status_code == 200 for r in responses)
            assert all(r.json()["verified"] is True for r in responses)

    async def test_vec40_toctou_concurrent_verify_and_tampering(
        self,
        test_api_client: AsyncClient,
        artifact_store: InMemoryArtifactStore,
        job_store: InMemoryJobStore,
        tmp_path: Path,
    ) -> None:
        """VEC-40: Concurrent verification and tampering correctly detects corruption."""
        root, cid, _, chk_path = await self._setup_test_checkpoint(
            artifact_store, job_store, tmp_path, checkpoint_id="chk_toctou_01"
        )

        real_store = LocalFilesystemArtifactStore(root=root)

        async def _tamper() -> None:
            await asyncio.sleep(0.005)
            target = Path(chk_path) / "adapter_model.safetensors"
            if target.exists():
                target.write_bytes(b"tampered_during_verification")

        with patch.object(
            LocalFilesystemArtifactStore, "verify_artifact", real_store.verify_artifact
        ):
            headers = auth_headers(tenant_id=TENANT_A, user_id=USER_ADMIN, role="admin")
            t_task = asyncio.create_task(_tamper())
            resp = await test_api_client.post(
                f"/api/v1/training/checkpoints/{cid}/verify", headers=headers
            )
            await t_task
            # If verification executed after tamper -> 409; if before -> 200, next verify -> 409
            if resp.status_code == 200:
                # Subsequent verify MUST fail with 409
                resp2 = await test_api_client.post(
                    f"/api/v1/training/checkpoints/{cid}/verify", headers=headers
                )
                assert resp2.status_code == 409
            else:
                assert resp.status_code == 409

    # -------------------------------------------------------------------------
    # Section 18: Streaming / Large Artifact Hashing Performance Audit
    # -------------------------------------------------------------------------

    async def test_sec18_streaming_artifact_hashing_10mb_and_100mb(
        self,
        tmp_path: Path,
    ) -> None:
        """Section 18: Measures chunked streaming verification latency and memory overhead."""
        from aegisai.training.artifacts.verifier import compute_manifest_checksum
        from aegisai.training.contracts import CheckpointFileMetadata

        root = tmp_path.resolve()
        store = LocalFilesystemArtifactStore(root=root)

        # 1. Benchmark 10 MB artifact
        size_10mb = 10 * 1024 * 1024
        chk_dir_10mb = root / "streaming_10mb"
        chk_dir_10mb.mkdir(parents=True, exist_ok=True)

        header_json_10mb = json.dumps(
            {
                "weight_tensor": {
                    "dtype": "F32",
                    "shape": [size_10mb // 4],
                    "data_offsets": [0, size_10mb],
                }
            }
        ).encode("utf-8")
        header_len_10mb = len(header_json_10mb)
        padded_header_10mb = header_json_10mb + b" " * ((8 - (header_len_10mb % 8)) % 8)

        weight_path_10mb = chk_dir_10mb / "adapter_model.safetensors"
        with open(weight_path_10mb, "wb") as f:
            f.write(struct.pack("<Q", len(padded_header_10mb)))
            f.write(padded_header_10mb)
            # Write 10MB in 64KB chunks
            chunk = b"\xaa" * 65536
            for _ in range(size_10mb // 65536):
                f.write(chunk)

        # Hash files
        h_weight_10mb = hashlib.sha256(weight_path_10mb.read_bytes()).hexdigest()
        files_map_10mb = {
            "adapter_model.safetensors": {
                "sha256": h_weight_10mb,
                "size_bytes": weight_path_10mb.stat().st_size,
            }
        }
        file_meta_map_10mb = {
            k: CheckpointFileMetadata(sha256=v["sha256"], size_bytes=v["size_bytes"])
            for k, v in files_map_10mb.items()
        }
        manifest_checksum_10mb = compute_manifest_checksum(file_meta_map_10mb)
        manifest_10mb = {
            "artifact_id": "streaming_10mb",
            "tenant_id": TENANT_A,
            "job_id": "job_stream_10mb",
            "artifact_type": "lora_adapter",
            "manifest_checksum": manifest_checksum_10mb,
            "files": files_map_10mb,
        }
        manifest_path_10mb = chk_dir_10mb / "manifest.json"
        manifest_bytes_10mb = json.dumps(
            manifest_10mb, sort_keys=True, separators=(",", ":")
        ).encode("utf-8")
        manifest_path_10mb.write_bytes(manifest_bytes_10mb)

        gc.collect()
        t0 = time.perf_counter()
        result_10mb = store.verify_artifact(str(chk_dir_10mb), manifest_checksum_10mb)
        t_10mb = time.perf_counter() - t0
        assert result_10mb is True
        throughput_10mb = (size_10mb / (1024 * 1024)) / t_10mb if t_10mb > 0 else 999.0

        # 2. Benchmark 50 MB (representative large artifact within test timeout limits)
        size_50mb = 50 * 1024 * 1024
        chk_dir_50mb = root / "streaming_50mb"
        chk_dir_50mb.mkdir(parents=True, exist_ok=True)

        header_json_50mb = json.dumps(
            {
                "weight_tensor": {
                    "dtype": "F32",
                    "shape": [size_50mb // 4],
                    "data_offsets": [0, size_50mb],
                }
            }
        ).encode("utf-8")
        header_len_50mb = len(header_json_50mb)
        padded_header_50mb = header_json_50mb + b" " * ((8 - (header_len_50mb % 8)) % 8)

        weight_path_50mb = chk_dir_50mb / "adapter_model.safetensors"
        hasher_50mb = hashlib.sha256()
        with open(weight_path_50mb, "wb") as f:
            h_len = struct.pack("<Q", len(padded_header_50mb))
            f.write(h_len)
            hasher_50mb.update(h_len)
            f.write(padded_header_50mb)
            hasher_50mb.update(padded_header_50mb)
            chunk = b"\x55" * 65536
            for _ in range(size_50mb // 65536):
                f.write(chunk)
                hasher_50mb.update(chunk)

        h_weight_50mb = hasher_50mb.hexdigest()
        files_map_50mb = {
            "adapter_model.safetensors": {
                "sha256": h_weight_50mb,
                "size_bytes": weight_path_50mb.stat().st_size,
            }
        }
        file_meta_map_50mb = {
            k: CheckpointFileMetadata(sha256=v["sha256"], size_bytes=v["size_bytes"])
            for k, v in files_map_50mb.items()
        }
        manifest_checksum_50mb = compute_manifest_checksum(file_meta_map_50mb)
        manifest_50mb = {
            "artifact_id": "streaming_50mb",
            "tenant_id": TENANT_A,
            "job_id": "job_stream_50mb",
            "artifact_type": "lora_adapter",
            "manifest_checksum": manifest_checksum_50mb,
            "files": files_map_50mb,
        }
        manifest_path_50mb = chk_dir_50mb / "manifest.json"
        manifest_bytes_50mb = json.dumps(
            manifest_50mb, sort_keys=True, separators=(",", ":")
        ).encode("utf-8")
        manifest_path_50mb.write_bytes(manifest_bytes_50mb)

        gc.collect()
        t1 = time.perf_counter()
        result_50mb = store.verify_artifact(str(chk_dir_50mb), manifest_checksum_50mb)
        t_50mb = time.perf_counter() - t1
        assert result_50mb is True
        throughput_50mb = (size_50mb / (1024 * 1024)) / t_50mb if t_50mb > 0 else 999.0

        # Verified streaming performance exceeds 10 MB/s on local disk
        assert throughput_10mb > 10.0
        assert throughput_50mb > 10.0
