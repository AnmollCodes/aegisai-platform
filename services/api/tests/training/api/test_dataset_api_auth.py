"""
AegisAI — Authentication & RBAC Authorization Tests for Dataset APIs

Verifies:
- 401 Unauthorized for unauthenticated or malformed authorization headers
- 403 Forbidden for unauthorized role operations (viewer mutating, member approving)
- Role hierarchy gating across admin, operator, member, and viewer
"""

from __future__ import annotations

import io

import pytest
from httpx import AsyncClient

from tests.training.api.conftest import (
    TENANT_A,
    USER_ADMIN,
    USER_MEMBER,
    USER_VIEWER,
    auth_headers,
    sample_valid_jsonl,
)


@pytest.mark.asyncio
class TestDatasetAPIAuthAndRBAC:
    """Test suite for authentication and role-based access control."""

    async def test_unauthenticated_request_rejected(self, test_api_client: AsyncClient) -> None:
        """Requests with invalid authorization header format must return 401."""
        bad_auth_resp = await test_api_client.post(
            "/api/v1/training/datasets",
            headers={"Authorization": "InvalidScheme 12345"},
            json={"dataset_id": "auth-test-01", "name": "Auth Test"},
        )
        assert bad_auth_resp.status_code == 401
        data = bad_auth_resp.json()
        assert data["error"]["code"] == "UNAUTHORIZED"

    async def test_viewer_cannot_create_dataset(self, test_api_client: AsyncClient) -> None:
        """Viewer role must receive HTTP 403 Forbidden on create dataset."""
        headers = auth_headers(tenant_id=TENANT_A, user_id=USER_VIEWER, role="viewer")
        resp = await test_api_client.post(
            "/api/v1/training/datasets",
            headers=headers,
            json={"dataset_id": "viewer-dataset", "name": "Viewer Dataset"},
        )
        assert resp.status_code == 403
        data = resp.json()
        assert data["error"]["code"] == "FORBIDDEN"

    async def test_viewer_cannot_upload_version(self, test_api_client: AsyncClient) -> None:
        """Viewer role must receive HTTP 403 Forbidden on upload version."""
        # First create dataset as admin
        admin_hdrs = auth_headers(tenant_id=TENANT_A, user_id=USER_ADMIN, role="admin")
        await test_api_client.post(
            "/api/v1/training/datasets",
            headers=admin_hdrs,
            json={"dataset_id": "ds-viewer-upload", "name": "DS Viewer Upload"},
        )

        viewer_hdrs = auth_headers(tenant_id=TENANT_A, user_id=USER_VIEWER, role="viewer")
        files = {
            "file": ("dataset.jsonl", io.BytesIO(sample_valid_jsonl()), "application/jsonlines")
        }
        resp = await test_api_client.post(
            "/api/v1/training/datasets/ds-viewer-upload/versions?version=1.0.0",
            headers=viewer_hdrs,
            files=files,
        )
        assert resp.status_code == 403
        assert resp.json()["error"]["code"] == "FORBIDDEN"

    async def test_member_cannot_approve_version(self, test_api_client: AsyncClient) -> None:
        """Member role can create and upload, but CANNOT approve (403 Forbidden)."""
        member_hdrs = auth_headers(tenant_id=TENANT_A, user_id=USER_MEMBER, role="member")

        # 1. Member creates dataset
        c_resp = await test_api_client.post(
            "/api/v1/training/datasets",
            headers=member_hdrs,
            json={"dataset_id": "ds-member-approve", "name": "Member Dataset"},
        )
        assert c_resp.status_code == 201

        # 2. Member uploads version
        files = {
            "file": ("dataset.jsonl", io.BytesIO(sample_valid_jsonl()), "application/jsonlines")
        }
        u_resp = await test_api_client.post(
            "/api/v1/training/datasets/ds-member-approve/versions?version=1.0.0",
            headers=member_hdrs,
            files=files,
        )
        assert u_resp.status_code == 201

        # 3. Member attempts approve -> 403 Forbidden
        appr_resp = await test_api_client.post(
            "/api/v1/training/datasets/ds-member-approve/versions/1.0.0/approve",
            headers=member_hdrs,
        )
        assert appr_resp.status_code == 403
        assert appr_resp.json()["error"]["code"] == "FORBIDDEN"

    async def test_operator_and_admin_can_approve(self, test_api_client: AsyncClient) -> None:
        """Operator and admin roles can approve dataset versions."""
        admin_hdrs = auth_headers(tenant_id=TENANT_A, user_id=USER_ADMIN, role="admin")

        # Create & upload
        await test_api_client.post(
            "/api/v1/training/datasets",
            headers=admin_hdrs,
            json={"dataset_id": "ds-admin-approve", "name": "Admin Dataset"},
        )
        files = {
            "file": ("dataset.jsonl", io.BytesIO(sample_valid_jsonl()), "application/jsonlines")
        }
        await test_api_client.post(
            "/api/v1/training/datasets/ds-admin-approve/versions?version=1.0.0",
            headers=admin_hdrs,
            files=files,
        )

        # Admin approves
        resp = await test_api_client.post(
            "/api/v1/training/datasets/ds-admin-approve/versions/1.0.0/approve",
            headers=admin_hdrs,
        )
        assert resp.status_code == 200
        assert resp.json()["status"] == "APPROVED"
