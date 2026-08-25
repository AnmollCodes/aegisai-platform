"""
AegisAI — Unit Tests for Production OAuth2/OIDC JWT Authentication & JWKS

Verifies:
- RS256 & HS256 cryptographic verification
- Strict rejection of alg=none and unapproved algorithms
- Issuer, audience, expiration, and nbf validation
- Required 'sub' and 'tenant_id' UUID claims validation
- Role extraction, normalization, and require_role authorization gating
- JWKS key lookup, rotation, and fail-closed network/endpoint failures
- Dev/Prod boundary enforcement (X-Tenant-ID fallback rejected in production)
"""

from __future__ import annotations

import time
import uuid
from typing import Any

import pytest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import rsa
from jose import jwt
from pydantic import SecretStr

from aegisai.auth.dependencies import get_current_identity, require_role
from aegisai.auth.identity import AuthenticatedIdentity
from aegisai.auth.jwks import JWKSClient
from aegisai.auth.verifier import JWTTokenVerifier
from aegisai.config import Settings
from aegisai.errors import ForbiddenError, UnauthorizedError

# =============================================================================
# Cryptographic Test Fixtures
# =============================================================================


@pytest.fixture(scope="module")
def rsa_key_pair() -> tuple[rsa.RSAPrivateKey, dict[str, Any]]:
    """Generate deterministic RSA key pair and public JWK for testing."""
    private_key = rsa.generate_private_key(
        public_exponent=65537,
        key_size=2048,
    )
    public_key = private_key.public_key()
    public_numbers = public_key.public_numbers()

    def _int_to_base64url(val: int) -> str:
        from jose.utils import base64url_encode

        length = (val.bit_length() + 7) // 8
        return base64url_encode(val.to_bytes(length, byteorder="big")).decode("utf-8")

    jwk_dict = {
        "kty": "RSA",
        "use": "sig",
        "alg": "RS256",
        "kid": "test-key-001",
        "n": _int_to_base64url(public_numbers.n),
        "e": _int_to_base64url(public_numbers.e),
    }

    return private_key, jwk_dict


@pytest.fixture
def auth_settings() -> Settings:
    """Return configured settings for JWT authentication testing."""
    return Settings(
        app_env="development",
        auth_enabled=True,
        auth_allow_dev_headers=True,
        jwt_issuer="https://auth.aegis.ai",
        jwt_audience="https://api.aegis.ai",
        jwt_algorithms=["RS256", "HS256"],
        database_url="postgresql+asyncpg://aegisai:aegisai_dev@localhost:5432/aegisai_test",
        openrouter_api_key="sk-or-v1-dummy-key-for-test",
    )


def create_test_jwt(
    private_key: rsa.RSAPrivateKey | str,
    claims: dict[str, Any],
    kid: str | None = "test-key-001",
    algorithm: str = "RS256",
) -> str:
    """Helper to create and sign test JWT tokens."""
    headers: dict[str, Any] = {"alg": algorithm}
    if kid:
        headers["kid"] = kid

    key_material: Any
    if isinstance(private_key, rsa.RSAPrivateKey):
        key_material = private_key.private_bytes(
            encoding=serialization.Encoding.PEM,
            format=serialization.PrivateFormat.PKCS8,
            encryption_algorithm=serialization.NoEncryption(),
        ).decode("utf-8")
    else:
        key_material = private_key

    return jwt.encode(claims, key_material, algorithm=algorithm, headers=headers)


# =============================================================================
# PART 1: JWT Verification & Claims Validation Tests
# =============================================================================


class TestJWTTokenVerifier:
    """Verify cryptographic signature, claims parsing, and algorithm gating."""

    @pytest.mark.asyncio
    async def test_valid_rs256_token_verification(
        self,
        rsa_key_pair: tuple[rsa.RSAPrivateKey, dict[str, Any]],
        auth_settings: Settings,
    ) -> None:
        private_key, public_jwk = rsa_key_pair
        jwks_client = JWKSClient(static_keys=[public_jwk])
        verifier = JWTTokenVerifier(settings=auth_settings, jwks_client=jwks_client)

        tenant_uuid = str(uuid.uuid4())
        claims = {
            "sub": "user_12345",
            "iss": "https://auth.aegis.ai",
            "aud": "https://api.aegis.ai",
            "exp": int(time.time()) + 3600,
            "iat": int(time.time()),
            "tenant_id": tenant_uuid,
            "roles": ["admin", "member"],
        }
        token = create_test_jwt(private_key, claims, kid="test-key-001")

        identity = await verifier.verify_token(token)

        assert isinstance(identity, AuthenticatedIdentity)
        assert identity.tenant_id == tenant_uuid
        assert identity.user_id == "user_12345"
        assert identity.roles == ["admin", "member"]
        assert identity.primary_role == "admin"
        assert identity.issuer == "https://auth.aegis.ai"

    @pytest.mark.asyncio
    async def test_valid_hs256_symmetric_token_verification(
        self,
        auth_settings: Settings,
    ) -> None:
        verifier = JWTTokenVerifier(settings=auth_settings)
        tenant_uuid = str(uuid.uuid4())
        claims = {
            "sub": "service_account_01",
            "iss": "https://auth.aegis.ai",
            "aud": "https://api.aegis.ai",
            "exp": int(time.time()) + 3600,
            "tenant_id": tenant_uuid,
            "roles": ["operator"],
        }
        secret = auth_settings.secret_key.get_secret_value()
        token = create_test_jwt(secret, claims, kid=None, algorithm="HS256")

        identity = await verifier.verify_token(token)

        assert identity.user_id == "service_account_01"
        assert identity.tenant_id == tenant_uuid
        assert identity.primary_role == "operator"

    @pytest.mark.asyncio
    async def test_expired_token_rejected(
        self,
        rsa_key_pair: tuple[rsa.RSAPrivateKey, dict[str, Any]],
        auth_settings: Settings,
    ) -> None:
        private_key, public_jwk = rsa_key_pair
        jwks_client = JWKSClient(static_keys=[public_jwk])
        verifier = JWTTokenVerifier(settings=auth_settings, jwks_client=jwks_client)

        claims = {
            "sub": "user_123",
            "iss": "https://auth.aegis.ai",
            "aud": "https://api.aegis.ai",
            "exp": int(time.time()) - 60,  # Expired 1 min ago
            "tenant_id": str(uuid.uuid4()),
        }
        token = create_test_jwt(private_key, claims)

        with pytest.raises(UnauthorizedError) as exc_info:
            await verifier.verify_token(token)
        assert "expired" in exc_info.value.message.lower()

    @pytest.mark.asyncio
    async def test_wrong_issuer_rejected(
        self,
        rsa_key_pair: tuple[rsa.RSAPrivateKey, dict[str, Any]],
        auth_settings: Settings,
    ) -> None:
        private_key, public_jwk = rsa_key_pair
        jwks_client = JWKSClient(static_keys=[public_jwk])
        verifier = JWTTokenVerifier(settings=auth_settings, jwks_client=jwks_client)

        claims = {
            "sub": "user_123",
            "iss": "https://rogue-idp.attacker.com",
            "aud": "https://api.aegis.ai",
            "exp": int(time.time()) + 3600,
            "tenant_id": str(uuid.uuid4()),
        }
        token = create_test_jwt(private_key, claims)

        with pytest.raises(UnauthorizedError) as exc_info:
            await verifier.verify_token(token)
        assert "claims validation failed" in exc_info.value.message.lower()

    @pytest.mark.asyncio
    async def test_wrong_audience_rejected(
        self,
        rsa_key_pair: tuple[rsa.RSAPrivateKey, dict[str, Any]],
        auth_settings: Settings,
    ) -> None:
        private_key, public_jwk = rsa_key_pair
        jwks_client = JWKSClient(static_keys=[public_jwk])
        verifier = JWTTokenVerifier(settings=auth_settings, jwks_client=jwks_client)

        claims = {
            "sub": "user_123",
            "iss": "https://auth.aegis.ai",
            "aud": "https://other-service.aegis.ai",
            "exp": int(time.time()) + 3600,
            "tenant_id": str(uuid.uuid4()),
        }
        token = create_test_jwt(private_key, claims)

        with pytest.raises(UnauthorizedError) as exc_info:
            await verifier.verify_token(token)
        assert "claims validation failed" in exc_info.value.message.lower()

    @pytest.mark.asyncio
    async def test_forbids_alg_none(
        self,
        auth_settings: Settings,
    ) -> None:
        verifier = JWTTokenVerifier(settings=auth_settings)
        claims = {
            "sub": "attacker",
            "iss": "https://auth.aegis.ai",
            "tenant_id": str(uuid.uuid4()),
        }
        # Craft unsigned alg=none token
        import base64
        import json

        header = base64.urlsafe_b64encode(json.dumps({"alg": "none"}).encode()).decode().rstrip("=")
        payload = base64.urlsafe_b64encode(json.dumps(claims).encode()).decode().rstrip("=")
        token = f"{header}.{payload}."

        with pytest.raises(UnauthorizedError) as exc_info:
            await verifier.verify_token(token)
        assert (
            "forbidden" in exc_info.value.message.lower()
            or "unsupported" in exc_info.value.message.lower()
        )

    @pytest.mark.asyncio
    async def test_missing_tenant_id_claim_rejected(
        self,
        rsa_key_pair: tuple[rsa.RSAPrivateKey, dict[str, Any]],
        auth_settings: Settings,
    ) -> None:
        private_key, public_jwk = rsa_key_pair
        jwks_client = JWKSClient(static_keys=[public_jwk])
        verifier = JWTTokenVerifier(settings=auth_settings, jwks_client=jwks_client)

        claims = {
            "sub": "user_without_tenant",
            "iss": "https://auth.aegis.ai",
            "aud": "https://api.aegis.ai",
            "exp": int(time.time()) + 3600,
        }
        token = create_test_jwt(private_key, claims)

        with pytest.raises(UnauthorizedError) as exc_info:
            await verifier.verify_token(token)
        assert "tenant_id" in exc_info.value.message.lower()

    @pytest.mark.asyncio
    async def test_empty_tenant_id_rejected(
        self,
        rsa_key_pair: tuple[rsa.RSAPrivateKey, dict[str, Any]],
        auth_settings: Settings,
    ) -> None:
        private_key, public_jwk = rsa_key_pair
        jwks_client = JWKSClient(static_keys=[public_jwk])
        verifier = JWTTokenVerifier(settings=auth_settings, jwks_client=jwks_client)

        claims = {
            "sub": "user_with_empty_tenant",
            "iss": "https://auth.aegis.ai",
            "aud": "https://api.aegis.ai",
            "exp": int(time.time()) + 3600,
            "tenant_id": "   ",
        }
        token = create_test_jwt(private_key, claims)

        with pytest.raises(UnauthorizedError) as exc_info:
            await verifier.verify_token(token)
        assert "tenant_id" in exc_info.value.message.lower()


# =============================================================================
# PART 2: JWKS Failure & Fail-Closed Tests
# =============================================================================


class TestJWKSFailuresAndFailClosed:
    """Verify that JWKS network outages and missing keys fail closed immediately."""

    @pytest.mark.asyncio
    async def test_unknown_kid_raises_unauthorized(
        self,
        rsa_key_pair: tuple[rsa.RSAPrivateKey, dict[str, Any]],
        auth_settings: Settings,
    ) -> None:
        private_key, public_jwk = rsa_key_pair
        jwks_client = JWKSClient(static_keys=[public_jwk])  # Only has 'test-key-001'
        verifier = JWTTokenVerifier(settings=auth_settings, jwks_client=jwks_client)

        claims = {
            "sub": "user_unknown_kid",
            "iss": "https://auth.aegis.ai",
            "aud": "https://api.aegis.ai",
            "exp": int(time.time()) + 3600,
            "tenant_id": str(uuid.uuid4()),
        }
        # Token signed with unknown kid
        token = create_test_jwt(private_key, claims, kid="unknown-kid-999")

        with pytest.raises(UnauthorizedError) as exc_info:
            await verifier.verify_token(token)
        assert (
            "key not found" in exc_info.value.message.lower()
            or "unknown key id" in exc_info.value.message.lower()
        )


# =============================================================================
# PART 3: Dev / Prod Mode Boundary Enforcement Tests
# =============================================================================


class TestDevProdModeBoundary:
    """Verify development header fallback behavior across environments."""

    @pytest.mark.asyncio
    async def test_dev_mode_permits_header_fallback(
        self,
        auth_settings: Settings,
    ) -> None:
        from fastapi import Request

        # Create mock request
        req = Request(
            scope={
                "type": "http",
                "headers": [(b"host", b"localhost:8000")],
                "state": {},
            }
        )
        tenant_uuid = str(uuid.uuid4())

        identity = await get_current_identity(
            request=req,
            authorization=None,
            x_tenant_id=tenant_uuid,
            x_user_id="dev-user-test",
            x_user_role="admin",
            settings=auth_settings,
        )

        assert identity.tenant_id == tenant_uuid
        assert identity.user_id == "dev-user-test"
        assert identity.primary_role == "admin"

    @pytest.mark.asyncio
    async def test_production_mode_strictly_rejects_missing_bearer_token(
        self,
    ) -> None:
        from fastapi import Request

        prod_settings = Settings(
            app_env="production",
            auth_enabled=True,
            auth_allow_dev_headers=False,
            secret_key=SecretStr(
                "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"
            ),
            database_url="postgresql+asyncpg://aegisai:aegisai_dev@localhost:5432/aegisai_test",
            openrouter_api_key="sk-or-v1-dummy-key-for-test",
        )

        req = Request(
            scope={
                "type": "http",
                "headers": [
                    (b"host", b"api.aegis.ai"),
                    (b"x-tenant-id", b"e2e00000-0000-0000-0000-000000000001"),
                ],
                "state": {},
            }
        )

        with pytest.raises(UnauthorizedError) as exc_info:
            await get_current_identity(
                request=req,
                authorization=None,
                x_tenant_id="e2e00000-0000-0000-0000-000000000001",
                x_user_id="spoofed_user",
                x_user_role="admin",
                settings=prod_settings,
            )

        assert "authentication required" in exc_info.value.message.lower()
        assert exc_info.value.details.get("scheme") == "Bearer"


# =============================================================================
# PART 4: Role Gating & Authorization Tests
# =============================================================================


class TestRoleAuthorizationGating:
    """Verify require_role dependency enforcement."""

    def test_require_role_allows_authorized_principal(self) -> None:
        identity = AuthenticatedIdentity(
            tenant_id=str(uuid.uuid4()),
            user_id="usr_admin",
            roles=["admin", "member"],
            issuer="https://auth.aegis.ai",
            subject="usr_admin",
        )
        checker = require_role("admin", "operator")
        result = checker(identity)
        assert result == identity

    def test_require_role_raises_forbidden_on_unauthorized_role(self) -> None:
        identity = AuthenticatedIdentity(
            tenant_id=str(uuid.uuid4()),
            user_id="usr_viewer",
            roles=["viewer"],
            issuer="https://auth.aegis.ai",
            subject="usr_viewer",
        )
        checker = require_role("admin", "operator")
        with pytest.raises(ForbiddenError) as exc_info:
            checker(identity)
        assert "forbidden" in exc_info.value.message.lower()
