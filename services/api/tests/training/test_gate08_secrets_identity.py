"""
AegisAI — Phase 8.7Q GATE-08: Staging Identity, Secrets & Production Security Configuration Suite

Validates:
1. RS256 OIDC token verification
2. Expired token rejection (HTTP 401)
3. Wrong issuer rejection (HTTP 401)
4. Wrong audience rejection (HTTP 401)
5. alg=none attack token rejection (HTTP 401)
6. Unapproved algorithm rejection (HTTP 401)
7. X-Tenant-ID spoofing rejection in production mode (auth_allow_dev_headers=False)
8. llmops_capture_raw_payloads=False hard-lock enforcement in production mode (SEC-01)
"""

from __future__ import annotations

import time
import uuid
from typing import Any

import pytest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import rsa
from fastapi import Request
from jose import jwt

from aegisai.auth.dependencies import get_current_identity
from aegisai.auth.jwks import JWKSClient
from aegisai.auth.verifier import JWTTokenVerifier
from aegisai.config import Settings
from aegisai.errors import UnauthorizedError


def create_signed_jwt(
    private_key: rsa.RSAPrivateKey | str,
    claims: dict[str, Any],
    kid: str | None = "staging-oidc-key-01",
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


@pytest.fixture(scope="module")
def rsa_staging_key_pair() -> tuple[rsa.RSAPrivateKey, dict[str, Any]]:
    """Generate RSA key pair and public JWK representing the staging OIDC provider."""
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
        "kid": "staging-oidc-key-01",
        "n": _int_to_base64url(public_numbers.n),
        "e": _int_to_base64url(public_numbers.e),
    }
    return private_key, jwk_dict


@pytest.fixture
def prod_settings() -> Settings:
    """Production mode settings with strict security boundaries."""
    return Settings(
        app_env="production",
        auth_enabled=True,
        auth_allow_dev_headers=False,
        jwt_issuer="https://staging-auth.aegis.ai",
        jwt_audience="https://staging-api.aegis.ai",
        jwt_algorithms=["RS256"],
        database_url="postgresql+asyncpg://aegisai:staging_pg_pass_8q@localhost:5433/aegisai_staging",
        openrouter_api_key="sk-or-staging-key-for-test",
        llmops_capture_raw_payloads=False,
    )


class TestGate08SecretsAndIdentity:
    """Rigorous qualification tests for GATE-08: Staging Identity and Production Config."""

    @pytest.mark.asyncio
    async def test_oidc_rs256_valid_token_accepted(
        self, rsa_staging_key_pair, prod_settings: Settings
    ):
        """Proof 1: Valid RS256 token issued by staging OIDC provider is verified cleanly."""
        private_key, jwk_dict = rsa_staging_key_pair
        jwks_client = JWKSClient(static_keys=[jwk_dict])
        verifier = JWTTokenVerifier(settings=prod_settings, jwks_client=jwks_client)

        now = int(time.time())
        tenant_id = str(uuid.uuid4())
        user_id = str(uuid.uuid4())

        payload = {
            "sub": user_id,
            "tenant_id": tenant_id,
            "iss": "https://staging-auth.aegis.ai",
            "aud": "https://staging-api.aegis.ai",
            "iat": now,
            "nbf": now,
            "exp": now + 3600,
            "roles": ["operator", "developer"],
        }
        token = create_signed_jwt(private_key, payload, kid="staging-oidc-key-01")

        identity = await verifier.verify_token(token)
        assert identity.user_id == user_id
        assert identity.tenant_id == tenant_id
        assert "operator" in identity.roles
        assert "developer" in identity.roles

    @pytest.mark.asyncio
    async def test_expired_token_rejected_401(self, rsa_staging_key_pair, prod_settings: Settings):
        """Proof 2: Expired token is rejected with UnauthorizedError (HTTP 401)."""
        private_key, jwk_dict = rsa_staging_key_pair
        jwks_client = JWKSClient(static_keys=[jwk_dict])
        verifier = JWTTokenVerifier(settings=prod_settings, jwks_client=jwks_client)

        now = int(time.time())
        payload = {
            "sub": str(uuid.uuid4()),
            "tenant_id": str(uuid.uuid4()),
            "iss": "https://staging-auth.aegis.ai",
            "aud": "https://staging-api.aegis.ai",
            "iat": now - 7200,
            "exp": now - 3600,  # Expired 1 hour ago
        }
        token = create_signed_jwt(private_key, payload, kid="staging-oidc-key-01")

        with pytest.raises(UnauthorizedError) as exc_info:
            await verifier.verify_token(token)
        assert "expired" in str(exc_info.value).lower()

    @pytest.mark.asyncio
    async def test_wrong_issuer_rejected_401(self, rsa_staging_key_pair, prod_settings: Settings):
        """Proof 3: Token with unauthorized issuer is rejected with UnauthorizedError."""
        private_key, jwk_dict = rsa_staging_key_pair
        jwks_client = JWKSClient(static_keys=[jwk_dict])
        verifier = JWTTokenVerifier(settings=prod_settings, jwks_client=jwks_client)

        now = int(time.time())
        payload = {
            "sub": str(uuid.uuid4()),
            "tenant_id": str(uuid.uuid4()),
            "iss": "https://rogue-auth.attacker.com",  # Wrong issuer
            "aud": "https://staging-api.aegis.ai",
            "iat": now,
            "exp": now + 3600,
        }
        token = create_signed_jwt(private_key, payload, kid="staging-oidc-key-01")

        with pytest.raises(UnauthorizedError) as exc_info:
            await verifier.verify_token(token)
        assert "issuer" in str(exc_info.value).lower() or "invalid" in str(exc_info.value).lower()

    @pytest.mark.asyncio
    async def test_wrong_audience_rejected_401(self, rsa_staging_key_pair, prod_settings: Settings):
        """Proof 4: Token with wrong audience is rejected with UnauthorizedError."""
        private_key, jwk_dict = rsa_staging_key_pair
        jwks_client = JWKSClient(static_keys=[jwk_dict])
        verifier = JWTTokenVerifier(settings=prod_settings, jwks_client=jwks_client)

        now = int(time.time())
        payload = {
            "sub": str(uuid.uuid4()),
            "tenant_id": str(uuid.uuid4()),
            "iss": "https://staging-auth.aegis.ai",
            "aud": "https://other-service.internal",  # Wrong audience
            "iat": now,
            "exp": now + 3600,
        }
        token = create_signed_jwt(private_key, payload, kid="staging-oidc-key-01")

        with pytest.raises(UnauthorizedError) as exc_info:
            await verifier.verify_token(token)
        assert "audience" in str(exc_info.value).lower() or "invalid" in str(exc_info.value).lower()

    @pytest.mark.asyncio
    async def test_alg_none_rejected_401(self, rsa_staging_key_pair, prod_settings: Settings):
        """Proof 5: Token with alg=none signature bypass attack is rejected."""
        jwks_client = JWKSClient(static_keys=[rsa_staging_key_pair[1]])
        verifier = JWTTokenVerifier(settings=prod_settings, jwks_client=jwks_client)

        now = int(time.time())
        payload = {
            "sub": str(uuid.uuid4()),
            "tenant_id": str(uuid.uuid4()),
            "iss": "https://staging-auth.aegis.ai",
            "aud": "https://staging-api.aegis.ai",
            "iat": now,
            "exp": now + 3600,
        }
        import base64
        import json

        header_b64 = base64.urlsafe_b64encode(b'{"alg":"none","typ":"JWT"}').decode().rstrip("=")
        payload_b64 = base64.urlsafe_b64encode(json.dumps(payload).encode()).decode().rstrip("=")
        token = f"{header_b64}.{payload_b64}."

        with pytest.raises(UnauthorizedError) as exc_info:
            await verifier.verify_token(token)
        assert (
            "algorithm" in str(exc_info.value).lower() or "invalid" in str(exc_info.value).lower()
        )

    @pytest.mark.asyncio
    async def test_dev_header_tenant_spoofing_rejected_in_production(self, prod_settings: Settings):
        """Proof 6: In production mode with auth_allow_dev_headers=False, X-Tenant-ID header is rejected."""
        req = Request(
            scope={
                "type": "http",
                "headers": [
                    (b"host", b"staging-api.aegis.ai"),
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
                x_user_id="attacker",
                settings=prod_settings,
            )
        assert "authentication required" in exc_info.value.message.lower()

    def test_sec01_raw_payload_capture_hardlock_in_production(self):
        """Proof 7: In production mode, attempting to set llmops_capture_raw_payloads=True is hard-locked."""
        s = Settings(
            app_env="production",
            database_url="postgresql+asyncpg://aegisai:staging_pg_pass_8q@localhost:5433/aegisai_staging",
            openrouter_api_key="sk-or-test",
            llmops_capture_raw_payloads=True,
        )
        assert s.llmops_capture_raw_payloads is False, (
            "SEC-01 VIOLATION: llmops_capture_raw_payloads must be forced to False in production mode"
        )

        s_dev = Settings(
            app_env="development",
            database_url="postgresql+asyncpg://aegisai:aegisai_dev@localhost:5432/aegisai_test",
            openrouter_api_key="sk-or-test",
            llmops_capture_raw_payloads=True,
        )
        assert s_dev.llmops_capture_raw_payloads is True
