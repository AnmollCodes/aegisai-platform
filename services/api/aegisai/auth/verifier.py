"""
AegisAI — JWT Token Verifier

Validates OAuth2/OIDC JWT tokens using JWKS public keys or HMAC symmetric secrets.
Enforces issuer, audience, expiration, algorithm restrictions, and tenant claims.
"""

from __future__ import annotations

from typing import Any

from jose import jwk, jwt
from jose.exceptions import ExpiredSignatureError, JWTClaimsError, JWTError

from aegisai.auth.identity import AuthenticatedIdentity
from aegisai.auth.jwks import JWKSClient
from aegisai.config import Settings
from aegisai.errors import UnauthorizedError
from aegisai.logging import get_logger

logger = get_logger(__name__)

FORBIDDEN_ALGORITHMS = frozenset({"none", "NONE", "None"})


class JWTTokenVerifier:
    """Production-grade JWT Token Verifier.

    Security Guarantees:
    - Never decodes payloads without signature verification.
    - Rejects 'none' algorithm and unapproved algorithms.
    - Strict expiration, issuer, and audience validation.
    - Extracts trusted tenant_id and roles from claims.
    - Never logs token secrets or sensitive headers.
    """

    def __init__(
        self,
        settings: Settings,
        jwks_client: JWKSClient | None = None,
    ) -> None:
        self.settings = settings
        self.jwks_client = jwks_client or JWKSClient(
            jwks_url=settings.jwt_jwks_url,
            cache_ttl_seconds=settings.jwt_jwks_cache_ttl_seconds,
        )
        self.allowed_algorithms = [a.upper() for a in settings.jwt_algorithms]

    async def verify_token(self, token: str) -> AuthenticatedIdentity:
        """Verify the raw JWT string and return the trusted AuthenticatedIdentity."""
        clean_token = token.strip()
        if not clean_token:
            logger.warning("auth_failed_empty_token")
            raise UnauthorizedError("Missing or empty authentication token.")

        # 1. Inspect header to get key ID (kid) and algorithm (alg)
        try:
            unverified_headers = jwt.get_unverified_header(clean_token)
        except JWTError as err:
            logger.warning("auth_failed_unparseable_headers")
            raise UnauthorizedError("Malformed token: header could not be decoded.") from err

        alg = unverified_headers.get("alg")
        if (
            not alg
            or alg.upper() in FORBIDDEN_ALGORITHMS
            or alg.upper() not in self.allowed_algorithms
        ):
            logger.warning("auth_failed_forbidden_algorithm", alg=alg)
            raise UnauthorizedError(f"Unsupported or forbidden token algorithm '{alg}'.")

        kid = unverified_headers.get("kid")

        # 2. Retrieve verification key based on algorithm family
        key_material: Any
        if alg.upper().startswith("HS"):
            # Symmetric HMAC secret key
            key_material = self.settings.secret_key.get_secret_value()
        else:
            # Asymmetric RSA/EC key from JWKS
            key_dict = await self.jwks_client.get_key(kid)
            try:
                key_material = jwk.construct(key_dict, algorithm=alg)
            except Exception as err:
                logger.warning("auth_failed_key_construction", kid=kid, error=str(err))
                raise UnauthorizedError(
                    "Failed to construct public key from identity provider JWK."
                ) from err

        # 3. Cryptographically verify signature and claims
        decode_options = {
            "verify_signature": True,
            "verify_exp": True,
            "verify_nbf": True,
            "verify_iat": True,
            "verify_aud": bool(self.settings.jwt_audience),
            "verify_iss": bool(self.settings.jwt_issuer),
        }

        try:
            payload = jwt.decode(
                clean_token,
                key_material,
                algorithms=[alg],
                issuer=self.settings.jwt_issuer if self.settings.jwt_issuer else None,
                audience=self.settings.jwt_audience if self.settings.jwt_audience else None,
                options=decode_options,
            )
        except ExpiredSignatureError as err:
            logger.warning("auth_failed_token_expired")
            raise UnauthorizedError("Token has expired.") from err
        except JWTClaimsError as err:
            logger.warning("auth_failed_invalid_claims", error=str(err))
            raise UnauthorizedError(
                "Token claims validation failed (invalid issuer, audience, or date)."
            ) from err
        except JWTError as err:
            logger.warning("auth_failed_signature_or_format", error=str(err))
            raise UnauthorizedError("Invalid token signature or formatting.") from err
        except Exception as err:
            logger.error("auth_unexpected_decode_failure", error=str(err))
            raise UnauthorizedError("Authentication failed.") from err

        # 4. Extract required claims
        subject = payload.get("sub")
        if not subject or not str(subject).strip():
            logger.warning("auth_failed_missing_sub")
            raise UnauthorizedError("Token is missing required 'sub' (subject) claim.")

        # Extract tenant_id from standard or custom claims
        raw_tenant_id = (
            payload.get("tenant_id")
            or payload.get("https://aegis.ai/tenant_id")
            or payload.get("org_id")
            or payload.get("tenant")
        )
        if not raw_tenant_id or not str(raw_tenant_id).strip():
            logger.warning("auth_failed_missing_tenant_id", sub=subject)
            raise UnauthorizedError("Token is missing required 'tenant_id' claim.")

        # Extract roles from claims
        raw_roles = (
            payload.get("roles")
            or payload.get("https://aegis.ai/roles")
            or payload.get("role")
            or ["member"]
        )
        if isinstance(raw_roles, str):
            roles = [r.strip() for r in raw_roles.split(",") if r.strip()]
        elif isinstance(raw_roles, list):
            roles = [str(r).strip() for r in raw_roles if str(r).strip()]
        else:
            roles = ["member"]

        # 5. Build verified AuthenticatedIdentity
        try:
            identity = AuthenticatedIdentity(
                tenant_id=str(raw_tenant_id),
                user_id=str(subject),
                roles=roles,
                issuer=payload.get("iss", self.settings.jwt_issuer or "unknown_issuer"),
                subject=str(subject),
                audience=payload.get("aud") if isinstance(payload.get("aud"), str) else None,
                token_id=payload.get("jti"),
                claims=payload,
            )
        except ValueError as err:
            logger.warning("auth_failed_identity_schema_validation", error=str(err))
            raise UnauthorizedError(f"Invalid claims schema in token: {err}") from err

        logger.info(
            "auth_verification_succeeded",
            tenant_id=identity.tenant_id,
            user_id=identity.user_id,
            primary_role=identity.primary_role,
        )
        return identity
