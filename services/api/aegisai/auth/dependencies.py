"""
AegisAI — Authentication FastAPI Dependencies

Provides dependency injection for AuthenticatedIdentity across protected API routes.
Enforces OAuth2/OIDC JWT verification with strict production isolation against dev headers.
"""

from __future__ import annotations

import uuid
from collections.abc import Callable
from typing import Annotated

from fastapi import Depends, Header, Request

from aegisai.auth.identity import AuthenticatedIdentity
from aegisai.auth.verifier import JWTTokenVerifier
from aegisai.config import Settings, get_settings
from aegisai.errors import BadRequestError, ForbiddenError, UnauthorizedError
from aegisai.logging import get_logger

logger = get_logger(__name__)

DEFAULT_DEV_TENANT_ID = "e2e00000-0000-0000-0000-000000000001"
VALID_USER_ROLES = frozenset({"member", "admin", "viewer", "operator"})

# Singleton verifier cache
_verifier_instance: JWTTokenVerifier | None = None


def get_jwt_verifier(
    settings: Annotated[Settings, Depends(get_settings)],
) -> JWTTokenVerifier:
    """Return or initialize the singleton JWT token verifier."""
    global _verifier_instance  # noqa: PLW0603
    if _verifier_instance is None or _verifier_instance.settings != settings:
        _verifier_instance = JWTTokenVerifier(settings=settings)
    return _verifier_instance


async def get_current_identity(
    request: Request,
    authorization: Annotated[str | None, Header(alias="Authorization")] = None,
    x_tenant_id: Annotated[str | None, Header(alias="X-Tenant-ID")] = None,
    x_user_id: Annotated[str | None, Header(alias="X-User-ID")] = None,
    x_user_role: Annotated[str | None, Header(alias="X-User-Role")] = None,
    settings: Annotated[Settings, Depends(get_settings)] = None,  # type: ignore[assignment]
    verifier: Annotated[JWTTokenVerifier, Depends(get_jwt_verifier)] = None,  # type: ignore[assignment]
) -> AuthenticatedIdentity:
    """Extract and authenticate the principal from the Authorization header or dev fallback.

    Enforcement Rules:
    1. If Authorization header is provided: MUST be a valid 'Bearer <JWT>' token verified
       against JWKS or HMAC secret.
    2. If Authorization header is absent:
       - In 'production' (or when auth_allow_dev_headers=False): STRICTLY REJECT with 401.
       - In 'development' AND auth_allow_dev_headers=True: Allow explicit X-Tenant-ID / X-User-Role
         headers to populate development AuthenticatedIdentity for local testing ergonomics.
    """
    cfg = settings or get_settings()
    token_verifier = verifier or get_jwt_verifier(cfg)

    # 1. Check for Bearer token in Authorization header
    if authorization is not None and authorization.strip():
        parts = authorization.strip().split(maxsplit=1)
        if len(parts) != 2 or parts[0].lower() != "bearer":
            logger.warning("auth_failed_invalid_authorization_header_scheme")
            raise UnauthorizedError(
                "Invalid Authorization header format. Expected 'Bearer <token>'.",
                details={"scheme": "Bearer"},
            )
        token = parts[1].strip()
        return await token_verifier.verify_token(token)

    # 2. Check if development header fallback is permitted
    if cfg.is_development and cfg.auth_allow_dev_headers:
        # Development identity context fallback
        if x_tenant_id is not None:
            cleaned_tenant_id = x_tenant_id.strip()
            if not cleaned_tenant_id:
                raise BadRequestError("X-Tenant-ID header cannot be empty.")
            try:
                validated_tenant_id = str(uuid.UUID(cleaned_tenant_id))
            except ValueError as err:
                raise BadRequestError(
                    f"Invalid X-Tenant-ID header '{x_tenant_id}': must be a valid UUID format."
                ) from err
        else:
            validated_tenant_id = DEFAULT_DEV_TENANT_ID

        user_role = "member"
        if x_user_role is not None:
            cleaned_role = x_user_role.strip().lower()
            if cleaned_role not in VALID_USER_ROLES:
                roles_list = sorted(VALID_USER_ROLES)
                raise BadRequestError(
                    f"Invalid X-User-Role '{x_user_role}': must be one of {roles_list}."
                )
            user_role = cleaned_role

        user_id = x_user_id.strip() if x_user_id and x_user_id.strip() else "dev-user-001"

        logger.debug(
            "auth_dev_header_fallback_used",
            tenant_id=validated_tenant_id,
            user_id=user_id,
            role=user_role,
        )

        return AuthenticatedIdentity(
            tenant_id=validated_tenant_id,
            user_id=user_id,
            roles=[user_role],
            issuer="https://dev.aegis.local",
            subject=user_id,
            claims={"dev_mode": True},
        )

    # 3. In production or when dev headers are disabled, missing token is an immediate 401
    logger.warning("auth_failed_missing_bearer_token_in_production", app_env=cfg.app_env)
    raise UnauthorizedError(
        "Authentication required: missing Bearer token.",
        details={"scheme": "Bearer"},
    )


def require_role(*required_roles: str) -> Callable[..., AuthenticatedIdentity]:
    """Dependency factory enforcing that identity holds at least one required role."""

    def _role_checker(
        identity: Annotated[AuthenticatedIdentity, Depends(get_current_identity)],
    ) -> AuthenticatedIdentity:
        if not identity.has_role(*required_roles):
            logger.warning(
                "auth_forbidden_insufficient_role",
                user_id=identity.user_id,
                user_roles=identity.roles,
                required_roles=list(required_roles),
            )
            raise ForbiddenError(
                f"Forbidden: action requires one of the following roles: {list(required_roles)}."
            )
        return identity

    return _role_checker
