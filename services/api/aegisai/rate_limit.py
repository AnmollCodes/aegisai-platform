"""
AegisAI — Tenant-Aware API Rate Limiter

Implements a sliding-window rate limiter backed by Redis.

Design:
  - Window: 1-minute rolling (configurable via Settings)
  - Key: `rate:{tenant_id}:{endpoint_group}` — tenant-scoped, not IP-scoped,
    because AegisAI is a multi-tenant API and IP-based limiting is defeated by
    shared NAT/proxies and doesn't respect tenant isolation.
  - Redis command: INCR + EXPIRE — atomic increment in a single RTT.
  - Response: RFC 7807-compliant 429 with `Retry-After` and `X-RateLimit-*` headers.
  - Bypass: disabled entirely when `rate_limit_enabled=False` in Settings
    (allows CI environments to run without Redis).

Endpoints are grouped by sensitivity:
  - "write"   : dataset upload, job submission, approval (stricter)
  - "read"    : list, detail, health (more relaxed)
  - "default" : anything not explicitly grouped

Usage (as a FastAPI dependency):
    from aegisai.rate_limit import RateLimiter, EndpointGroup
    from fastapi import Depends

    @router.post("/datasets")
    async def create_dataset(
        _: None = Depends(RateLimiter(group=EndpointGroup.WRITE)),
        ...
    ):
        ...
"""

from __future__ import annotations

import time
from enum import StrEnum
from typing import Any

from fastapi import Depends, HTTPException, Request, status

from aegisai.auth.dependencies import get_current_identity
from aegisai.auth.identity import AuthenticatedIdentity
from aegisai.logging import get_logger

logger = get_logger(__name__)


class EndpointGroup(StrEnum):
    """Endpoint sensitivity group for differential rate limiting."""

    WRITE = "write"
    READ = "read"
    DEFAULT = "default"


def _get_limits(group: EndpointGroup, requests_per_minute: int) -> int:
    """Return the per-minute request limit for the given endpoint group.

    Write endpoints get a stricter limit to prevent abuse of expensive
    operations (uploads, job submissions).

    Args:
        group: The endpoint group enum value.
        requests_per_minute: Base limit from Settings.

    Returns:
        Integer requests-per-minute ceiling for this group.
    """
    multipliers: dict[EndpointGroup, float] = {
        EndpointGroup.WRITE: 0.25,  # 25% of base — most restricted
        EndpointGroup.READ: 2.0,  # 200% of base — more permissive
        EndpointGroup.DEFAULT: 1.0,  # 100% of base
    }
    return max(1, int(requests_per_minute * multipliers[group]))


class RateLimiter:
    """FastAPI dependency for tenant-aware sliding window rate limiting.

    Raises HTTP 429 when the tenant exceeds their limit within the
    current 60-second window. If Redis is unavailable, the limiter
    logs a warning and allows the request through (fail-open) to
    avoid turning a Redis outage into a full API outage.

    Args:
        group: EndpointGroup controlling per-group limit multipliers.
    """

    def __init__(self, group: EndpointGroup = EndpointGroup.DEFAULT) -> None:
        self._group = group

    async def __call__(
        self,
        request: Request,
        identity: AuthenticatedIdentity = Depends(get_current_identity),  # noqa: B008
    ) -> None:
        """Enforce rate limit for the authenticated tenant.

        Args:
            request: FastAPI request (used to access app.state.redis and Settings).
            identity: Verified JWT identity containing tenant_id.

        Raises:
            HTTPException: 429 Too Many Requests when limit exceeded.
        """
        from aegisai.config import get_settings

        settings = get_settings()
        tenant_id = str(identity.tenant_id)

        if not settings.rate_limit_enabled:
            return  # Feature flag off — allow all

        redis_client: Any = getattr(request.app.state, "redis", None)
        if redis_client is None:
            if settings.rate_limit_fail_open:
                # Fail-open: preserve availability over quota enforcement
                logger.warning(
                    "rate_limiter_redis_unavailable_fail_open",
                    tenant_id=tenant_id,
                    group=self._group,
                )
                return
            # Fail-closed: prioritize abuse prevention over availability
            logger.error(
                "rate_limiter_redis_unavailable_fail_closed",
                tenant_id=tenant_id,
                group=self._group,
            )
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail={
                    "error": "rate_limiter_unavailable",
                    "message": (
                        "Rate limiter backend is temporarily unavailable. "
                        "Request rejected per fail-closed policy."
                    ),
                },
                headers={"Retry-After": "5"},
            )

        limit = _get_limits(self._group, settings.rate_limit_requests_per_minute)
        window_seconds = 60
        key = f"rate:{tenant_id}:{self._group}"

        try:
            # INCR is atomic — safe for concurrent requests
            count: int = await redis_client.incr(key)
            if count == 1:
                # First request in this window — set expiry
                await redis_client.expire(key, window_seconds)

            reset_ttl: int = await redis_client.ttl(key)
            reset_at = int(time.time()) + max(reset_ttl, 0)

            if count > limit:
                retry_after = max(reset_ttl, 1)
                logger.warning(
                    "rate_limit_exceeded",
                    tenant_id=tenant_id,
                    group=self._group,
                    count=count,
                    limit=limit,
                    retry_after_seconds=retry_after,
                )
                raise HTTPException(
                    status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                    detail={
                        "error": "rate_limit_exceeded",
                        "message": (
                            f"Rate limit of {limit} requests/minute exceeded for "
                            f"endpoint group '{self._group}'."
                        ),
                        "retry_after_seconds": retry_after,
                        "limit": limit,
                        "window_seconds": window_seconds,
                        "reset_at": reset_at,
                    },
                    headers={
                        "Retry-After": str(retry_after),
                        "X-RateLimit-Limit": str(limit),
                        "X-RateLimit-Remaining": "0",
                        "X-RateLimit-Reset": str(reset_at),
                    },
                )

        except HTTPException:
            raise  # Re-raise 429 or 503 unchanged
        except Exception as exc:
            if settings.rate_limit_fail_open:
                # Redis error — fail-open, log, continue
                logger.error(
                    "rate_limiter_error_fail_open",
                    tenant_id=tenant_id,
                    group=self._group,
                    error=str(exc),
                )
                return
            # Fail-closed — reject request
            logger.error(
                "rate_limiter_error_fail_closed",
                tenant_id=tenant_id,
                group=self._group,
                error=str(exc),
            )
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail={
                    "error": "rate_limiter_error",
                    "message": (
                        "Rate limiter backend encountered an error. "
                        "Request rejected per fail-closed policy."
                    ),
                },
                headers={"Retry-After": "5"},
            ) from exc
