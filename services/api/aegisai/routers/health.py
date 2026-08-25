"""
AegisAI — Health and Readiness Endpoints

Two distinct concepts:
- /health  (liveness)  — Is the process running? Always 200 if process alive.
                         Used by Docker/Kubernetes to decide whether to restart.
- /ready   (readiness) — Are all dependencies available?
                         Returns 503 if postgres or redis is unhealthy.
                         Used by load balancers to decide whether to route traffic.

Both endpoints are also available under /api/v1/ prefix for versioned access.
"""

from __future__ import annotations

from datetime import UTC, datetime
from importlib.metadata import version as pkg_version
from typing import Annotated, Literal

from fastapi import APIRouter, Depends, Request
from pydantic import BaseModel

from aegisai.cache import check_redis_health
from aegisai.config import Settings, get_settings
from aegisai.database.connection import check_database_health
from aegisai.logging import get_logger

logger = get_logger(__name__)

router = APIRouter(tags=["health"])


# ─── Response schemas ─────────────────────────────────────────────────────────


class LivenessResponse(BaseModel):
    """Response body for GET /health."""

    status: Literal["ok"]
    timestamp: datetime
    service: str
    version: str
    environment: str


class DependencyStatus(BaseModel):
    """Status of a single external dependency."""

    status: Literal["ok", "error", "unknown"]
    detail: str | None = None


class ReadinessResponse(BaseModel):
    """Response body for GET /ready."""

    status: Literal["ok", "degraded"]
    timestamp: datetime
    service: str
    dependencies: dict[str, DependencyStatus]
    request_id: str


# ─── Route handlers ───────────────────────────────────────────────────────────


@router.get(
    "/health",
    response_model=LivenessResponse,
    summary="Liveness check",
    description=(
        "Returns 200 if the process is running. "
        "Does NOT check database or Redis. "
        "Used by Docker/K8s to decide whether to restart the container."
    ),
    operation_id="health_liveness",
)
async def health_liveness(
    settings: Annotated[Settings, Depends(get_settings)],
) -> LivenessResponse:
    """Process-level liveness endpoint."""
    try:
        api_version = pkg_version("aegisai-api")
    except Exception:
        api_version = "unknown"

    return LivenessResponse(
        status="ok",
        timestamp=datetime.now(UTC),
        service="aegisai-api",
        version=api_version,
        environment=settings.app_env,
    )


@router.get(
    "/ready",
    response_model=ReadinessResponse,
    summary="Readiness check",
    description=(
        "Returns 200 if all dependencies are healthy (PostgreSQL, Redis). "
        "Returns 503 if any critical dependency is unavailable. "
        "Used by load balancers to route traffic only to healthy instances."
    ),
    operation_id="health_readiness",
)
async def health_readiness(
    request: Request,
    settings: Annotated[Settings, Depends(get_settings)],
) -> ReadinessResponse:
    """Readiness endpoint — checks all external dependencies."""
    request_id: str = getattr(request.state, "request_id", "")

    # Run dependency checks concurrently
    import asyncio

    postgres_result, redis_result = await asyncio.gather(
        check_database_health(),
        check_redis_health(),
        return_exceptions=False,
    )

    rag_pipeline = getattr(request.app.state, "rag_pipeline", None)
    rag_status = (
        DependencyStatus(status="ok")
        if rag_pipeline is not None
        else DependencyStatus(status="error", detail="RAG pipeline not initialized")
    )

    dependencies = {
        "postgres": DependencyStatus(
            status=postgres_result["status"],
            detail=postgres_result.get("detail"),
        ),
        "redis": DependencyStatus(
            status=redis_result["status"],
            detail=redis_result.get("detail"),
        ),
        "rag_pipeline": rag_status,
    }

    all_healthy = all(dep.status == "ok" for dep in dependencies.values())
    overall_status: Literal["ok", "degraded"] = "ok" if all_healthy else "degraded"

    if not all_healthy:
        logger.warning(
            "readiness_check_degraded",
            dependencies={k: v.status for k, v in dependencies.items()},
        )

    response = ReadinessResponse(
        status=overall_status,
        timestamp=datetime.now(UTC),
        service="aegisai-api",
        dependencies=dependencies,
        request_id=request_id,
    )

    # FastAPI doesn't support dynamic status codes with response_model directly,
    # so we return a JSONResponse for 503 cases.
    if not all_healthy:
        from fastapi.responses import JSONResponse

        return JSONResponse(  # type: ignore[return-value]
            status_code=503,
            content=response.model_dump(mode="json"),
        )

    return response
