"""
AegisAI — FastAPI Application Factory

This module creates and configures the FastAPI application.
It is the entry point for uvicorn.

Architecture:
- Settings are validated at startup (not at import time)
- Database and Redis are initialized in the lifespan context manager
- Middleware is applied in the correct order
- Exception handlers normalize all errors to the standard JSON format
- All routers are mounted under their correct prefixes

Usage:
    uvicorn aegisai.main:app --host 0.0.0.0 --port 8000 --reload
"""

from __future__ import annotations

import time
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware

from aegisai.cache import close_redis, init_redis
from aegisai.config import validate_settings_or_exit
from aegisai.database.connection import close_db, init_db
from aegisai.errors import (
    AegisAIError,
    aegisai_error_handler,
    fastapi_validation_error_handler,
    unhandled_error_handler,
)
from aegisai.logging import configure_logging, get_logger
from aegisai.middleware import RequestIDMiddleware, RequestLoggingMiddleware
from aegisai.rag.factory import create_rag_pipeline
from aegisai.rag.pipeline import RAGPipeline
from aegisai.routers import health as health_router
from aegisai.security_headers import SecurityHeadersMiddleware

# Logger is module-level — it will be configured properly by configure_logging()
# before it's used (logging setup happens in lifespan, before requests arrive)
logger = get_logger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    """Application lifespan: startup → yield → shutdown.

    Startup:
    1. Validate all required configuration (exit with clear error if invalid)
    2. Configure structured logging
    3. Initialize database connection pool
    4. Initialize Redis connection
    5. Construct RAG pipeline and store on app.state.rag_pipeline
    6. Log successful startup with duration telemetry

    Shutdown:
    7. Close RAG pipeline resources (provider executors)
    8. Close database connections
    9. Close Redis connections
    """
    # ── Startup ──────────────────────────────────────────────────────────────
    startup_start = time.perf_counter()
    settings = validate_settings_or_exit()

    # Configure logging first so all subsequent startup logs are structured
    configure_logging(
        log_level=settings.log_level,
        is_production=settings.is_production,
    )

    logger.info(
        "aegisai_starting",
        environment=settings.app_env,
        log_level=settings.log_level,
        primary_model=settings.primary_model,
    )

    # 1. Initialize database
    try:
        init_db(
            database_url=settings.database_url_str,
            pool_size=settings.db_pool_size,
            max_overflow=settings.db_max_overflow,
            pool_timeout=settings.db_pool_timeout,
            pool_recycle=settings.db_pool_recycle,
        )
    except Exception as exc:
        logger.critical("database_initialization_failed", error=str(exc))
        raise

    # 2. Initialize Redis
    try:
        init_redis(redis_url=settings.redis_url_str)
    except Exception as exc:
        logger.warning("redis_initialization_failed", error=str(exc))

    # 3. Construct RAG pipeline and attach to app.state
    try:
        pipeline = create_rag_pipeline(settings)
        app.state.rag_pipeline = pipeline
    except Exception as exc:
        logger.critical("rag_pipeline_initialization_failed", error=str(exc))
        # Partial startup failure: clean up already initialized resources
        await close_db()
        await close_redis()
        raise

    # 4. Construct Agent Service and attach to app.state
    try:
        from aegisai.agent.authorization import DefaultToolAuthorizer
        from aegisai.agent.engine import AgentExecutionEngine
        from aegisai.agent.executor import ToolExecutor
        from aegisai.agent.registry import ToolRegistry
        from aegisai.agent.service import AgentService
        from aegisai.agent.tools.calculator import CalculateTool
        from aegisai.agent.tools.rag import SearchKnowledgeTool
        from aegisai.database.connection import get_session_factory
        from aegisai.models.gateway import ModelGateway

        registry = ToolRegistry()
        registry.register(SearchKnowledgeTool(rag_pipeline=pipeline))
        registry.register(CalculateTool())

        authorizer = DefaultToolAuthorizer()
        executor = ToolExecutor(registry=registry, authorizer=authorizer)

        model_gateway = ModelGateway(settings=settings)
        engine = AgentExecutionEngine(
            model_gateway=model_gateway,
            registry=registry,
            authorizer=authorizer,
            executor=executor,
        )
        agent_service = AgentService(
            engine=engine,
            session_factory=get_session_factory(),
            lease_timeout_seconds=settings.agent_run_lease_timeout_seconds,
        )
        app.state.agent_service = agent_service
    except Exception as exc:
        logger.warning("agent_service_initialization_deferred", error=str(exc))

    # 5. Initialize LLMOps Collector and attach to app.state
    if settings.llmops_enabled:
        try:
            from aegisai.database.connection import get_session_factory
            from aegisai.llmops.collector import LLMOpsCollector
            from aegisai.llmops.privacy import TelemetryHasher, TelemetryPrivacyNormalizer

            hasher = TelemetryHasher(
                platform_hmac_secret=settings.llmops_hmac_secret.get_secret_value().encode("utf-8")
                if settings.llmops_hmac_secret
                else None
            )
            normalizer = TelemetryPrivacyNormalizer(hasher=hasher)
            collector = LLMOpsCollector(
                session_factory=get_session_factory(),
                privacy_normalizer=normalizer,
                buffer_max_size=settings.llmops_buffer_max_size,
                batch_size=settings.llmops_batch_size,
                flush_interval_seconds=settings.llmops_flush_interval_seconds,
                max_retries=settings.llmops_max_retries,
                capture_raw_payloads=settings.llmops_capture_raw_payloads,
            )
            await collector.start()
            app.state.llmops_collector = collector
        except Exception as exc:
            logger.warning("llmops_collector_initialization_failed", error=str(exc))

    startup_duration_ms = int((time.perf_counter() - startup_start) * 1000)
    logger.info(
        "aegisai_ready",
        host=settings.api_host,
        port=settings.api_port,
        startup_duration_ms=startup_duration_ms,
    )

    yield  # ── Application is running ────────────────────────────────────────

    # ── Shutdown ─────────────────────────────────────────────────────────────
    shutdown_start = time.perf_counter()
    logger.info("aegisai_shutting_down")

    # 0. Flush and stop LLMOps Collector
    collector_obj = getattr(app.state, "llmops_collector", None)
    if collector_obj is not None:
        try:
            await collector_obj.stop(timeout_seconds=5.0)
        except Exception as exc:
            logger.error("llmops_collector_cleanup_failed", error=str(exc))
        app.state.llmops_collector = None

    # 1. Release RAG pipeline resources
    pipeline_obj: RAGPipeline | None = getattr(app.state, "rag_pipeline", None)
    if pipeline_obj is not None:
        try:
            await pipeline_obj.close()
        except Exception as exc:
            logger.error("rag_pipeline_cleanup_failed", error=str(exc))
        app.state.rag_pipeline = None

    # 2. Close database connections
    try:
        await close_db()
    except Exception as exc:
        logger.error("database_cleanup_failed", error=str(exc))

    # 3. Close Redis connections
    try:
        await close_redis()
    except Exception as exc:
        logger.error("redis_cleanup_failed", error=str(exc))

    shutdown_duration_ms = int((time.perf_counter() - shutdown_start) * 1000)
    logger.info("aegisai_stopped", shutdown_duration_ms=shutdown_duration_ms)


def create_app() -> FastAPI:
    """Create and configure the FastAPI application.

    Returns:
        Configured FastAPI instance ready for use with uvicorn.
    """
    # Read settings at app creation time for FastAPI metadata
    # (don't use validate_settings_or_exit here — that runs in lifespan)
    from aegisai.config import get_settings

    try:
        settings = get_settings()
        docs_url = None if settings.is_production else "/docs"
        redoc_url = None if settings.is_production else "/redoc"
        # Gate OpenAPI schema in production: unauthenticated callers must not
        # be able to enumerate the full API surface.
        openapi_url = None if settings.is_production else "/openapi.json"
        is_prod = settings.is_production
    except Exception:
        # Settings may not be loaded yet at import time; use safe defaults
        docs_url = "/docs"
        redoc_url = "/redoc"
        openapi_url = "/openapi.json"
        is_prod = False

    app = FastAPI(
        title="AegisAI API",
        description=(
            "AegisAI Enterprise Agent Intelligence Platform.\n\n"
            "Provides RAG, agent execution, guardrails, evaluation, and LLMOps."
        ),
        version="0.1.0",
        docs_url=docs_url,
        redoc_url=redoc_url,
        openapi_url=openapi_url,
        lifespan=lifespan,
    )

    # ── CORS ─────────────────────────────────────────────────────────────────
    try:
        from aegisai.config import get_settings as _gs

        _settings = _gs()
        allowed_origins = _settings.allowed_origins
    except Exception:
        allowed_origins = ["http://localhost:3000"]

    app.add_middleware(
        CORSMiddleware,
        allow_origins=allowed_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
        expose_headers=["X-Request-ID", "X-Trace-ID"],
    )

    # ── Custom middleware ─────────────────────────────────────────────────────
    # Applied outermost-last: RequestIDMiddleware runs first on ingress.
    # SecurityHeadersMiddleware is added last so it wraps everything —
    # headers are injected even on error responses from inner middleware.
    app.add_middleware(SecurityHeadersMiddleware, is_production=is_prod)
    app.add_middleware(RequestLoggingMiddleware)
    app.add_middleware(RequestIDMiddleware)

    # ── Exception handlers ────────────────────────────────────────────────────
    app.add_exception_handler(AegisAIError, aegisai_error_handler)  # type: ignore[arg-type]
    app.add_exception_handler(RequestValidationError, fastapi_validation_error_handler)
    app.add_exception_handler(Exception, unhandled_error_handler)

    # ── Routers ──────────────────────────────────────────────────────────────
    # Root-level health endpoints (for Docker health checks)
    app.include_router(health_router.router)

    # Versioned API router
    from fastapi import APIRouter

    from aegisai.routers.api_v1 import agents as agents_router
    from aegisai.routers.api_v1 import llmops as llmops_router
    from aegisai.routers.api_v1 import rag as rag_router
    from aegisai.routers.api_v1 import training as training_router

    api_v1 = APIRouter(prefix="/api/v1")
    api_v1.include_router(health_router.router)
    api_v1.include_router(rag_router.router)
    api_v1.include_router(agents_router.router)
    api_v1.include_router(llmops_router.router)
    api_v1.include_router(training_router.router)
    app.include_router(api_v1)

    logger.info("aegisai_app_created", routes=len(app.routes))
    return app


# Module-level app instance — used by uvicorn
app = create_app()
