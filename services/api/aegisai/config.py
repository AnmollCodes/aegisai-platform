"""
AegisAI — Centralized Configuration

All environment variable access goes through this module.
No scattered os.getenv() calls in the codebase.

Required variables are validated at startup; missing required vars cause
a clear error message and exit(1) — never an obscure AttributeError later.
"""

from __future__ import annotations

import sys
from functools import lru_cache
from typing import Any, Literal, Self

from pydantic import (
    AnyUrl,
    Field,
    PostgresDsn,
    RedisDsn,
    SecretStr,
    ValidationError,
    field_validator,
    model_validator,
)
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """AegisAI application configuration.

    All values are loaded from environment variables (or a .env file).
    Sensitive values are typed as SecretStr — they will not appear in
    logs, repr, or str() output.
    """

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",  # Ignore unknown env vars — don't crash
        case_sensitive=False,
    )

    # ─── Application ──────────────────────────────────────────────────────────
    app_env: Literal["development", "staging", "production"] = Field(
        default="development",
        description="Application environment",
    )
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] = Field(
        default="INFO",
        description="Log level",
    )
    api_host: str = Field(default="0.0.0.0", description="API bind host")  # nosec B104: Container ingress bind
    api_port: int = Field(default=8000, description="API bind port")

    # ─── Security & Authentication ────────────────────────────────────────────
    secret_key: SecretStr = Field(
        description="Secret key for JWT signing. Generate: openssl rand -hex 32",
    )
    auth_enabled: bool = Field(
        default=True,
        description="Enable JWT authentication enforcement on protected endpoints",
    )
    auth_allow_dev_headers: bool = Field(
        default=True,
        description="Allow X-Tenant-ID fallback headers in development mode ONLY",
    )
    jwt_issuer: str | None = Field(
        default="https://auth.aegis.ai",
        description="Expected JWT token issuer (iss claim)",
    )
    jwt_audience: str | None = Field(
        default="https://api.aegis.ai",
        description="Expected JWT token audience (aud claim)",
    )
    jwt_jwks_url: str | None = Field(
        default=None,
        description="URL for fetching JSON Web Key Set (JWKS)",
    )
    jwt_jwks_cache_ttl_seconds: int = Field(
        default=300,
        ge=10,
        le=86400,
        description="JWKS cache TTL in seconds",
    )
    jwt_algorithms: list[str] = Field(
        default=["RS256", "HS256"],
        description="Permitted JWT signing algorithms",
    )

    @model_validator(mode="after")
    def validate_auth_dev_headers_in_production(self) -> Self:
        """Enforce that development identity headers (X-Tenant-ID) are disabled in production."""
        if self.app_env == "production":
            self.auth_allow_dev_headers = False
        return self

    @model_validator(mode="after")
    def validate_raw_payload_capture_in_production(self) -> Self:
        """Hard-lock llmops_capture_raw_payloads to False in production.

        This setting is documented as 'HARD-LOCKED to False in production'.
        This validator enforces that invariant at runtime rather than relying
        on documentation alone, consistent with the auth_allow_dev_headers guard.
        Audit reference: SEC-01 (Phase 8.7R Final TrainingOps Audit).
        """
        if self.app_env == "production" and self.llmops_capture_raw_payloads:
            self.llmops_capture_raw_payloads = False
        return self

    @model_validator(mode="after")
    def validate_reranker_fallback_in_production(self) -> Self:
        """Hard-lock rag_reranker_allow_heuristic_fallback to False in production.

        Allowing silent fallback to heuristic scoring in production would degrade
        RAG quality without any observable signal. This guard matches the pattern
        established for auth_allow_dev_headers and llmops_capture_raw_payloads.
        """
        if self.app_env == "production" and self.rag_reranker_allow_heuristic_fallback:
            self.rag_reranker_allow_heuristic_fallback = False
        return self

    # ─── CORS ─────────────────────────────────────────────────────────────────
    allowed_origins: list[str] | str = Field(
        default=["http://localhost:3000"],
        description="Allowed CORS origins (comma-separated or JSON list)",
    )

    @field_validator("allowed_origins", mode="after")
    @classmethod
    def parse_allowed_origins(cls, v: Any) -> list[str]:
        """Normalize allowed_origins to list of strings."""
        if isinstance(v, str):
            v = v.strip()
            if not v:
                return ["http://localhost:3000"]
            if v.startswith("[") and v.endswith("]"):
                import json

                try:
                    parsed = json.loads(v)
                    if isinstance(parsed, list):
                        return [str(x).strip() for x in parsed]
                except json.JSONDecodeError:
                    pass
            return [x.strip() for x in v.split(",") if x.strip()]
        if isinstance(v, list):
            return [str(x).strip() for x in v]
        return ["http://localhost:3000"]

    # ─── Database ─────────────────────────────────────────────────────────────
    database_url: PostgresDsn = Field(
        description="PostgreSQL async connection string (postgresql+asyncpg://...)",
    )

    # DB pool settings
    db_pool_size: int = Field(default=5, ge=1, le=50)
    db_max_overflow: int = Field(default=10, ge=0, le=100)
    db_pool_timeout: int = Field(default=30, ge=1)
    db_pool_recycle: int = Field(default=1800, ge=60)

    # ─── Redis ────────────────────────────────────────────────────────────────
    redis_url: RedisDsn = Field(
        default="redis://localhost:6379/0",  # type: ignore[assignment]
        description="Redis connection string",
    )

    # ─── LLM / OpenRouter ─────────────────────────────────────────────────────
    openrouter_api_key: SecretStr = Field(
        description="OpenRouter API key. Get one at https://openrouter.ai",
    )
    openrouter_base_url: AnyUrl = Field(
        default=AnyUrl("https://openrouter.ai/api/v1"),
        description="OpenRouter API base URL",
    )

    # Model configuration
    primary_model: str = Field(
        default="nvidia/nemotron-3.5-lightning:free",
        description="Primary LLM model identifier (OpenRouter format)",
    )
    fallback_model: str = Field(
        default="liquid/lfm-2.5-2.6b:free",
        description="Fallback LLM model identifier",
    )
    openrouter_timeout_seconds: float = Field(
        default=60.0,
        ge=1.0,
        le=300.0,
        description="HTTP request timeout in seconds for OpenRouter API requests",
    )
    openrouter_max_retries: int = Field(
        default=2,
        ge=0,
        le=5,
        description="Maximum retry attempts for transient OpenRouter errors (429, 503, timeouts)",
    )
    openrouter_live_test_model: str = Field(
        default="nvidia/nemotron-3.5-lightning:free",
        description="Pinned free model identifier used for live regression and smoke testing",
    )

    # ─── RAG Configuration ───────────────────────────────────────────────────
    rag_vector_store: Literal["pgvector", "memory"] = Field(
        default="pgvector",
        description="Vector store backend ('pgvector' for prod, 'memory' for testing)",
    )
    rag_embedding_provider: Literal["local", "test"] = Field(
        default="local",
        description="Embedding provider ('local' for sentence-transformers, 'test' for tests)",
    )
    rag_embedding_model: str = Field(
        default="BAAI/bge-small-en-v1.5",
        description="HuggingFace model ID for dense embeddings",
    )
    rag_embedding_dimension: int = Field(
        default=384,
        description="Expected vector dimensionality (must match pgvector schema)",
    )
    rag_reranker_model: str = Field(
        default="BAAI/bge-reranker-v2-m3",
        description="Cross-encoder model identifier for reranking",
    )
    rag_reranker_provider: Literal["cross_encoder", "heuristic", "passthrough"] = Field(
        default="cross_encoder",
        description=(
            "Reranker implementation to use. "
            "'cross_encoder' loads the real model (production). "
            "'heuristic' uses word-overlap scoring (offline / CI). "
            "'passthrough' preserves retrieval ordering without re-scoring."
        ),
    )
    rag_reranker_allow_heuristic_fallback: bool = Field(
        default=False,
        description=(
            "When True and rag_reranker_provider='cross_encoder', a failed model load "
            "falls back to heuristic scoring with a warning instead of raising an error. "
            "MUST be False in production to prevent silent AI-quality degradation."
        ),
    )

    # ─── Agent Runtime Configuration (Phase 4) ───────────────────────────────
    agent_max_iterations: int = Field(
        default=5,
        ge=1,
        le=50,
        description="Maximum reasoning loop iterations per agent execution run",
    )
    agent_max_tool_calls: int = Field(
        default=10,
        ge=1,
        le=100,
        description="Maximum cumulative tool invocations permitted per agent execution run",
    )
    agent_max_execution_time_seconds: float = Field(
        default=30.0,
        ge=1.0,
        le=300.0,
        description="Maximum wall-clock execution timeout in seconds per agent run",
    )
    agent_max_tokens_total: int = Field(
        default=10_000,
        ge=100,
        le=1_000_000,
        description="Maximum total cumulative prompt and completion tokens per agent run",
    )
    agent_max_cost_usd: float = Field(
        default=0.50,
        ge=0.0,
        le=100.0,
        description="Maximum cost budget ceiling in USD per agent execution run",
    )
    agent_max_tool_result_characters: int = Field(
        default=20_000,
        ge=100,
        le=500_000,
        description="Maximum character limit for individual tool result strings before truncation",
    )
    agent_max_consecutive_tool_failures: int = Field(
        default=3,
        ge=1,
        le=10,
        description="Maximum consecutive tool errors before terminating the run",
    )
    agent_run_lease_timeout_seconds: int = Field(
        default=900,
        ge=5,
        le=86_400,
        description=(
            "Lease duration in seconds after which an un-heartbeated RUNNING run is eligible for "
            "stale recovery."
        ),
    )

    # ─── Guardrails Configuration (Phase 6) ───────────────────────────────────
    guardrails_enabled: bool = Field(
        default=False,
        description="Master toggle for the Guardrails policy subsystem (default: False)",
    )
    guardrails_rollout_mode: Literal["off", "shadow", "enforce"] = Field(
        default="off",
        description=(
            "Rollout mode: 'off' (bypass), 'shadow' (audit only), 'enforce' (active blocking)"
        ),
    )
    guardrails_policy_dir: str = Field(
        default="guardrails/policies",
        description="Filesystem directory containing versioned guardrail policy documents",
    )
    guardrails_max_payload_bytes: int = Field(
        default=32_768,
        ge=100,
        le=1_048_576,
        description="Maximum incoming payload byte size evaluated by InputGuard before cutoff",
    )
    guardrails_dlp_enabled: bool = Field(
        default=True,
        description="Toggle for DLP inspection (active when guardrails_enabled is True)",
    )
    guardrails_dlp_secret_enabled: bool = Field(
        default=True,
        description="Toggle for secret and API key detection within DLP",
    )
    guardrails_dlp_credential_enabled: bool = Field(
        default=True,
        description="Toggle for database and cloud credential detection within DLP",
    )
    guardrails_dlp_pii_enabled: bool = Field(
        default=True,
        description="Toggle for email, phone, credit card, and IP detection within DLP",
    )
    guardrails_dlp_max_scan_bytes: int = Field(
        default=32_768,
        ge=100,
        le=1_048_576,
        description="Maximum bytes scanned per payload by DLP detectors before cutoff",
    )
    guardrails_dlp_redaction_enabled: bool = Field(
        default=True,
        description="Enable transformation service to redact sensitive spans on SANITIZE",
    )

    # ─── LLMOps Configuration (Phase 7) ───────────────────────────────────────
    llmops_enabled: bool = Field(
        default=True,
        description="Master toggle for LLMOps telemetry and observability layer",
    )
    llmops_buffer_max_size: int = Field(
        default=10_000,
        ge=100,
        le=100_000,
        description="Maximum capacity of in-memory async span buffer before backpressure drop",
    )
    llmops_batch_size: int = Field(
        default=100,
        ge=1,
        le=1000,
        description="Maximum spans drained and inserted per PostgreSQL batch transaction",
    )
    llmops_flush_interval_seconds: float = Field(
        default=1.0,
        ge=0.05,
        le=30.0,
        description="Maximum seconds between automated background buffer flushes",
    )
    llmops_max_retries: int = Field(
        default=3,
        ge=0,
        le=10,
        description="Maximum retry attempts on transient database errors during batch flush",
    )
    llmops_hmac_secret: SecretStr | None = Field(
        default=None,
        description="Secret key for tenant-scoped HMAC-SHA256 telemetry identifier hashing",
    )
    llmops_capture_raw_payloads: bool = Field(
        default=False,
        description=(
            "Debug mode: Capture raw prompt and response payloads. "
            "HARD-LOCKED to False in production."
        ),
    )
    llmops_span_retention_days: int = Field(
        default=30,
        ge=1,
        le=365,
        description="Configured retention period in days for raw telemetry spans",
    )
    llmops_max_query_window_days: int = Field(
        default=90,
        ge=1,
        le=365,
        description="Maximum allowed time window in days for interactive LLMOps analytical queries",
    )

    # ─── TrainingOps ──────────────────────────────────────────────────────────
    training_max_dataset_upload_bytes: int = Field(
        default=524288000,
        ge=1024,
        description="Maximum allowed dataset upload size in bytes (default 500MB)",
    )

    # ─── Rate Limiting ────────────────────────────────────────────────────────
    rate_limit_enabled: bool = Field(
        default=True,
        description=(
            "Enable tenant-aware Redis-backed API rate limiting. "
            "Set False only in CI/test environments without Redis."
        ),
    )
    rate_limit_requests_per_minute: int = Field(
        default=120,
        ge=1,
        le=10_000,
        description=(
            "Base requests-per-minute ceiling per tenant. "
            "Write endpoints receive 25% of this value; "
            "read endpoints receive 200%."
        ),
    )
    rate_limit_fail_open: bool = Field(
        default=True,
        description=(
            "Degraded mode policy when Redis rate limiter is unavailable. "
            "True = Fail-Open (prioritize availability; allow requests with warning); "
            "False = Fail-Closed (raise HTTP 503 to strictly prevent unmetered abuse)."
        ),
    )

    # ─── Derived helpers (not from env) ───────────────────────────────────────
    @property
    def is_production(self) -> bool:
        """True when running in production environment."""
        return self.app_env == "production"

    @property
    def is_development(self) -> bool:
        """True when running in development environment."""
        return self.app_env == "development"

    @property
    def database_url_str(self) -> str:
        """Database URL as string (for SQLAlchemy engine creation)."""
        return str(self.database_url)

    @property
    def redis_url_str(self) -> str:
        """Redis URL as string."""
        return str(self.redis_url)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return the singleton Settings instance.

    Uses lru_cache so the .env file is only read once per process.
    In tests, call get_settings.cache_clear() to reload settings.
    """
    return Settings()


def validate_settings_or_exit() -> Settings:
    """Validate settings at startup; exit with a clear error if invalid.

    Call this once in the application entry point (main.py lifespan).
    This prevents the application from starting with bad configuration
    and provides a human-readable error listing exactly what is missing.
    """
    try:
        return get_settings()
    except ValidationError as exc:
        missing: list[str] = []
        invalid: list[str] = []

        for error in exc.errors():
            field = ".".join(str(loc) for loc in error["loc"])
            if error["type"] == "missing":
                missing.append(field)
            else:
                invalid.append(f"{field}: {error['msg']}")

        print("=" * 70, file=sys.stderr)  # noqa: T201
        print("AEGISAI CONFIGURATION ERROR — cannot start", file=sys.stderr)  # noqa: T201
        print("=" * 70, file=sys.stderr)  # noqa: T201

        if missing:
            print("\nMissing required environment variables:", file=sys.stderr)  # noqa: T201
            for var in missing:
                print(f"  • {var.upper()}", file=sys.stderr)  # noqa: T201

        if invalid:
            print("\nInvalid environment variable values:", file=sys.stderr)  # noqa: T201
            for msg in invalid:
                print(f"  • {msg}", file=sys.stderr)  # noqa: T201

        print(  # noqa: T201
            "\nCopy .env.example to .env and fill in the required values.",
            file=sys.stderr,
        )
        print("=" * 70, file=sys.stderr)  # noqa: T201
        sys.exit(1)
