# =============================================================================
# AegisAI API Service — Dockerfile  (hardened, Phase 8.7Q)
# Multi-stage build: builder → runtime
#
# Security hardening applied:
#   - Non-root user (aegisai:aegisai) — no capability escalation
#   - Explicit COPY of production source only — tests, staging, and soak
#     scripts are NOT copied into the production image
#   - WEB_CONCURRENCY env var controls worker count (default: 2)
#   - Native HEALTHCHECK instruction for orchestrator-independent liveness
#   - No dev dependencies in runtime image
# =============================================================================

# ─── Stage 1: Builder ────────────────────────────────────────────────────────
FROM python:3.11-slim AS builder

WORKDIR /build

# Install build dependencies (removed in runtime stage)
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    libpq-dev \
    && rm -rf /var/lib/apt/lists/*

# Create isolated virtual environment
RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

# Install production dependencies only — dev extras excluded
COPY pyproject.toml README.md ./
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir ".[prod]"

# ─── Stage 2: Runtime ────────────────────────────────────────────────────────
FROM python:3.11-slim AS runtime

WORKDIR /app

# Runtime system libraries only — no compilers, no build tools
RUN apt-get update && apt-get install -y --no-install-recommends \
    libpq5 \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Copy pre-built venv from builder — do not install anything here
COPY --from=builder /opt/venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

# ── Explicit production source copy ──────────────────────────────────────────
# Only copy what belongs in a production container.
# Tests, staging scripts, and soak runners are deliberately excluded.
COPY aegisai/            ./aegisai/
COPY alembic/            ./alembic/
COPY alembic.ini         ./alembic.ini
COPY pyproject.toml      ./pyproject.toml

# ── Non-root user ────────────────────────────────────────────────────────────
RUN groupadd -r aegisai && useradd -r -g aegisai -d /app -s /sbin/nologin aegisai \
    && chown -R aegisai:aegisai /app
USER aegisai

# ── Runtime configuration ────────────────────────────────────────────────────
EXPOSE 8000

# WEB_CONCURRENCY: number of uvicorn workers (default 2).
# Override via environment variable — do not rebuild the image to change workers.
ENV WEB_CONCURRENCY=2

# Native healthcheck — works independently of docker-compose orchestration.
# Retries 3× with a 5s interval before marking unhealthy.
HEALTHCHECK --interval=10s --timeout=5s --start-period=15s --retries=3 \
    CMD curl -fsSL http://localhost:8000/health || exit 1

# Production entrypoint — no --reload, workers from env
CMD ["sh", "-c", "uvicorn aegisai.main:app --host 0.0.0.0 --port 8000 --workers ${WEB_CONCURRENCY}"]
