# =============================================================================
# AegisAI API Service — Dockerfile
# Multi-stage build: builder → runtime
# =============================================================================

# ─── Stage 1: Builder ────────────────────────────────────────────────────────
FROM python:3.11-slim AS builder

WORKDIR /build

# Install build dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    libpq-dev \
    && rm -rf /var/lib/apt/lists/*

# Install Python dependencies into a venv
RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

COPY pyproject.toml ./
# Install only main deps (not dev)
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -e ".[prod]"

# ─── Stage 2: Runtime ────────────────────────────────────────────────────────
FROM python:3.11-slim AS runtime

WORKDIR /app

# Runtime system dependencies only
RUN apt-get update && apt-get install -y --no-install-recommends \
    libpq5 \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Copy virtualenv from builder
COPY --from=builder /opt/venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

# Copy application source
COPY . .

# Create non-root user
RUN groupadd -r aegisai && useradd -r -g aegisai -d /app aegisai
RUN chown -R aegisai:aegisai /app
USER aegisai

# Expose port
EXPOSE 8000

# Run with uvicorn (production: no reload)
CMD ["uvicorn", "aegisai.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
