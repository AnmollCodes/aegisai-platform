
# =============================================================================
# AegisAI — Makefile
# Cross-platform task runner (Windows-compatible with PowerShell fallbacks)
# =============================================================================

.PHONY: help install install-api install-web \
        docker-up docker-down docker-logs docker-ps docker-reset \
        dev-api dev-web \
        db-migrate db-rollback db-status \
        test test-api test-unit test-integration test-cov \
        lint format typecheck \
        build clean

# Default target
.DEFAULT_GOAL := help

# ─── Settings ─────────────────────────────────────────────────────────────────
PYTHON      := services/api/.venv/Scripts/python
PIP         := services/api/.venv/Scripts/pip
PYTEST      := services/api/.venv/Scripts/pytest
RUFF        := services/api/.venv/Scripts/ruff
MYPY        := services/api/.venv/Scripts/mypy
ALEMBIC     := services/api/.venv/Scripts/alembic
NPM         := npm

API_DIR     := services/api
WEB_DIR     := apps/web

# ─── Help ─────────────────────────────────────────────────────────────────────
help:
	@echo ""
	@echo "  AegisAI — Available Commands"
	@echo "  ─────────────────────────────────────────────────────────────────"
	@echo "  Setup"
	@echo "    make install        Install all dependencies (API + Web)"
	@echo "    make install-api    Install Python API dependencies"
	@echo "    make install-web    Install Node.js Web dependencies"
	@echo ""
	@echo "  Infrastructure"
	@echo "    make docker-up      Start Postgres + Redis (detached)"
	@echo "    make docker-down    Stop all Docker services"
	@echo "    make docker-logs    Follow Docker service logs"
	@echo "    make docker-ps      Show Docker service status"
	@echo "    make docker-reset   Stop, remove volumes, and restart (DESTRUCTIVE)"
	@echo ""
	@echo "  Database"
	@echo "    make db-migrate     Apply all pending Alembic migrations"
	@echo "    make db-rollback    Rollback the last migration"
	@echo "    make db-status      Show current migration status"
	@echo ""
	@echo "  Development"
	@echo "    make dev-api        Start FastAPI with hot reload"
	@echo "    make dev-web        Start Next.js dev server"
	@echo ""
	@echo "  Quality"
	@echo "    make test           Run all tests"
	@echo "    make test-unit      Run unit tests only (no external deps)"
	@echo "    make test-cov       Run tests with coverage report"
	@echo "    make lint           Lint with ruff"
	@echo "    make format         Format with ruff"
	@echo "    make typecheck      Type-check with mypy + tsc"
	@echo ""

# ─── Install ──────────────────────────────────────────────────────────────────
install: install-api install-web

install-api:
	@echo "→ Installing Python dependencies..."
	cd $(API_DIR) && python -m venv .venv && .venv/Scripts/pip install -e ".[dev]"

install-web:
	@echo "→ Installing Node.js dependencies..."
	cd $(WEB_DIR) && $(NPM) install

# ─── Docker ───────────────────────────────────────────────────────────────────
docker-up:
	@echo "→ Starting infrastructure services..."
	docker compose up -d postgres redis
	@echo "→ Waiting for health checks..."
	docker compose ps

docker-up-all:
	@echo "→ Starting all services..."
	docker compose up -d

docker-down:
	@echo "→ Stopping all services..."
	docker compose down

docker-logs:
	docker compose logs -f

docker-ps:
	docker compose ps

docker-reset:
	@echo "⚠ This will delete all volumes. Press Ctrl+C to cancel."
	@sleep 3
	docker compose down -v
	docker compose up -d postgres redis

# ─── Database ─────────────────────────────────────────────────────────────────
db-migrate:
	@echo "→ Running Alembic migrations..."
	cd $(API_DIR) && .venv/Scripts/alembic upgrade head

db-rollback:
	@echo "→ Rolling back last migration..."
	cd $(API_DIR) && .venv/Scripts/alembic downgrade -1

db-status:
	cd $(API_DIR) && .venv/Scripts/alembic current

db-backup:
	@echo "→ Creating PostgreSQL backup with SHA-256 checksum..."
	python scripts/db_backup_restore.py backup

db-verify-restore:
	@echo "→ Verifying restore to test database..."
	python scripts/db_backup_restore.py verify-restore --backup-file $(FILE)

db-prune:
	@echo "→ Pruning backups older than 7 days..."
	python scripts/db_backup_restore.py prune --retention-days 7

# ─── Development ──────────────────────────────────────────────────────────────
dev-api:
	@echo "→ Starting FastAPI dev server..."
	cd $(API_DIR) && .venv/Scripts/uvicorn aegisai.main:app --reload --host 0.0.0.0 --port 8000

dev-web:
	@echo "→ Starting Next.js dev server..."
	cd $(WEB_DIR) && $(NPM) run dev

# ─── Testing ──────────────────────────────────────────────────────────────────
test:
	@echo "→ Running all tests..."
	cd $(API_DIR) && .venv/Scripts/pytest tests/ -v

test-unit:
	@echo "→ Running unit tests..."
	cd $(API_DIR) && .venv/Scripts/pytest tests/ -v -m "not integration"

test-integration:
	@echo "→ Running integration tests (requires live DB + Redis)..."
	cd $(API_DIR) && .venv/Scripts/pytest tests/ -v -m "integration"

test-cov:
	@echo "→ Running tests with coverage..."
	cd $(API_DIR) && .venv/Scripts/pytest tests/ -v --cov=aegisai --cov-report=term-missing --cov-report=html

# ─── Quality ──────────────────────────────────────────────────────────────────
lint:
	@echo "→ Linting with ruff..."
	cd $(API_DIR) && .venv/Scripts/ruff check aegisai/ tests/

format:
	@echo "→ Formatting with ruff..."
	cd $(API_DIR) && .venv/Scripts/ruff format aegisai/ tests/
	cd $(API_DIR) && .venv/Scripts/ruff check --fix aegisai/ tests/

typecheck:
	@echo "→ Type-checking Python with mypy..."
	cd $(API_DIR) && .venv/Scripts/mypy aegisai/
	@echo "→ Type-checking TypeScript..."
	cd $(WEB_DIR) && $(NPM) run type-check

# ─── Build ────────────────────────────────────────────────────────────────────
build-web:
	@echo "→ Building Next.js for production..."
	cd $(WEB_DIR) && $(NPM) run build

# ─── Clean ────────────────────────────────────────────────────────────────────
clean:
	@echo "→ Cleaning build artifacts..."
	find $(API_DIR) -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null; true
	find $(API_DIR) -type d -name .pytest_cache -exec rm -rf {} + 2>/dev/null; true
	find $(API_DIR) -type d -name .mypy_cache -exec rm -rf {} + 2>/dev/null; true
	find $(API_DIR) -type d -name .ruff_cache -exec rm -rf {} + 2>/dev/null; true
	find $(API_DIR) -name "*.egg-info" -exec rm -rf {} + 2>/dev/null; true
	rm -rf $(WEB_DIR)/.next 2>/dev/null; true
