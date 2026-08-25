# AegisAI — Beta Operations Runbook

**Target Audience:** Operators, SREs, Platform Engineers, Beta Testers  
**Release Target:** `v0.1.0-beta.1`  
**Classification:** Operational Guide

---

## 1. Quick Start & Service Orchestration

### Prerequisites
* Docker Desktop (PostgreSQL 16 + pgvector, Redis 7)
* Python 3.11+
* Node.js 20+

### Starting Infrastructure
```powershell
# 1. Start PostgreSQL and Redis
docker compose up -d postgres redis

# 2. Verify containers are healthy
docker compose ps
```

### Running Backend API (FastAPI)
```powershell
cd E:\AegisAI\services\api

# Run database migrations
.\.venv\Scripts\alembic upgrade head

# Start API with hot-reload on port 8000
.\.venv\Scripts\uvicorn aegisai.main:app --host 0.0.0.0 --port 8000 --reload
```

### Running Frontend Console (Next.js)
```powershell
cd E:\AegisAI\apps\web
npm run dev
# Accessible at http://localhost:3000
```

---

## 2. Health & Readiness Verification

### Health Probe (Liveness)
```powershell
curl -i http://localhost:8000/health
```
* **Expected Response:** `200 OK`
* `{"status": "ok", "service": "aegisai-api", "version": "0.1.0"}`

### Readiness Probe (Dependencies)
```powershell
curl -i http://localhost:8000/ready
```
* **Expected Response:** `200 OK`
* Verifies PostgreSQL connection and Redis connectivity.
* Returns `503 Service Unavailable` if database is unreachable.

### Migration Status
```powershell
cd E:\AegisAI\services\api
.\.venv\Scripts\alembic current
```

---

## 3. Secret Rotation Procedure

### A. OpenRouter API Key Rotation
1. Revoke the old key in your [OpenRouter Dashboard](https://openrouter.ai/keys).
2. Generate a new API key (`sk-or-v1-...`).
3. Update `E:\AegisAI\.env`:
   ```env
   OPENROUTER_API_KEY=sk-or-v1-new-key-here
   ```
4. Restart the API server (`uvicorn` will pick up the new environment).

### B. JWT Secret Key Rotation
1. Generate a 256-bit cryptographically secure secret:
   ```powershell
   python -c "import secrets; print(secrets.token_hex(32))"
   ```
2. Update `SECRET_KEY` in `E:\AegisAI\.env`.
3. *(Note: Active tokens issued with the previous secret will be invalidated; users will need to re-authenticate).*

---

## 4. Troubleshooting & Failed Run Inspection

### Inspecting an Agent Run in PostgreSQL
```sql
-- Connect via psql
psql -U aegisai -d aegisai -h localhost

-- 1. Inspect run summary and termination reason
SELECT id, tenant_id, status, termination_reason, total_iterations, total_tool_calls, created_at, completed_at
FROM agent_runs
WHERE id = '<run_uuid>';

-- 2. Inspect step execution trajectory
SELECT sequence_number, iteration, step_type, tool_name, status, latency_ms, error_type
FROM agent_steps
WHERE run_id = '<run_uuid>'
ORDER BY sequence_number ASC;

-- 3. Inspect tool calls
SELECT tool_name, status, latency_ms, error_type, result_truncated
FROM tool_executions
WHERE run_id = '<run_uuid>';
```

### Log Tracing with `request_id`
All structured logs include `request_id` and `tenant_id`. Search logs for the correlation ID:
```powershell
# Example filter for specific request trace
Get-Content logs/app.log | Select-String "req-1a2b3c"
```

---

## 5. Stale Run Recovery & Lease Reconciliation

If a server process crashes or is killed during an active run, the run may remain in `running` status with an expired lease.

### Reconcile Stale Runs via API / Script
```python
from aegisai.agent.service import AgentService
from aegisai.database.connection import get_session_factory

# Reconcile all expired RUNNING runs (heartbeat older than lease_timeout_seconds)
reconciled_count = await agent_service.reconcile_all_stale_runs()
print(f"Reconciled {reconciled_count} stale runs.")
```

### SQL Direct Inspection of Expired Leases
```sql
SELECT id, tenant_id, owner_id, status, heartbeat_at, lease_timeout_seconds
FROM agent_runs
WHERE status = 'running'
  AND (heartbeat_at IS NULL OR heartbeat_at < NOW() - (lease_timeout_seconds || ' seconds')::interval);
```

---

## 6. PostgreSQL Backup & Restore

### Create Instant Backup (with SHA-256 Checksum)
```powershell
python scripts/db_backup_restore.py backup --db-url "postgresql://aegisai:aegisai_dev@localhost:5432/aegisai"
```
* Backups are written to `backups/aegisai_backup_<dbname>_<timestamp>.sql`.
* Checksums are written to `.sql.sha256`.

### Verify Restore into a Test Database
```powershell
python scripts/db_backup_restore.py verify-restore `
  --backup-file "backups/aegisai_backup_aegisai_20260825_120000.sql" `
  --target-url "postgresql://aegisai:aegisai_dev@localhost:5432/aegisai_restore_test"
```

### Prune Backups Older than 7 Days
```powershell
python scripts/db_backup_restore.py prune --retention-days 7
```

---

## 7. Model Configuration & Offline Testing

### Switch Pinned LLM Model
In `.env` or process environment:
```env
PRIMARY_MODEL=nvidia/nemotron-3.5-lightning:free
OPENROUTER_LIVE_TEST_MODEL=nvidia/nemotron-3.5-lightning:free
```

### Toggle Live Model Testing in Test Suite
```powershell
# Disable live tests (runs fast deterministic suite only)
$env:AEGIS_AGENT_LIVE_TEST="0"
$env:AEGIS_LIVE_LLM_TEST="0"
pytest tests -v

# Enable live tests (requires active OpenRouter key & network)
$env:AEGIS_AGENT_LIVE_TEST="1"
$env:AEGIS_LIVE_LLM_TEST="1"
pytest tests/agent/test_agent_live_e2e.py -v -s
```

---

## 8. Rollback to Beta v1

If unexpected regressions occur during beta operations, reset the codebase to the verified release tag:
```powershell
git checkout v0.1.0-beta.1
```
