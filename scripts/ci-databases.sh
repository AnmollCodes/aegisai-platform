#!/usr/bin/env bash
# Prepares the two PostgreSQL databases the test suite expects.
# Run from services/api with the dev dependencies installed.
set -euo pipefail

for url in \
  "postgresql+asyncpg://aegisai:aegisai_dev@localhost:5432/aegisai_test" \
  "postgresql+asyncpg://aegisai:staging_pg_pass_8q@localhost:5433/aegisai_staging"; do
  DATABASE_URL="$url" python - <<'PY'
import asyncio, os
import asyncpg

async def main() -> None:
    c = await asyncpg.connect(os.environ["DATABASE_URL"].replace("+asyncpg", ""))
    for ext in ("vector", "pgcrypto"):
        await c.execute(f"CREATE EXTENSION IF NOT EXISTS {ext}")
    # Some suites connect to "aegisai", the development database name.
    if c._params.database == "aegisai_test" and not await c.fetchval("SELECT 1 FROM pg_database WHERE datname = 'aegisai'"):
        await c.execute("CREATE DATABASE aegisai")
    await c.close()

asyncio.run(main())
PY
  DATABASE_URL="$url" OPENROUTER_API_KEY=unused SECRET_KEY=test-secret-key-for-testing-only-not-for-production \
    alembic upgrade head
done
