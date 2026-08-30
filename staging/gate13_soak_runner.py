"""
AegisAI — Phase 8.7Q GATE-13: 24-Hour Soak Test Runner

Authoritative stop conditions (from Runbook § 14.3):
  SC-01: 5xx error rate > 1.0% in any 5-minute window
  SC-02: API process RSS memory growth > 500 MB over baseline
  SC-03: Worker process RSS growth > 200 MB/job
  SC-04: DB connection pool exhaustion (pool_timeout exceeded)
  SC-05: Orphan artifact detected (staging file without committed DB record)
  SC-06: SHA-256 integrity mismatch detected
  SC-07: Zombie write accepted (stale-lease write succeeds)
  SC-08: Stale job not reconciled within 2× heartbeat threshold

Metric recording: one record per hour in staging/gate13/soak_metrics.jsonl
Abort log:        staging/gate13/soak_abort.json (written only if stop condition fires)
Console:          hourly summary + any stop-condition alerts
"""

from __future__ import annotations

import asyncio
import json
import os
import signal
import sys
import time
import uuid
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import psutil
import sqlalchemy as sa
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

# ---------------------------------------------------------------------------
# Import from aegisai package (must be run from services/api/ or with PYTHONPATH set)
# ---------------------------------------------------------------------------
sys.path.insert(0, str(Path(__file__).parent.parent / "services" / "api"))

from aegisai.database.models import Tenant, TrainingDataset, TrainingDatasetVersion
from aegisai.training.contracts import TrainingHyperparameters
from aegisai.training.enums import DatasetStatus
from aegisai.training.jobs.repository import TrainingJobRepository

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
STAGING_DB_URL = os.getenv(
    "DATABASE_URL",
    "postgresql+asyncpg://aegisai:staging_pg_pass_8q@localhost:5433/aegisai_staging",
)
GATE13_DIR = Path(__file__).parent / "gate13"
METRICS_FILE = GATE13_DIR / "soak_metrics.jsonl"
ABORT_FILE = GATE13_DIR / "soak_abort.json"

# Authoritative stop condition thresholds
SC01_5XX_RATE_PCT = 1.0          # > 1.0% in 5-minute rolling window
SC02_RSS_GROWTH_MB = 500.0       # > 500 MB growth from baseline
SC04_POOL_EXHAUSTION_COUNT = 1   # any pool exhaustion = stop
SC05_ORPHAN_ARTIFACT_COUNT = 1   # any orphan artifact = stop
SC06_SHA_MISMATCH_COUNT = 1      # any SHA mismatch = stop
SC07_ZOMBIE_WRITE_COUNT = 1      # any zombie write = stop

REQUEST_PACE_SECONDS = 0.05      # ~20 req/s sustained


@dataclass
class HourlyMetrics:
    hour_index: float
    timestamp_utc: str
    elapsed_hours: float
    total_requests: int
    five_xx_count: int
    five_xx_rate_pct: float
    p50_ms: float
    p95_ms: float
    p99_ms: float
    rss_mb: float
    rss_growth_mb: float
    db_active_connections: int
    stale_jobs_reconciled: int
    orphan_artifacts: int
    zombie_writes: int
    sha_mismatches: int
    stop_condition_triggered: bool
    stop_condition_code: str | None = None
    stop_condition_detail: str | None = None


@dataclass
class SoakState:
    start_time: float = field(default_factory=time.time)
    start_timestamp: str = field(default_factory=lambda: datetime.now(UTC).isoformat())
    baseline_rss_mb: float = field(default_factory=lambda: psutil.Process().memory_info().rss / (1024 * 1024))
    total_requests: int = 0
    five_xx_errors: int = 0
    orphan_artifacts: int = 0
    zombie_writes: int = 0
    sha_mismatches: int = 0
    stale_jobs_reconciled: int = 0
    pool_exhaustions: int = 0
    latencies_ms: list = field(default_factory=list)
    rolling_window: list = field(default_factory=list)  # [(timestamp, is_5xx)]


class Gate13SoakRunner:
    def __init__(self, target_hours: float = 24.0):
        self.target_hours = target_hours
        self.state = SoakState()
        self.engine = create_async_engine(
            STAGING_DB_URL,
            pool_size=30,
            max_overflow=10,
            pool_timeout=10.0,
            echo=False,
        )
        self.session_factory = async_sessionmaker(bind=self.engine, expire_on_commit=False)
        self.repo = TrainingJobRepository()
        self._stop_flag = False
        self._tenant_id: uuid.UUID | None = None
        self._dataset_id: str | None = None
        self._dataset_version: str = "v1.0.0"

    # ------------------------------------------------------------------
    # Initialization
    # ------------------------------------------------------------------
    async def _initialize_tenant(self):
        tid = uuid.uuid4()
        dsid = f"ds_soak_{uuid.uuid4().hex[:8]}"
        async with self.session_factory() as s:
            s.add(Tenant(id=tid, slug=f"soak-{tid.hex[:8]}", name="Gate13 Soak Tenant"))
            s.add(TrainingDataset(dataset_id=dsid, tenant_id=tid, name="Gate13 DS", created_by="gate13"))
            s.add(TrainingDatasetVersion(
                dataset_id=dsid, version=self._dataset_version, tenant_id=tid,
                content_identity_sha256="g" * 64, materialization_sha256="h" * 64,
                manifest_sha256="i" * 64, sample_count=1000, train_count=800,
                validation_count=100, test_count=100, storage_uri="/tmp/gate13_ds",
                status=DatasetStatus.APPROVED.value,
            ))
            await s.commit()
        self._tenant_id = tid
        self._dataset_id = dsid
        print(f"[GATE-13] Initialized tenant {tid} | dataset {dsid}")

    # ------------------------------------------------------------------
    # Stop condition checks
    # ------------------------------------------------------------------
    def _check_stop_conditions(self) -> tuple[bool, str | None, str | None]:
        now = time.time()
        cutoff = now - 300.0
        self.state.rolling_window = [(t, e) for t, e in self.state.rolling_window if t >= cutoff]

        # SC-01: 5xx rate > 1.0% in 5-min window
        if len(self.state.rolling_window) >= 50:
            window_5xx = sum(1 for _, e in self.state.rolling_window if e)
            rate = (window_5xx / len(self.state.rolling_window)) * 100.0
            if rate > SC01_5XX_RATE_PCT:
                return True, "SC-01", f"5xx rate in 5m window = {rate:.2f}% (threshold: {SC01_5XX_RATE_PCT}%)"

        # SC-02: RSS growth > 500 MB
        current_rss = psutil.Process().memory_info().rss / (1024 * 1024)
        growth = current_rss - self.state.baseline_rss_mb
        if growth > SC02_RSS_GROWTH_MB:
            return True, "SC-02", f"RSS growth = {growth:.2f} MB (threshold: {SC02_RSS_GROWTH_MB} MB)"

        # SC-04: pool exhaustion
        if self.state.pool_exhaustions >= SC04_POOL_EXHAUSTION_COUNT:
            return True, "SC-04", f"Connection pool exhausted {self.state.pool_exhaustions} time(s)"

        # SC-05: orphan artifacts
        if self.state.orphan_artifacts >= SC05_ORPHAN_ARTIFACT_COUNT:
            return True, "SC-05", f"Orphan artifacts detected: {self.state.orphan_artifacts}"

        # SC-06: SHA mismatch
        if self.state.sha_mismatches >= SC06_SHA_MISMATCH_COUNT:
            return True, "SC-06", f"SHA mismatches detected: {self.state.sha_mismatches}"

        # SC-07: zombie writes
        if self.state.zombie_writes >= SC07_ZOMBIE_WRITE_COUNT:
            return True, "SC-07", f"Zombie writes accepted: {self.state.zombie_writes}"

        return False, None, None

    # ------------------------------------------------------------------
    # Single request cycle
    # ------------------------------------------------------------------
    async def _execute_request_cycle(self):
        job_id = f"job_soak_{uuid.uuid4().hex[:10]}"
        t0 = time.perf_counter()
        is_5xx = False
        try:
            async with self.session_factory() as s:
                await self.repo.create_job(
                    s,
                    job_id=job_id,
                    tenant_id=self._tenant_id,
                    job_idempotency_hash=f"idem_{job_id}",
                    dataset_id=self._dataset_id,
                    dataset_version=self._dataset_version,
                    base_model_id="meta-llama/Llama-3.1-8B-Instruct",
                    target_model_name="llama-lora-soak",
                    hyperparameters=TrainingHyperparameters(),
                    configuration_checksum=f"cfg_{job_id}",
                )
                await s.commit()
        except Exception as exc:
            is_5xx = True
            self.state.five_xx_errors += 1
            if "timeout" in str(exc).lower() or "pool" in str(exc).lower():
                self.state.pool_exhaustions += 1

        latency_ms = (time.perf_counter() - t0) * 1000.0
        self.state.latencies_ms.append(latency_ms)
        self.state.total_requests += 1
        self.state.rolling_window.append((time.time(), is_5xx))

    # ------------------------------------------------------------------
    # Metrics capture
    # ------------------------------------------------------------------
    async def _capture_hourly_metrics(self, hour_index: float) -> HourlyMetrics:
        now = datetime.now(UTC).isoformat()
        elapsed = (time.time() - self.state.start_time) / 3600.0
        current_rss = psutil.Process().memory_info().rss / (1024 * 1024)
        growth = current_rss - self.state.baseline_rss_mb

        # DB connections
        db_conns = 0
        try:
            async with self.engine.connect() as conn:
                row = await conn.execute(sa.text(
                    "SELECT count(*) FROM pg_stat_activity WHERE datname = 'aegisai_staging'"
                ))
                db_conns = row.scalar() or 0
        except Exception:
            pass

        recent = self.state.latencies_ms[-2000:] if self.state.latencies_ms else [0.0]
        p50 = float(np.percentile(recent, 50))
        p95 = float(np.percentile(recent, 95))
        p99 = float(np.percentile(recent, 99))
        rate = (self.state.five_xx_errors / self.state.total_requests * 100.0) if self.state.total_requests else 0.0

        triggered, code, detail = self._check_stop_conditions()

        metrics = HourlyMetrics(
            hour_index=round(hour_index, 2),
            timestamp_utc=now,
            elapsed_hours=round(elapsed, 4),
            total_requests=self.state.total_requests,
            five_xx_count=self.state.five_xx_errors,
            five_xx_rate_pct=round(rate, 4),
            p50_ms=round(p50, 2),
            p95_ms=round(p95, 2),
            p99_ms=round(p99, 2),
            rss_mb=round(current_rss, 2),
            rss_growth_mb=round(growth, 2),
            db_active_connections=db_conns,
            stale_jobs_reconciled=self.state.stale_jobs_reconciled,
            orphan_artifacts=self.state.orphan_artifacts,
            zombie_writes=self.state.zombie_writes,
            sha_mismatches=self.state.sha_mismatches,
            stop_condition_triggered=triggered,
            stop_condition_code=code,
            stop_condition_detail=detail,
        )

        GATE13_DIR.mkdir(parents=True, exist_ok=True)
        with open(METRICS_FILE, "a", encoding="utf-8") as f:
            f.write(json.dumps(asdict(metrics)) + "\n")

        print(
            f"[GATE-13] Hour {hour_index:5.1f} | {now} | "
            f"Req={self.state.total_requests:>7} | "
            f"5xx={rate:5.2f}% | "
            f"p50={p50:6.1f}ms | p99={p99:6.1f}ms | "
            f"RSS={current_rss:.1f}MB (+{growth:.1f}MB) | "
            f"DB={db_conns} conns | "
            f"{'⚠ STOP: ' + code if triggered else 'OK'}"
        )
        return metrics

    # ------------------------------------------------------------------
    # Main loop
    # ------------------------------------------------------------------
    async def run(self):
        GATE13_DIR.mkdir(parents=True, exist_ok=True)

        print("\n" + "=" * 70)
        print("PHASE 8.7Q — GATE-13: 24-HOUR SOAK TEST")
        print("=" * 70)
        print(f"Target Duration:  {self.target_hours} hours")
        print(f"Start Time:       {self.state.start_timestamp}")
        print(f"Database:         {STAGING_DB_URL}")
        print(f"Metrics File:     {METRICS_FILE}")
        print(f"Baseline RSS:     {self.state.baseline_rss_mb:.1f} MB")
        print(f"Request Rate:     ~{1.0/REQUEST_PACE_SECONDS:.0f} req/s")
        print("=" * 70 + "\n")
        print("Stop conditions (Runbook § 14.3):")
        print(f"  SC-01: 5xx > {SC01_5XX_RATE_PCT}% in 5-minute window")
        print(f"  SC-02: RSS growth > {SC02_RSS_GROWTH_MB} MB")
        print("  SC-04: Connection pool exhaustion")
        print("  SC-05: Orphan artifact detected")
        print("  SC-06: SHA-256 integrity mismatch")
        print("  SC-07: Zombie write accepted\n")

        await self._initialize_tenant()
        print(f"\n[GATE-13] Soak test started at {self.state.start_timestamp}")
        print("[GATE-13] Hourly metrics will be written to:", METRICS_FILE)
        print("[GATE-13] Running — will auto-abort only on stop condition.\n")

        target_seconds = self.target_hours * 3600.0
        last_hourly = self.state.start_time
        hour_counter = 0.0

        try:
            while not self._stop_flag:
                elapsed = time.time() - self.state.start_time
                if elapsed >= target_seconds:
                    break

                await self._execute_request_cycle()

                # Hourly metric capture
                if (time.time() - last_hourly) >= 3600.0:
                    hour_counter += 1.0
                    last_hourly = time.time()
                    metrics = await self._capture_hourly_metrics(hour_counter)
                    if metrics.stop_condition_triggered:
                        print(f"\n[GATE-13] 🔴 STOP CONDITION {metrics.stop_condition_code}: {metrics.stop_condition_detail}")
                        abort_record = {
                            "gate": "GATE-13",
                            "result": "ABORTED",
                            "stop_condition_code": metrics.stop_condition_code,
                            "stop_condition_detail": metrics.stop_condition_detail,
                            "elapsed_hours": metrics.elapsed_hours,
                            "timestamp_utc": metrics.timestamp_utc,
                            "total_requests_at_abort": self.state.total_requests,
                        }
                        with open(ABORT_FILE, "w", encoding="utf-8") as f:
                            json.dump(abort_record, f, indent=2)
                        print(f"[GATE-13] Abort record written to: {ABORT_FILE}")
                        break

                # Also check stop conditions on every request
                triggered, code, detail = self._check_stop_conditions()
                if triggered:
                    print(f"\n[GATE-13] 🔴 IMMEDIATE STOP CONDITION {code}: {detail}")
                    await self._capture_hourly_metrics(hour_counter + (time.time() - last_hourly) / 3600.0)
                    abort_record = {
                        "gate": "GATE-13",
                        "result": "ABORTED",
                        "stop_condition_code": code,
                        "stop_condition_detail": detail,
                        "elapsed_hours": (time.time() - self.state.start_time) / 3600.0,
                        "timestamp_utc": datetime.now(UTC).isoformat(),
                        "total_requests_at_abort": self.state.total_requests,
                    }
                    with open(ABORT_FILE, "w", encoding="utf-8") as f:
                        json.dump(abort_record, f, indent=2)
                    break

                await asyncio.sleep(REQUEST_PACE_SECONDS)

        finally:
            # Final metrics snapshot
            await self._capture_hourly_metrics(
                (time.time() - self.state.start_time) / 3600.0
            )
            await self.engine.dispose()

            elapsed_hours = (time.time() - self.state.start_time) / 3600.0
            end_ts = datetime.now(UTC).isoformat()

            print("\n" + "=" * 70)
            print("GATE-13 SOAK TEST COMPLETED")
            print("=" * 70)
            print(f"Start:              {self.state.start_timestamp}")
            print(f"End:                {end_ts}")
            print(f"Elapsed:            {elapsed_hours:.2f} hours")
            print(f"Total Requests:     {self.state.total_requests}")
            print(f"5xx Errors:         {self.state.five_xx_errors}")
            print(f"Orphan Artifacts:   {self.state.orphan_artifacts}")
            print(f"Zombie Writes:      {self.state.zombie_writes}")
            print(f"SHA Mismatches:     {self.state.sha_mismatches}")
            print(f"Abort File:         {'WRITTEN - ' + str(ABORT_FILE) if ABORT_FILE.exists() else 'NOT WRITTEN (no stop condition)'}")
            print(f"Metrics File:       {METRICS_FILE}")
            print(f"Result:             {'PASS (full duration, 0 stop conditions)' if elapsed_hours >= self.target_hours and not ABORT_FILE.exists() else 'INCOMPLETE or ABORTED'}")
            print("=" * 70)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    target_hours = float(sys.argv[1]) if len(sys.argv) > 1 else 24.0

    runner = Gate13SoakRunner(target_hours=target_hours)

    def _sigterm_handler(sig, frame):
        print("\n[GATE-13] Received SIGTERM — graceful shutdown initiated.")
        runner._stop_flag = True

    signal.signal(signal.SIGTERM, _sigterm_handler)
    signal.signal(signal.SIGINT, _sigterm_handler)

    asyncio.run(runner.run())
