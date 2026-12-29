"""
supervisor.py — Subprocess lifecycle supervisor with streaming IPC, signals, and timeouts.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import os
import signal
import sys
from collections.abc import AsyncGenerator
from dataclasses import asdict
from pathlib import Path
from typing import Any

from aegisai.training.execution.config import TrainingJobPlan
from aegisai.training.execution.errors import (
    DatasetChecksumMismatchError,
    SafeTensorsValidationError,
    TrainingCUDAMemoryError,
    TrainingExecutionError,
    TrainingHardwareCapabilityError,
    TrainingSubprocessCrashError,
    TrainingTimeoutError,
)
from aegisai.training.execution.protocols import StepMetrics
from aegisai.training.execution.telemetry import NumericTelemetryEmitter

logger = logging.getLogger(__name__)

# Map error string names back to strongly-typed exceptions
ERROR_MAP: dict[str, type[TrainingExecutionError]] = {
    "TrainingHardwareCapabilityError": TrainingHardwareCapabilityError,
    "DatasetChecksumMismatchError": DatasetChecksumMismatchError,
    "TrainingCUDAMemoryError": TrainingCUDAMemoryError,
    "TrainingTimeoutError": TrainingTimeoutError,
    "SafeTensorsValidationError": SafeTensorsValidationError,
    "TrainingSubprocessCrashError": TrainingSubprocessCrashError,
}


def _find_training_python_executable() -> str:
    """Find dedicated training virtualenv python binary if present, else fallback."""
    # Check dedicated training-runtime virtualenv
    candidate = Path("E:/AegisAI/services/training-runtime/.venv/Scripts/python.exe")
    if candidate.exists():
        return str(candidate)
    candidate_unix = Path("E:/AegisAI/services/training-runtime/.venv/bin/python")
    if candidate_unix.exists():
        return str(candidate_unix)
    return sys.executable


class TrainingSubprocessSupervisor:
    """Spawns, monitors, streams telemetry from, and cleans up an isolated training subprocess."""

    def __init__(self, plan: TrainingJobPlan, python_executable: str | None = None) -> None:
        self.plan = plan
        self.python_executable = python_executable or _find_training_python_executable()
        self.process: asyncio.subprocess.Process | None = None
        self._terminated = False

    async def execute(
        self,
        timeout_seconds: int = 7200,
        step_timeout_seconds: float = 300.0,
    ) -> AsyncGenerator[StepMetrics | dict[str, Any], None]:
        """
        Execute training in an isolated subprocess, streaming StepMetrics and final events.

        Yields:
            StepMetrics for periodic step events or dict for final completion event.
        """
        # 1. Serialize training plan to JSON file in staging directory
        staging_dir = Path(self.plan.output_staging_dir)
        staging_dir.mkdir(parents=True, exist_ok=True)
        plan_path = staging_dir / "training_plan.json"

        with open(plan_path, "w", encoding="utf-8") as f:
            f.write(json.dumps(asdict(self.plan), default=str))

        # 2. Build scrubbed environment (prevent secret leakage into child process)
        clean_env = {
            "PATH": os.environ.get("PATH", ""),
            "PYTHONPATH": os.environ.get("PYTHONPATH", "."),
            "SYSTEMROOT": os.environ.get("SYSTEMROOT", ""),
            "USERPROFILE": os.environ.get("USERPROFILE", ""),
            "HOME": os.environ.get("HOME", ""),
            "APPDATA": os.environ.get("APPDATA", ""),
            "LOCALAPPDATA": os.environ.get("LOCALAPPDATA", ""),
            "TEMP": os.environ.get("TEMP", "E:/AegisAI/.cache/tmp"),
            "TMP": os.environ.get("TMP", "E:/AegisAI/.cache/tmp"),
            "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES", "0"),
        }

        cmd = [
            self.python_executable,
            "-m",
            "aegisai.training.execution.runner",
            "--plan",
            str(plan_path),
        ]

        kwargs: dict[str, Any] = {
            "stdout": asyncio.subprocess.PIPE,
            "stderr": asyncio.subprocess.PIPE,
            "env": clean_env,
        }
        if os.name == "posix":
            kwargs["start_new_session"] = True

        self.process = await asyncio.create_subprocess_exec(
            *cmd,
            **kwargs,
        )

        try:
            assert self.process.stdout is not None
            while True:
                # Read next line with timeout
                line_task = asyncio.create_task(self.process.stdout.readline())
                exit_task = asyncio.create_task(self.process.wait())

                done, _ = await asyncio.wait(
                    [line_task, exit_task],
                    timeout=step_timeout_seconds,
                    return_when=asyncio.FIRST_COMPLETED,
                )

                if not done:
                    # Timeout exceeded
                    line_task.cancel()
                    exit_task.cancel()
                    await self.terminate(force=True)
                    raise TrainingTimeoutError(
                        f"Subprocess stalled; no step output received for {step_timeout_seconds}s"
                    )

                if exit_task in done:
                    # Process exited
                    line_task.cancel()
                    break

                # Line received
                exit_task.cancel()
                line = line_task.result()
                if not line:
                    break

                decoded = line.decode("utf-8").strip()
                if not decoded:
                    continue

                # Parse numeric telemetry step metric
                metric = NumericTelemetryEmitter.parse_metric(decoded)
                if metric is not None:
                    yield metric
                    continue

                # Parse non-metric structured JSON events (e.g. TRAINING_COMPLETE)
                if decoded.startswith("{") and decoded.endswith("}"):
                    try:
                        event = json.loads(decoded)
                        if event.get("event_type") == "TRAINING_COMPLETE":
                            yield event
                    except json.JSONDecodeError:
                        pass

            # Await final process exit
            exit_code = await asyncio.wait_for(self.process.wait(), timeout=30.0)
            if exit_code != 0:
                assert self.process.stderr is not None
                err_data = await self.process.stderr.read()
                err_text = err_data.decode("utf-8").strip()

                # Attempt to parse structured error event from stderr
                for err_line in err_text.splitlines():
                    if err_line.startswith("{") and err_line.endswith("}"):
                        try:
                            err_json = json.loads(err_line)
                            err_cls_name = err_json.get("error_type", "")
                            msg = err_json.get("error_message", err_text)
                            exc_cls = ERROR_MAP.get(err_cls_name, TrainingSubprocessCrashError)
                            raise exc_cls(msg)
                        except json.JSONDecodeError:
                            pass

                raise TrainingSubprocessCrashError(
                    f"Training subprocess failed with exit code {exit_code}: {err_text[:300]}"
                )

        except asyncio.CancelledError:
            await self.terminate(force=False)
            raise
        except Exception:
            if self.process and self.process.returncode is None:
                await self.terminate(force=True)
            raise

    async def terminate(self, force: bool = False, grace_period_seconds: float = 5.0) -> None:
        """Gracefully terminate with SIGTERM then escalate to SIGKILL if deadline exceeded.

        On Linux/POSIX, signals the entire process group to ensure child and grandchild
        worker processes (e.g. DataLoader workers) are terminated without leaving orphans.
        Audit reference: ENV-DEF-001 (Phase 8.7Q Linux Process Control Qualification).
        """
        if self._terminated or not self.process or self.process.returncode is not None:
            return

        self._terminated = True
        pid = self.process.pid

        # POSIX process group termination
        if os.name == "posix" and hasattr(os, "killpg") and hasattr(os, "getpgid"):
            with contextlib.suppress(ProcessLookupError, Exception):
                getpgid_fn = os.getpgid
                killpg_fn = os.killpg
                sigkill_val = getattr(signal, "SIGKILL", signal.SIGTERM)
                pgid = getpgid_fn(pid)
                # Never signal our own group: a worker that shares it would take the
                # API process down too. Fall through to the single-PID path instead.
                if pgid != getpgid_fn(0):
                    if not force:
                        killpg_fn(pgid, signal.SIGTERM)
                        try:
                            await asyncio.wait_for(
                                self.process.wait(), timeout=grace_period_seconds
                            )
                            return
                        except TimeoutError:
                            pass

                    killpg_fn(pgid, sigkill_val)
                    await self.process.wait()
                    return

        # Windows / standard PID fallback
        with contextlib.suppress(ProcessLookupError, Exception):
            if not force:
                self.process.terminate()
                try:
                    await asyncio.wait_for(self.process.wait(), timeout=grace_period_seconds)
                    return
                except TimeoutError:
                    pass

            self.process.kill()
            await self.process.wait()
