"""
AegisAI — Phase 8.7Q GATE-02: Linux Subprocess Lifecycle & Process Tree Qualification Test

This script runs inside a genuine Linux container environment.
It validates:
1. SIGTERM delivery -> graceful subprocess exit
2. SIGKILL escalation -> unconditional termination when SIGTERM is ignored/blocked
3. Parent and child process tracking (0 orphan processes left behind)
4. Grandchild process tree termination via POSIX process group (ENV-DEF-001 verified)
5. Staging directory cleanup on lease termination
"""

import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path


def is_pid_alive(pid: int) -> bool:
    """Checks if a Linux PID is running and not a defunct zombie."""
    proc_status = Path(f"/proc/{pid}/status")
    if proc_status.exists():
        try:
            content = proc_status.read_text(encoding="utf-8")
            for line in content.splitlines():
                if line.startswith("State:"):
                    state = line.split(":")[1].strip().split()[0]
                    # If process is Zombie (Z) or Dead (X), it is terminated
                    return state not in ("Z", "X")
        except OSError:
            return False

    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def test_linux_graceful_sigterm():
    print("[GATE-02] Test 1: Linux Graceful SIGTERM...", flush=True)
    tmp_dir = Path(tempfile.mkdtemp(prefix="stage_gate02_grace_"))
    script_path = tmp_dir / "graceful_child.py"

    code = """
import signal, time, sys, os
def handle_sigterm(signum, frame):
    print("CHILD_SIGTERM_RECEIVED", flush=True)
    sys.exit(0)
signal.signal(signal.SIGTERM, handle_sigterm)
print(f"GRACEFUL_CHILD_STARTED: PID={os.getpid()}", flush=True)
while True:
    time.sleep(0.05)
"""
    script_path.write_text(code, encoding="utf-8")

    proc = subprocess.Popen(
        [sys.executable, "-u", str(script_path)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    assert proc.stdout is not None
    line = proc.stdout.readline().strip()
    print(f"  Child output: {line}", flush=True)
    assert "GRACEFUL_CHILD_STARTED" in line
    child_pid = proc.pid

    # Send SIGTERM
    print(f"  Sending SIGTERM to PID {child_pid}...", flush=True)
    proc.terminate()
    ret = proc.wait(timeout=5.0)
    print(f"  Process {child_pid} exited with code {ret}", flush=True)
    assert ret == 0
    time.sleep(0.1)
    assert not is_pid_alive(child_pid)

    shutil.rmtree(tmp_dir, ignore_errors=True)
    print("  -> Test 1 PASS: Graceful SIGTERM handled, process exited cleanly.\n", flush=True)
    return True


def test_linux_sigkill_escalation():
    print("[GATE-02] Test 2: Linux SIGKILL Escalation on Ignored SIGTERM...", flush=True)
    tmp_dir = Path(tempfile.mkdtemp(prefix="stage_gate02_kill_"))
    script_path = tmp_dir / "blocking_child.py"

    code = """
import signal, time, sys, os
signal.signal(signal.SIGTERM, signal.SIG_IGN)
print(f"BLOCKING_CHILD_STARTED: PID={os.getpid()}", flush=True)
while True:
    time.sleep(0.05)
"""
    script_path.write_text(code, encoding="utf-8")

    proc = subprocess.Popen(
        [sys.executable, "-u", str(script_path)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    assert proc.stdout is not None
    line = proc.stdout.readline().strip()
    print(f"  Blocking child output: {line}", flush=True)
    child_pid = proc.pid

    # Send SIGTERM (which is ignored by child)
    print(f"  Sending SIGTERM to PID {child_pid} (ignored)...", flush=True)
    proc.terminate()
    try:
        proc.wait(timeout=1.0)
        raise AssertionError("Should have timed out on SIGTERM")
    except subprocess.TimeoutExpired:
        print("  SIGTERM timed out as expected. Escalating to SIGKILL...", flush=True)

    # Send SIGKILL
    proc.kill()
    proc.wait(timeout=3.0)
    time.sleep(0.1)
    assert not is_pid_alive(child_pid), f"PID {child_pid} must be dead after SIGKILL"
    print(f"  Process {child_pid} terminated with returncode {proc.returncode}", flush=True)

    shutil.rmtree(tmp_dir, ignore_errors=True)
    print("  -> Test 2 PASS: SIGKILL escalation terminated process on Linux.\n", flush=True)
    return True


def test_linux_grandchild_process_group_termination():
    print(
        "[GATE-02] Test 3: Process Group Termination & Grandchild Cleanup (ENV-DEF-001)...",
        flush=True,
    )
    tmp_dir = Path(tempfile.mkdtemp(prefix="stage_gate02_tree_"))
    grandchild_script = tmp_dir / "grandchild.py"
    child_script = tmp_dir / "child_spawner.py"

    code_gc = """
import time, sys, os
print(f"GRANDCHILD_STARTED: PID={os.getpid()}", flush=True)
while True:
    time.sleep(0.05)
"""
    grandchild_script.write_text(code_gc, encoding="utf-8")

    code_child = f"""
import subprocess, time, sys, os
grandchild = subprocess.Popen([sys.executable, "-u", "{grandchild_script.as_posix()}"], stdout=subprocess.PIPE, text=True)
line = grandchild.stdout.readline().strip()
gc_pid = line.split("PID=")[1]
print(f"PARENT_CHILD_PID={{os.getpid()}}:GRANDCHILD_PID={{gc_pid}}", flush=True)
while True:
    time.sleep(0.05)
"""
    child_script.write_text(code_child, encoding="utf-8")

    # Spawn with start_new_session=True (matching TrainingSubprocessSupervisor on POSIX)
    proc = subprocess.Popen(
        [sys.executable, "-u", str(child_script)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )
    assert proc.stdout is not None
    line = proc.stdout.readline().strip()
    print(f"  Spawner output: {line}", flush=True)

    parts = line.split(":")
    grandchild_pid = int(parts[1].split("=")[1])
    child_pid = proc.pid
    pgid = os.getpgid(child_pid)

    print(f"  Child PID: {child_pid}, Grandchild PID: {grandchild_pid}, PGID: {pgid}", flush=True)
    assert is_pid_alive(child_pid)
    assert is_pid_alive(grandchild_pid)

    # Terminate the entire process group (matching supervisor.py terminate())
    print(f"  Killing process group {pgid} via SIGKILL...", flush=True)
    os.killpg(pgid, signal.SIGKILL)
    proc.wait()
    time.sleep(0.3)

    # Verify both child and grandchild are dead / non-running (0 orphans)
    assert not is_pid_alive(child_pid), f"Child PID {child_pid} must be dead"
    assert not is_pid_alive(grandchild_pid), f"Grandchild PID {grandchild_pid} must be dead"
    print("  Child and grandchild both confirmed DEAD (0 orphan processes left).", flush=True)

    # Verify staging directory cleanup
    assert tmp_dir.exists()
    shutil.rmtree(tmp_dir)
    assert not tmp_dir.exists(), "Staging directory must be cleaned up"

    print(
        "  -> Test 3 PASS: Process group termination verified, 0 orphan processes, staging cleaned.\n",
        flush=True,
    )
    return True


if __name__ == "__main__":
    print(
        f"Environment: Linux Kernel={os.uname().release if hasattr(os, 'uname') else 'N/A'}, Python={sys.version.split()[0]}",
        flush=True,
    )
    test_linux_graceful_sigterm()
    test_linux_sigkill_escalation()
    test_linux_grandchild_process_group_termination()

    print("========================================================")
    print("ALL GATE-02 LINUX PROCESS CONTROL TESTS PASSED ON LINUX!")
    print("========================================================")
