"""
AegisAI — PostgreSQL Database Backup & Restore Utility (Beta Closure 5.4E)

Provides:
- Automated pg_dump backup with SHA-256 checksum generation
- Automated restore verification to a test/staging database
- Retention policy enforcement (pruning backups older than retention_days)

Usage:
  # Create a backup
  python scripts/db_backup_restore.py backup --db-url postgresql://user:pass@localhost:5432/aegisai

  # Verify and restore a backup into test database
  python scripts/db_backup_restore.py verify-restore --backup-file backups/backup_20260825_120000.sql --target-url postgresql://user:pass@localhost:5432/aegisai_restore_test

  # Prune backups older than 7 days
  python scripts/db_backup_restore.py prune --retention-days 7
"""

from __future__ import annotations

import argparse
import hashlib
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlparse

BACKUP_DIR = Path("backups")


def compute_sha256(file_path: Path) -> str:
    """Compute SHA-256 checksum of a file."""
    sha256 = hashlib.sha256()
    with open(file_path, "rb") as f:
        while chunk := f.read(65536):
            sha256.update(chunk)
    return sha256.hexdigest()


def parse_db_url(db_url: str) -> dict[str, str | int]:
    """Parse PostgreSQL URL into connection parameters."""
    # Strip asyncpg driver prefix if present
    clean_url = db_url.replace("postgresql+asyncpg://", "postgresql://")
    parsed = urlparse(clean_url)
    return {
        "host": parsed.hostname or "localhost",
        "port": parsed.port or 5432,
        "user": parsed.username or "aegisai",
        "password": parsed.password or "",
        "dbname": parsed.path.lstrip("/") or "aegisai",
    }


def create_backup(db_url: str, backup_dir: Path = BACKUP_DIR) -> Path:
    """Execute pg_dump to create a consistent SQL backup."""
    backup_dir.mkdir(parents=True, exist_ok=True)
    params = parse_db_url(db_url)
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    backup_file = backup_dir / f"aegisai_backup_{params['dbname']}_{timestamp}.sql"
    checksum_file = backup_file.with_suffix(".sql.sha256")

    print(f"[*] Starting backup of database '{params['dbname']}' on {params['host']}:{params['port']}...")
    env = os.environ.copy()
    if params["password"]:
        env["PGPASSWORD"] = str(params["password"])

    # Try local pg_dump first, then docker container fallback
    local_cmd = [
        "pg_dump",
        "-h", str(params["host"]),
        "-p", str(params["port"]),
        "-U", str(params["user"]),
        "-d", str(params["dbname"]),
        "--no-owner",
        "--no-acl",
        "-F", "p",
        "-f", str(backup_file),
    ]

    start_time = time.perf_counter()
    try:
        result = subprocess.run(local_cmd, env=env, capture_output=True, text=True, check=False)
        if result.returncode != 0:
            raise FileNotFoundError("Local pg_dump failed or exited with error")
    except FileNotFoundError:
        # Fallback to docker container
        print("    [~] Local pg_dump not found; falling back to Docker container 'aegisai-postgres'...")
        docker_cmd = [
            "docker", "exec", "-e", f"PGPASSWORD={params['password']}",
            "aegisai-postgres", "pg_dump",
            "-U", str(params["user"]),
            "-d", str(params["dbname"]),
            "--no-owner", "--no-acl", "-F", "p",
        ]
        result = subprocess.run(docker_cmd, capture_output=True, text=True, check=False)
        if result.returncode != 0:
            print(f"[!] Docker pg_dump failed with exit code {result.returncode}:")
            print(result.stderr)
            sys.exit(1)
        backup_file.write_text(result.stdout, encoding="utf-8")

    elapsed = time.perf_counter() - start_time
    if not backup_file.exists() or backup_file.stat().st_size == 0:
        print("[!] Backup file was not created or is 0 bytes.")
        sys.exit(1)

    checksum = compute_sha256(backup_file)
    with open(checksum_file, "w", encoding="utf-8") as f:
        f.write(f"{checksum}  {backup_file.name}\n")

    size_kb = backup_file.stat().st_size / 1024
    print(f"[+] Backup created successfully: {backup_file} ({size_kb:.2f} KB in {elapsed:.2f}s)")
    print(f"[+] SHA-256: {checksum}")
    return backup_file


def verify_restore(backup_file: Path, target_db_url: str) -> bool:
    """Restore a backup file into a target database to verify recoverability."""
    if not backup_file.exists():
        print(f"[!] Backup file not found: {backup_file}")
        return False

    checksum_file = backup_file.with_suffix(".sql.sha256")
    if checksum_file.exists():
        expected_checksum = checksum_file.read_text(encoding="utf-8").split()[0].strip()
        actual_checksum = compute_sha256(backup_file)
        if expected_checksum != actual_checksum:
            print(f"[!] Checksum mismatch! Expected {expected_checksum}, got {actual_checksum}")
            return False
        print(f"[+] Checksum verified: {actual_checksum}")

    params = parse_db_url(target_db_url)
    print(f"[*] Verifying restore into target database '{params['dbname']}'...")
    env = os.environ.copy()
    if params["password"]:
        env["PGPASSWORD"] = str(params["password"])

    start_time = time.perf_counter()
    local_cmd = [
        "psql",
        "-h", str(params["host"]),
        "-p", str(params["port"]),
        "-U", str(params["user"]),
        "-d", str(params["dbname"]),
        "-f", str(backup_file),
        "-v", "ON_ERROR_STOP=1",
    ]

    try:
        result = subprocess.run(local_cmd, env=env, capture_output=True, text=True, check=False)
        if result.returncode != 0:
            raise FileNotFoundError("Local psql failed or not found")
    except FileNotFoundError:
        print("    [~] Local psql not found; restoring via Docker container 'aegisai-postgres'...")
        sql_content = backup_file.read_text(encoding="utf-8")
        docker_cmd = [
            "docker", "exec", "-i", "-e", f"PGPASSWORD={params['password']}",
            "aegisai-postgres", "psql",
            "-U", str(params["user"]),
            "-d", str(params["dbname"]),
            "-v", "ON_ERROR_STOP=1",
        ]
        result = subprocess.run(docker_cmd, input=sql_content, capture_output=True, text=True, check=False)
        if result.returncode != 0:
            print(f"[!] Docker restore failed with exit code {result.returncode}:")
            print(result.stderr)
            return False

    elapsed = time.perf_counter() - start_time
    print(f"[+] Restore verification PASSED in {elapsed:.2f}s.")
    return True


def prune_backups(backup_dir: Path = BACKUP_DIR, retention_days: int = 7) -> int:
    """Prune backup files older than retention_days."""
    if not backup_dir.exists():
        return 0

    now = time.time()
    cutoff = now - (retention_days * 86400)
    pruned = 0

    for file in backup_dir.glob("aegisai_backup_*"):
        if file.stat().st_mtime < cutoff:
            file.unlink()
            pruned += 1
            print(f"[-] Pruned expired backup: {file.name}")

    print(f"[+] Prune complete. {pruned} file(s) removed (retention policy: {retention_days} days).")
    return pruned


def main() -> None:
    parser = argparse.ArgumentParser(description="AegisAI PostgreSQL Backup & Restore Utility")
    subparsers = parser.add_subparsers(dest="command", required=True)

    # Backup command
    backup_parser = subparsers.add_parser("backup", help="Create a database backup")
    backup_parser.add_argument("--db-url", default=os.getenv("DATABASE_URL", "postgresql://aegisai:aegisai_dev@localhost:5432/aegisai"))
    backup_parser.add_argument("--dir", default=str(BACKUP_DIR))

    # Restore verification command
    restore_parser = subparsers.add_parser("verify-restore", help="Verify and restore backup to target database")
    restore_parser.add_argument("--backup-file", required=True, type=Path)
    restore_parser.add_argument("--target-url", default=os.getenv("TEST_DATABASE_URL", "postgresql://aegisai:aegisai_dev@localhost:5432/aegisai_restore_test"))

    # Prune command
    prune_parser = subparsers.add_parser("prune", help="Prune backups older than retention period")
    prune_parser.add_argument("--retention-days", default=7, type=int)
    prune_parser.add_argument("--dir", default=str(BACKUP_DIR))

    args = parser.parse_args()

    if args.command == "backup":
        create_backup(args.db_url, Path(args.dir))
    elif args.command == "verify-restore":
        success = verify_restore(args.backup_file, args.target_url)
        sys.exit(0 if success else 1)
    elif args.command == "prune":
        prune_backups(Path(args.dir), args.retention_days)


if __name__ == "__main__":
    main()
