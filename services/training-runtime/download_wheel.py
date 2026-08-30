"""
download_wheel.py — Resilient chunked downloader with resume for large PyTorch wheels.
"""

import os
import sys
import time
import urllib.request

URL = "https://download.pytorch.org/whl/xpu/torch-2.13.0%2Bxpu-cp311-cp311-win_amd64.whl"
DEST = r"E:\AegisAI\.cache\pip\torch-2.13.0+xpu-cp311-cp311-win_amd64.whl"

os.makedirs(os.path.dirname(DEST), exist_ok=True)
downloaded_bytes = os.path.getsize(DEST) if os.path.exists(DEST) else 0

req = urllib.request.Request(URL)
if downloaded_bytes > 0:
    req.headers["Range"] = f"bytes={downloaded_bytes}-"
    print(f"Resuming download from byte {downloaded_bytes:,}...")
else:
    print("Starting fresh download...")

t0 = time.time()
last_report = t0
last_bytes = downloaded_bytes

try:
    with urllib.request.urlopen(req, timeout=30) as resp, open(DEST, "ab" if downloaded_bytes > 0 else "wb") as f:
        total_size = downloaded_bytes + int(resp.headers.get("Content-Length", 0))
        print(f"Target size: {total_size / (1024*1024):.2f} MB")
        
        chunk_size = 1024 * 1024  # 1 MB
        while True:
            chunk = resp.read(chunk_size)
            if not chunk:
                break
            f.write(chunk)
            downloaded_bytes += len(chunk)
            
            now = time.time()
            if now - last_report >= 5.0:
                speed_mb_s = ((downloaded_bytes - last_bytes) / (1024 * 1024)) / (now - last_report)
                pct = (downloaded_bytes / total_size) * 100 if total_size else 0
                print(f"[{pct:5.1f}%] {downloaded_bytes / (1024*1024):6.1f} / {total_size / (1024*1024):6.1f} MB @ {speed_mb_s:.2f} MB/s")
                last_report = now
                last_bytes = downloaded_bytes

    print(f"Download complete: {DEST} ({os.path.getsize(DEST):,} bytes)")
except Exception as exc:
    print(f"Download error: {exc}", file=sys.stderr)
    sys.exit(1)
