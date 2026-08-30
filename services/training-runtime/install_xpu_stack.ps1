$ErrorActionPreference = "Stop"
$env:PIP_CACHE_DIR = "E:\AegisAI\.cache\pip"
$env:TEMP = "E:\AegisAI\.cache\tmp"
$env:TMP = "E:\AegisAI\.cache\tmp"

Write-Host "=== Installing PyTorch XPU Wheel into training-runtime .venv ==="
& "E:\AegisAI\services\training-runtime\.venv\Scripts\pip.exe" install `
    --cache-dir "E:\AegisAI\.cache\pip" `
    torch torchvision torchaudio `
    --index-url "https://download.pytorch.org/whl/xpu"

Write-Host "=== Installing Transformers, PEFT, Accelerate ==="
& "E:\AegisAI\services\training-runtime\.venv\Scripts\pip.exe" install `
    --cache-dir "E:\AegisAI\.cache\pip" `
    transformers peft accelerate pytest

Write-Host "=== Installation Complete ==="
& "E:\AegisAI\services\training-runtime\.venv\Scripts\pip.exe" list
