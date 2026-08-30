$ErrorActionPreference = "Stop"
$env:PIP_CACHE_DIR = "E:\AegisAI\.cache\pip"
$env:TEMP = "E:\AegisAI\.cache\tmp"
$env:TMP = "E:\AegisAI\.cache\tmp"

Write-Host "=== Installing Official PyTorch XPU Wheel from download.pytorch.org ==="
& "E:\AegisAI\services\training-runtime\.venv\Scripts\pip.exe" install `
    --cache-dir "E:\AegisAI\.cache\pip" `
    --default-timeout 180 `
    --retries 10 `
    torch torchvision torchaudio `
    --index-url "https://download.pytorch.org/whl/xpu" `
    --upgrade

Write-Host "=== PyTorch XPU Install Finished ==="
& "E:\AegisAI\services\training-runtime\.venv\Scripts\python.exe" -c "import torch; print('Torch Version:', torch.__version__); print('Has XPU:', hasattr(torch, 'xpu')); print('torch.xpu.is_available():', torch.xpu.is_available() if hasattr(torch, 'xpu') else False)"
