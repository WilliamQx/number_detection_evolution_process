param()

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
$Python312 = "C:\Users\Willi\AppData\Local\Programs\Python\Python312\python.exe"
$VenvPython = Join-Path $Root ".venv\Scripts\python.exe"

if (-not (Test-Path $VenvPython)) {
    if (-not (Test-Path $Python312)) {
        throw "Python 3.12 was not found at $Python312"
    }
    & $Python312 -m venv (Join-Path $Root ".venv")
}

& $VenvPython -m pip install --upgrade pip
& $VenvPython -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
& $VenvPython -m pip install -r (Join-Path $Root "requirements.txt")

Write-Host "Environment ready: $VenvPython"
