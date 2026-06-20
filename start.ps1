param(
    [int]$Port = 8788
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
$LocalPython = Join-Path $Root ".venv\Scripts\python.exe"
$TrainingPython = Join-Path $Root "..\YOLO model training\.venv\Scripts\python.exe"
$BallPython = Join-Path $Root "..\ball_detection_evolution_process\.venv\Scripts\python.exe"
$CodexPython = Join-Path $env:USERPROFILE ".cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe"

if (Test-Path $LocalPython) {
    $Python = $LocalPython
} elseif (Test-Path $BallPython) {
    $Python = $BallPython
} elseif (Test-Path $TrainingPython) {
    $Python = $TrainingPython
} elseif (Test-Path $CodexPython) {
    $Python = $CodexPython
} else {
    $Python = "python"
}

& $Python (Join-Path $Root "app.py") --port $Port
