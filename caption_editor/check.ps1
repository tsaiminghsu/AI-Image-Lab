# Offline checks for Caption Editor Lite: backend pytest -> ruff -> frontend typecheck -> build.
# No GPU, no ComfyUI, no network (after the first npm install).
#   powershell -ExecutionPolicy Bypass -File caption_editor\check.ps1
$ErrorActionPreference = "Stop"
$py = Join-Path $PSScriptRoot "backend\.venv\Scripts\python.exe"
$ruffPy = Join-Path $PSScriptRoot "..\.venv-dev\Scripts\python.exe"

if (-not (Test-Path $py)) {
    Write-Host "backend venv not found. Create it with:"
    Write-Host "    uv venv caption_editor\backend\.venv --python 3.11"
    Write-Host "    uv pip install --python caption_editor\backend\.venv\Scripts\python.exe -r caption_editor\backend\requirements-dev.txt"
    exit 1
}

function Invoke-Step([string]$Name, [scriptblock]$Body) {
    Write-Host "==> $Name"
    & $Body
    if ($LASTEXITCODE -ne 0) { Write-Host "FAILED: $Name"; exit 1 }
}

Push-Location $PSScriptRoot
try {
    Invoke-Step "pytest" { & $py -m pytest backend -c backend\pytest.ini }
    if (Test-Path $ruffPy) {
        Invoke-Step "ruff check" { & $ruffPy -m ruff check backend }
        Invoke-Step "ruff format --check" { & $ruffPy -m ruff format --check backend }
    } else {
        Write-Host "(skipping ruff: ..\.venv-dev not found)"
    }
    Push-Location frontend
    try {
        if (-not (Test-Path node_modules)) { Invoke-Step "npm install" { npm install --no-audit --no-fund } }
        Invoke-Step "typecheck" { npm run typecheck }
        $env:NEXT_TELEMETRY_DISABLED = "1"
        Invoke-Step "build" { npm run build }
    } finally {
        Pop-Location
    }
    Write-Host ""
    Write-Host "all checks passed"
} finally {
    Pop-Location
}
