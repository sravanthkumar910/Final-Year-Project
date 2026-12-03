$ErrorActionPreference = 'Stop'
$ProjectRoot = if ($PSScriptRoot) { $PSScriptRoot } else { Split-Path -Parent $MyInvocation.MyCommand.Path }
Set-Location $ProjectRoot
$env:PYTHONPATH = $ProjectRoot

# Default to 8001 to avoid Windows socket conflict on 8000
$Port = if ($env:PORT) { $env:PORT } else { 8001 }

$VenvPython = Join-Path $ProjectRoot '.venv\Scripts\python.exe'
$ParentVenvPython = Join-Path (Split-Path -Parent $ProjectRoot) '.venv\Scripts\python.exe'
if (Test-Path $VenvPython) {
    Write-Host "Starting NEXUS AI Backend on http://127.0.0.1:$Port with: $VenvPython" -ForegroundColor Green
    & $VenvPython -m uvicorn backend.app.main:app --app-dir $ProjectRoot --host 127.0.0.1 --port $Port
} elseif (Test-Path $ParentVenvPython) {
    Write-Host "Starting NEXUS AI Backend on http://127.0.0.1:$Port with: $ParentVenvPython" -ForegroundColor Green
    & $ParentVenvPython -m uvicorn backend.app.main:app --app-dir $ProjectRoot --host 127.0.0.1 --port $Port
} else {
    Write-Host "Starting NEXUS AI Backend on http://127.0.0.1:$Port with system python..." -ForegroundColor Yellow
    python -m uvicorn backend.app.main:app --app-dir $ProjectRoot --host 127.0.0.1 --port $Port
}
