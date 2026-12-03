$ErrorActionPreference = 'Stop'
$ProjectRoot = if ($PSScriptRoot) { $PSScriptRoot } else { Split-Path -Parent $MyInvocation.MyCommand.Path }
if (-not $ProjectRoot) { $ProjectRoot = "d:\Capstone - project - 001\nexus-ai-multimodal-developer\nexus-ai-multimodal-developer" }
$FrontendRoot = Join-Path $ProjectRoot 'frontend'
Set-Location $FrontendRoot
$env:VITE_API_PROXY_TARGET = 'http://127.0.0.1:8001'
Write-Host "Starting NEXUS AI Frontend at http://127.0.0.1:5173 (Proxying /api to $env:VITE_API_PROXY_TARGET) ..." -ForegroundColor Green
npm run dev -- --host 127.0.0.1 --port 5173
