$ErrorActionPreference = 'Stop'
$TargetScript = Join-Path $PSScriptRoot 'nexus-ai-multimodal-developer\start-backend.ps1'
& $TargetScript
