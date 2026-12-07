<#
.SYNOPSIS
    Launches Raon-1-nano-npu v0.3.0 GameMode FLM server and interactive RPG Sandbox UI.
#>
[CmdletBinding()]
param(
    [ValidateSet("4k", "8k", "12k")]
    [string]$Scale = "8k",
    [int]$FlmPort = 52631,
    [int]$UiPort = 8080,
    [int]$CtxLen = 65536
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path $PSScriptRoot -Parent
Push-Location $RepoRoot

$env:RAON_GAME_MODE = "1"
$env:RAON_PREFIX_CACHE_MB = "2048"
$env:RAON_PREFIX_STRIDE = "512"

$Listening = Get-NetTCPConnection -LocalPort $FlmPort -State Listen -ErrorAction SilentlyContinue
if (-not $Listening) {
    Write-Host "[demo] Starting flm.exe (Raon-1-nano-npu v0.3.0 GameMode, PrefixCache=2048MiB, Stride=512) on port $FlmPort..."
    Start-Process pwsh -ArgumentList @(
        "-NoProfile", "-ExecutionPolicy", "Bypass", "-File",
        (Join-Path $RepoRoot "scripts\run_server.ps1"),
        "-GameMode", "-ModelHome", (Join-Path $RepoRoot "artifacts\flm_home"),
        "-CtxLen", "$CtxLen", "-Port", "$FlmPort"
    ) -WindowStyle Minimized

    $Ready = $false
    for ($i = 0; $i -lt 60; $i++) {
        try {
            $r = Invoke-WebRequest -Uri "http://127.0.0.1:$FlmPort/v1/models" -TimeoutSec 2 -UseBasicParsing
            if ($r.StatusCode -eq 200) { $Ready = $true; break }
        } catch {}
        Start-Sleep -Seconds 1
    }
    if (-not $Ready) { throw "flm.exe server did not become ready on port $FlmPort" }
}

Write-Host "[demo] Starting Interactive RPG Sandbox UI on http://127.0.0.1:$UiPort (scale=$Scale)..."
& (Join-Path $RepoRoot ".venv\Scripts\python.exe") (Join-Path $PSScriptRoot "server.py") --port $UiPort --flm-endpoint "http://127.0.0.1:$FlmPort/v1/chat/completions" --scale $Scale
Pop-Location
