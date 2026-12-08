<#
.SYNOPSIS
    Launches FastFlowLM (flm.exe) OpenAI-compatible server with the Raon-1-nano XDNA 2 NPU extension.

.EXAMPLE
    .\run_server.ps1 -GameMode -ModelHome C:\models\flm_home -CtxLen 65536
#>
[CmdletBinding()]
param(
    [string]$BundleDir = "",
    [string]$ModelHome = "",
    [string]$ModelTag = "raon1-nano:3.1b",
    [int]$Port = 52629,
    [int]$CtxLen = 65536,
    [switch]$GameMode,
    [int]$PrefixCacheMb = 0,
    [string]$FlmExe = ""
)

$ErrorActionPreference = "Stop"

# Resolve bundle directory: either next to this script (prebuilt release zip) or build\bundle (source repo).
if ([string]::IsNullOrWhiteSpace($BundleDir)) {
    if (Test-Path (Join-Path $PSScriptRoot "extension.json")) {
        $BundleDir = $PSScriptRoot
    } else {
        $RepoRoot = Split-Path $PSScriptRoot -Parent
        $BundleDir = Join-Path $RepoRoot "build\bundle"
    }
}
$BundleDir = (Resolve-Path $BundleDir -ErrorAction Stop).Path

$ExtManifest = Join-Path $BundleDir "extension.json"
$ExtDll = Join-Path $BundleDir "raon_model_extension.dll"
if (-not (Test-Path $ExtManifest) -or -not (Test-Path $ExtDll)) {
    throw "Extension bundle incomplete in '$BundleDir'. Expected extension.json and raon_model_extension.dll."
}

$ModelVariantName = if ($ModelTag -match "q4ple") { "Raon-1-nano-NPU2-Q4PLE" } else { "Raon-1-nano-NPU2" }

# Resolve FLM_MODEL_PATH root containing models\<ModelVariantName>\.
if ([string]::IsNullOrWhiteSpace($ModelHome)) {
    if (-not [string]::IsNullOrWhiteSpace($env:FLM_MODEL_PATH)) {
        $ModelHome = $env:FLM_MODEL_PATH
    } elseif (Test-Path (Join-Path (Get-Location) "models\$ModelVariantName\model.q4nx")) {
        $ModelHome = (Get-Location).Path
    } else {
        $RepoRoot = Split-Path $PSScriptRoot -Parent
        $DefaultArtifactsHome = Join-Path $RepoRoot "artifacts\flm_home"
        if (Test-Path (Join-Path $DefaultArtifactsHome "models\$ModelVariantName\model.q4nx")) {
            $ModelHome = $DefaultArtifactsHome
        } elseif (Test-Path (Join-Path $PSScriptRoot "flm_home\models\$ModelVariantName\model.q4nx")) {
            $ModelHome = Join-Path $PSScriptRoot "flm_home"
        } else {
            throw "Could not find 'models\$ModelVariantName\model.q4nx'. Pass -ModelHome <flm_home_dir> or set `$env:FLM_MODEL_PATH."
        }
    }
}

$ModelDir = Join-Path $ModelHome "models\$ModelVariantName"
$ModelQ4nx = Join-Path $ModelDir "model.q4nx"
if (-not (Test-Path $ModelQ4nx)) {
    throw "Missing '$ModelQ4nx'. Pull via 'flm.exe --model-extension .\extension.json pull $ModelTag' or convert KRAFTON/Raon-1-nano first."
}

# Locate flm.exe binary.
if ([string]::IsNullOrWhiteSpace($FlmExe)) {
    $Cmd = Get-Command "flm.exe" -ErrorAction SilentlyContinue
    if ($null -eq $Cmd) {
        $Cmd = Get-Command "flm" -ErrorAction SilentlyContinue
    }
    if ($null -ne $Cmd) {
        $FlmExe = $Cmd.Source
    } else {
        $DefaultFlm = Join-Path $env:ProgramFiles "flm\flm.exe"
        if (Test-Path $DefaultFlm) {
            $FlmExe = $DefaultFlm
        } else {
            throw "flm.exe not found on PATH or in '$DefaultFlm'. Install FastFlowLM v1.0.14+ or pass -FlmExe."
        }
    }
}

$env:FLM_MODEL_PATH = (Resolve-Path $ModelHome).Path
if ($GameMode) {
    $env:RAON_GAME_MODE = "1"
}
if ($PrefixCacheMb -gt 0) {
    $env:RAON_PREFIX_CACHE_MB = "$PrefixCacheMb"
}

Write-Host "[raon-launcher] flm.exe    : $FlmExe"
Write-Host "[raon-launcher] extension  : $ExtManifest"
Write-Host "[raon-launcher] model_home : $($env:FLM_MODEL_PATH)"
Write-Host "[raon-launcher] model_tag  : $ModelTag"
Write-Host "[raon-launcher] endpoint   : http://127.0.0.1:$Port/v1 (ctx_len=$CtxLen, game_mode=$([bool]$GameMode))"

& $FlmExe --model-extension $ExtManifest serve $ModelTag --port $Port --ctx-len $CtxLen
exit $LASTEXITCODE
