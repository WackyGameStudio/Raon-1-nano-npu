<#
.SYNOPSIS
    Packages a ready-to-run prebuilt release zip of the Raon-1-nano XDNA 2 FLM extension bundle.

.EXAMPLE
    .\scripts\package_release.ps1 -Version v0.3.0
#>
[CmdletBinding()]
param(
    [string]$Version = "v0.3.0",
    [string]$BundleDir = "",
    [string]$OutDir = ""
)

$ErrorActionPreference = "Stop"
Add-Type -AssemblyName System.IO.Compression.FileSystem

$RepoRoot = Split-Path $PSScriptRoot -Parent
if ([string]::IsNullOrWhiteSpace($BundleDir)) {
    $BundleDir = Join-Path $RepoRoot "build\bundle"
}
if ([string]::IsNullOrWhiteSpace($OutDir)) {
    $OutDir = Join-Path $RepoRoot "artifacts\releases"
}

$BundleDir = (Resolve-Path $BundleDir -ErrorAction Stop).Path
New-Item -ItemType Directory -Force -Path $OutDir | Out-Null
$OutDir = (Resolve-Path $OutDir -ErrorAction Stop).Path

$RequiredBundleFiles = @(
    "raon_model_extension.dll",
    "extension.json",
    "catalog.json",
    "xclbins\raon_decode_gemv.xclbin",
    "xclbins\raon_mla_prefill.xclbin",
    "xclbins\raon_lm_head_q8.xclbin",
    "xclbins\raon_prefill.switches"
)

$OptionalBundleFiles = @(
    "xclbins\raon_decode_q4k.xclbin",
    "xclbins\raon_decode_split.switches"
)

foreach ($RelPath in $RequiredBundleFiles) {
    $FullPath = Join-Path $BundleDir $RelPath
    if (-not (Test-Path $FullPath)) {
        throw "Required bundle file missing: '$FullPath'. Build Release and stage xclbins first."
    }
}

$RunServerScript = Join-Path $RepoRoot "scripts\run_server.ps1"
$LicenseFile = Join-Path $RepoRoot "LICENSE"
$ReadmeFile = Join-Path $RepoRoot "README.md"
foreach ($Extra in @($RunServerScript, $LicenseFile, $ReadmeFile)) {
    if (-not (Test-Path $Extra)) {
        throw "Required repository file missing: '$Extra'."
    }
}

$ArchiveName = "raon1-nano-npu-$Version-win-x64-npu2.zip"
$ArchivePath = Join-Path $OutDir $ArchiveName
$ShaPath = Join-Path $OutDir "SHA256SUMS.txt"

$StagingDir = Join-Path ([System.IO.Path]::GetTempPath()) ("raon_pkg_" + [System.Guid]::NewGuid().ToString("N"))
New-Item -ItemType Directory -Force -Path $StagingDir | Out-Null

try {
    New-Item -ItemType Directory -Force -Path (Join-Path $StagingDir "xclbins") | Out-Null
    foreach ($RelPath in $RequiredBundleFiles) {
        Copy-Item -Path (Join-Path $BundleDir $RelPath) -Destination (Join-Path $StagingDir $RelPath) -Force
    }
    foreach ($RelPath in $OptionalBundleFiles) {
        $OptSrc = Join-Path $BundleDir $RelPath
        if (Test-Path $OptSrc) {
            Copy-Item -Path $OptSrc -Destination (Join-Path $StagingDir $RelPath) -Force
        }
    }
    Copy-Item -Path $RunServerScript -Destination (Join-Path $StagingDir "run_server.ps1") -Force
    Copy-Item -Path $LicenseFile -Destination (Join-Path $StagingDir "LICENSE") -Force
    Copy-Item -Path $ReadmeFile -Destination (Join-Path $StagingDir "README.md") -Force

    if (Test-Path $ArchivePath) {
        Remove-Item -Path $ArchivePath -Force
    }
    [System.IO.Compression.ZipFile]::CreateFromDirectory(
        $StagingDir,
        $ArchivePath,
        [System.IO.Compression.CompressionLevel]::Optimal,
        $false
    )

    $Hash = (Get-FileHash -Path $ArchivePath -Algorithm SHA256).Hash.ToLowerInvariant()
    Set-Content -Path $ShaPath -Value "$Hash  $ArchiveName" -Encoding Ascii

    $SizeMb = [Math]::Round(((Get-Item $ArchivePath).Length / 1MB), 2)
    Write-Host "[package_release] Created: $ArchivePath ($SizeMb MB)"
    Write-Host "[package_release] SHA256 : $Hash"
} finally {
    if (Test-Path $StagingDir) {
        Remove-Item -Path $StagingDir -Recurse -Force -ErrorAction SilentlyContinue
    }
}
