#Requires -Version 5
<#
.SYNOPSIS
    Build the RustMedia release wheel (maturin) into dist.
.NOTES
    Run from a vcvars64 environment (VS Build Tools 2022) with nvcc 12.8 in PATH.
#>
$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
$env:PYO3_PYTHON = "python3"
$env:CARGO_TARGET_DIR = "target"
# nvcc 12.8 (media-cuda build.rs compiles kernels.cu to native SASS cubin sm_86)
if (Test-Path "nvcc") {
    $env:PATH = "/usr/local/cuda/bin;" + $env:PATH
    $env:CUDA_PATH = "/usr/local/cuda"
}
Set-Location $Root
& python3 -m maturin build --release -o dist
Write-Host "wheel built:"
Get-ChildItem dist/*.whl | ForEach-Object { Write-Host ("  " + $_.Name) }
