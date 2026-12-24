#Requires -Version 5
<#
.SYNOPSIS
    Install the RustMedia wheel into a target Python environment and verify import.
.PARAMETER Python
    Path to the target python.exe (default: python3).
.EXAMPLE
    .\scripts\install_wheel.ps1 -Python python3
#>
param(
    [string]$Python = "python3"
)
$ErrorActionPreference = "Stop"
$Wheel = Get-ChildItem dist/rustmedia-*-cp312-cp312-win_amd64.whl |
    Sort-Object LastWriteTime -Descending | Select-Object -First 1
if (-not $Wheel) { throw "no wheel in dist; run scripts\build_wheel.ps1" }
Write-Host "installing $($Wheel.Name) into $Python"
& $Python -m pip install --force-reinstall --no-deps $Wheel.FullName
& $Python -c "import rustmedia, rustmedia.compat, rustmedia._rustmedia; print('rustmedia', rustmedia.__version__, 'OK; backend=', rustmedia.compat.backend())"
Write-Host "done."
