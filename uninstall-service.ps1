# Remove the Citron Windows service. Files, build output and logs stay where they are.
#
#   powershell -ExecutionPolicy Bypass -File uninstall-service.ps1
#
# Requires Administrator; the script re-launches itself elevated.
param(
    [string] $ServiceName = 'citron'
)
$ErrorActionPreference = 'Stop'

function Find-Tool {
    param([string] $Name, [string[]] $Candidates = @())
    $cmd = Get-Command $Name -ErrorAction SilentlyContinue
    if ($cmd) { return $cmd.Source }
    foreach ($path in $Candidates) {
        if ($path -and (Test-Path -LiteralPath $path)) { return $path }
    }
    return $null
}

$admin = ([Security.Principal.WindowsPrincipal][Security.Principal.WindowsIdentity]::GetCurrent()).IsInRole(
    [Security.Principal.WindowsBuiltInRole]::Administrator)
if (-not $admin) {
    $argList = @('-NoProfile', '-ExecutionPolicy', 'Bypass', '-File', $PSCommandPath, '-ServiceName', $ServiceName)
    Write-Host 'asking for Administrator rights ...' -ForegroundColor Cyan
    $p = Start-Process powershell -Verb RunAs -Wait -PassThru -ArgumentList $argList
    exit $p.ExitCode
}

$svc = Get-Service -Name $ServiceName -ErrorAction SilentlyContinue
if (-not $svc) {
    Write-Host "$ServiceName is not installed"
    exit 0
}

Write-Host "stopping $ServiceName ..."
if ($svc.Status -ne 'Stopped') {
    Stop-Service -Name $ServiceName -Force
    $svc.WaitForStatus('Stopped', [TimeSpan]::FromSeconds(90))
}

$nssm = Find-Tool 'nssm' @(
    (Join-Path $env:LOCALAPPDATA 'Microsoft\WinGet\Links\nssm.exe'),
    'C:\Program Files\nssm\win64\nssm.exe')
if ($nssm) {
    & $nssm remove $ServiceName confirm | Out-Null
} else {
    & sc.exe delete $ServiceName | Out-Null
}
Write-Host "removed $ServiceName" -ForegroundColor Green
