#requires -Version 5.1
<#
    Removes PP_PhmSoftPowerPlayTable from the AMD Radeon Pro VII display
    adapter key, restoring the VBIOS default PowerPlay table.

    Run from an elevated PowerShell prompt:
        powershell -NoProfile -ExecutionPolicy Bypass -File .\rollback-mi50-undervolt.ps1

    Reboot afterwards. If a previous SPPT was saved by the apply script,
    it is restored; otherwise the value is deleted.
#>
[CmdletBinding()]
param(
    [switch]$DryRun
)

$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $MyInvocation.MyCommand.Path
$logPath = Join-Path $root 'rollback-log.txt'
$classKey = 'SYSTEM\CurrentControlSet\Control\Class\{4d36e968-e325-11ce-bfc1-08002be10318}'
$keyNumber = '0005'
$valueName = 'PP_PhmSoftPowerPlayTable'

function Write-Log {
    param([string]$Message)
    $line = '{0} {1}' -f (Get-Date).ToString('yyyy-MM-dd HH:mm:ss'), $Message
    $line | Tee-Object -FilePath $logPath -Append
}

$identity = [Security.Principal.WindowsIdentity]::GetCurrent()
$principal = New-Object Security.Principal.WindowsPrincipal($identity)
$isAdmin = $principal.IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)
if (-not $DryRun -and -not $isAdmin) {
    throw 'This script must be run from an elevated (Administrator) PowerShell prompt.'
}

$keyPath = "$classKey\$keyNumber"
$key = [Microsoft.Win32.Registry]::LocalMachine.OpenSubKey($keyPath, $true)
if ($null -eq $key) { throw "Registry key not found: HKLM\$keyPath" }

try {
    $desc = [string]$key.GetValue('DriverDesc')
    Write-Log "Target: HKLM\$keyPath"
    Write-Log "DriverDesc: $desc"
    if ($desc -ne 'AMD Radeon Pro VII') {
        throw "Unexpected display adapter at ${keyPath}: '$desc'. Refusing to continue."
    }

    $backupPath = Join-Path $root 'previous-PP_PhmSoftPowerPlayTable.bin'
    if ($DryRun) {
        Write-Log ("DRY RUN: SPPT present={0}; prior-backup present={1}; no registry change performed." -f `
            ($null -ne $key.GetValue($valueName)), (Test-Path -LiteralPath $backupPath))
        return
    }

    if (Test-Path -LiteralPath $backupPath) {
        $previous = [IO.File]::ReadAllBytes($backupPath)
        $key.SetValue($valueName, [byte[]]$previous, [Microsoft.Win32.RegistryValueKind]::Binary)
        Write-Log "Restored previous SPPT from $backupPath"
    }
    else {
        $key.DeleteValue($valueName, $false)
        Write-Log 'Removed PP_PhmSoftPowerPlayTable (there was no saved previous table).'
    }
    Write-Log 'ROLLED BACK. Reboot to load the VBIOS default table.'
}
finally {
    if ($null -ne $key) { $key.Close() }
}
