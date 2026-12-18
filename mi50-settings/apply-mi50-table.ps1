#requires -Version 5.1
<#
    Applies a prepared 1730-byte Vega 20 PowerPlay table to the AMD Radeon
    Pro VII (MI50 32 GB, VBIOS 113-D1640200-043) on this machine.

    Only writes PP_PhmSoftPowerPlayTable to the display-adapter registry key.
    A reboot is required for the driver to read it. Does not reboot.

    Example (elevated):
        powershell -NoProfile -ExecutionPolicy Bypass -File .\apply-mi50-table.ps1 `
            -TableFile V420-1025mV.pp_table `
            -ExpectedSha256 A8DAFFE5461427588048C22647D057583162388B3B98D425D166235CE5E1D5D5
#>
[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)][string]$TableFile,
    [Parameter(Mandatory = $true)][string]$ExpectedSha256,
    [switch]$DryRun
)

$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $MyInvocation.MyCommand.Path
$logPath = Join-Path $root 'apply-log.txt'
$stockPath = Join-Path $root 'V420-stock.pp_table'
$classKey = 'SYSTEM\CurrentControlSet\Control\Class\{4d36e968-e325-11ce-bfc1-08002be10318}'
$keyNumber = '0005'
$valueName = 'PP_PhmSoftPowerPlayTable'
$expectedPnp = '113-D1640200-043'

function Write-Log {
    param([string]$Message)
    $line = '{0} {1}' -f (Get-Date).ToString('yyyy-MM-dd HH:mm:ss'), $Message
    $line | Tee-Object -FilePath $logPath -Append
}

if (-not [IO.Path]::IsPathRooted($TableFile)) {
    $TableFile = Join-Path $root $TableFile
}
if (-not (Test-Path -LiteralPath $TableFile)) {
    throw "Table file not found: $TableFile"
}

$identity = [Security.Principal.WindowsIdentity]::GetCurrent()
$principal = New-Object Security.Principal.WindowsPrincipal($identity)
$isAdmin = $principal.IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)
if (-not $DryRun -and -not $isAdmin) {
    throw 'This script must be run from an elevated (Administrator) PowerShell prompt.'
}

$table = [IO.File]::ReadAllBytes($TableFile)
if ($table.Length -ne 1730) {
    throw "Unexpected PowerPlay table size: $($table.Length) (expected 1730)."
}
$hash = (Get-FileHash -Algorithm SHA256 -Path $TableFile).Hash
if ($hash -ne $ExpectedSha256.ToUpperInvariant()) {
    throw "SHA256 mismatch for '$TableFile': got $hash, expected $ExpectedSha256. Refusing to continue."
}

$keyPath = "$classKey\$keyNumber"
$key = [Microsoft.Win32.Registry]::LocalMachine.OpenSubKey($keyPath, (-not $DryRun))
if ($null -eq $key) { throw "Registry key not found: HKLM\$keyPath" }

try {
    $desc = [string]$key.GetValue('DriverDesc')
    $biosBytes = $key.GetValue('HardwareInformation.BiosString')
    $bios = if ($biosBytes) { [Text.Encoding]::Unicode.GetString([byte[]]$biosBytes).TrimEnd([char]0) } else { '' }
    if ($desc -ne 'AMD Radeon Pro VII') {
        throw "Unexpected display adapter at ${keyPath}: '$desc'. Refusing to continue."
    }
    if ($bios -ne $expectedPnp) {
        throw "Unexpected VBIOS P/N '$bios' (expected $expectedPnp). Refusing to continue."
    }

    $current = $key.GetValue($valueName)
    $maxV = [BitConverter]::ToUInt16($table, 0x22A)
    $gfxMax = [BitConverter]::ToUInt16($table, 0x34A)
    $dcMax = [BitConverter]::ToUInt16($table, 0x3F2)
    $dsMax = [BitConverter]::ToUInt16($table, 0x42A)
    $psMax = [BitConverter]::ToUInt32($table, 0x027)

    Write-Log "Target: HKLM\$keyPath ($desc, VBIOS $bios)"
    Write-Log "Table: $TableFile SHA256=$hash"
    Write-Log ("Values: MaxVoltageGfx={0} ({1} mV), FreqTableGfx[8]={2}, DcModeMaxFreq[0]={3}, GfxclkDsMaxFreq={4}, PowerSavingClockMax[0]={5}" -f `
        $maxV, ($maxV * 0.25), $gfxMax, $dcMax, $dsMax, $psMax)
    Write-Log ("Existing SPPT value present: {0}" -f ($null -ne $current))

    if (Test-Path -LiteralPath $stockPath) {
        $stock = [IO.File]::ReadAllBytes($stockPath)
        if ($stock.Length -eq $table.Length) {
            $diff = for ($i = 0; $i -lt $table.Length; $i++) {
                if ($table[$i] -ne $stock[$i]) { $i }
            }
            Write-Log ("Bytes differing from stock: {0}" -f (($diff | ForEach-Object { '0x{0:X}' -f $_ }) -join ', '))
        }
    }

    if ($DryRun) {
        Write-Log 'DRY RUN: validation passed; no registry write performed.'
        return
    }

    if ($null -ne $current) {
        $backupPath = Join-Path $root 'previous-PP_PhmSoftPowerPlayTable.bin'
        [IO.File]::WriteAllBytes($backupPath, [byte[]]$current)
        Write-Log "Backed up the previous SPPT to $backupPath (rollback restores this)."
    }

    $key.SetValue($valueName, [byte[]]$table, [Microsoft.Win32.RegistryValueKind]::Binary)
    $check = $key.GetValue($valueName)
    if ($null -eq $check -or $check.Length -ne $table.Length) {
        throw 'Registry read-back failed after writing the SPPT.'
    }
    for ($i = 0; $i -lt $table.Length; $i++) {
        if ($check[$i] -ne $table[$i]) { throw 'Registry read-back does not match the prepared table.' }
    }

    Write-Log 'APPLIED. PP_PhmSoftPowerPlayTable is now set. A reboot is required to activate it.'
}
finally {
    if ($null -ne $key) { $key.Close() }
}
