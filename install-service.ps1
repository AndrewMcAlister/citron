# Install (or update) Citron as a Windows service using NSSM.
#
#   powershell -ExecutionPolicy Bypass -File install-service.ps1
#   ... -Model D:\Models\model.gguf -ContextSize 65536 -Port 8080
#
# The service runs bin\citron from this directory as LocalSystem, starts on boot,
# restarts on failure, and writes logs to .\logs. Re-run after a code or model
# change to reinstall and restart it.
#
# By default (-GpuIndex -1) Citron selects the preferred supported Radeon GPU.
# Pass -GpuIndex N only to force a specific Vulkan physical device; the Vulkan
# device order under LocalSystem can differ from the interactive desktop session
# (for example, an integrated GPU may appear before a discrete card).
#
# The service display name and description include the model name reported by
# the model metadata (for example, "Citron server - Muse-Glimmer-1.5-30B").
# Pass -ModelName to override the detected name.
#
# Requires Administrator; the script re-launches itself elevated.
param(
    [string] $ServiceName      = 'citron',
    [string] $InstallDir       = '',
    [string] $Model            = 'D:\Models\Swift-Qwen4-35B-A3B-Q4_K_M\Swift-Qwen4-35B-A3B-Q4_K_M-00001-of-00002.gguf',
    [string] $ModelName        = '',
    [string] $HostAddress      = '127.0.0.1',
    [int]    $Port             = 8080,
    [int]    $ContextSize      = 65536,
    [int]    $GpuIndex         = -1,
    [string] $Ruby             = '',
    [string] $Nssm             = '',
    [int]    $HealthTimeoutSec = 300
)
$ErrorActionPreference = 'Stop'

if (-not $InstallDir) { $InstallDir = $PSScriptRoot }
$InstallDir = (Resolve-Path -LiteralPath $InstallDir).Path
$citron     = Join-Path $InstallDir 'bin\citron'
$native     = Join-Path $InstallDir 'build\citron-native\citron_native.so'
if (-not (Test-Path -LiteralPath $citron)) { throw "no bin\citron in $InstallDir" }
if (-not (Test-Path -LiteralPath $native)) { throw "native extension missing: $native (build it first)" }
if (-not (Test-Path -LiteralPath $Model)) { throw "model not found: $Model" }
$ui = @(
    (Join-Path $InstallDir 'deps\llama.cpp\ui\apps\chat\dist\index.html'),
    (Join-Path $InstallDir 'build\citron-ui\dist\index.html')
) | Where-Object { Test-Path -LiteralPath $_ } | Select-Object -First 1
if (-not $ui) { throw "chat UI not built (run rake chat_ui)" }

function Find-Tool {
    param([string] $Name, [string[]] $Candidates = @())
    $cmd = Get-Command $Name -ErrorAction SilentlyContinue
    if ($cmd) { return $cmd.Source }
    foreach ($path in $Candidates) {
        if ($path -and (Test-Path -LiteralPath $path)) { return $path }
    }
    return $null
}

# Windows PowerShell 5.1 mangles nested quotes when calling native tools, which
# strips the quotes NSSM needs inside AppParameters for paths containing spaces.
function ConvertTo-QuotedArgument {
    param([string] $Value)
    if ($Value -notmatch '[\s"]') { return $Value }
    $quoted = '"'
    $backslashes = 0
    foreach ($ch in $Value.ToCharArray()) {
        if ($ch -eq '\') { $backslashes++; continue }
        if ($ch -eq '"') {
            $quoted += ('\' * (2 * $backslashes + 1)) + '"'
            $backslashes = 0
            continue
        }
        if ($backslashes -gt 0) { $quoted += ('\' * $backslashes); $backslashes = 0 }
        $quoted += $ch
    }
    if ($backslashes -gt 0) { $quoted += ('\' * (2 * $backslashes)) }
    return $quoted + '"'
}

function Invoke-Nssm {
    param([string[]] $Arguments)
    $psi = New-Object System.Diagnostics.ProcessStartInfo
    $psi.FileName = $Nssm
    $psi.Arguments = (($Arguments | ForEach-Object { ConvertTo-QuotedArgument $_ }) -join ' ')
    $psi.UseShellExecute = $false
    $psi.RedirectStandardOutput = $true
    $psi.RedirectStandardError = $true
    $psi.CreateNoWindow = $true
    $process = [System.Diagnostics.Process]::Start($psi)
    $stdout = $process.StandardOutput.ReadToEnd()
    $stderr = $process.StandardError.ReadToEnd()
    $process.WaitForExit()
    if ($process.ExitCode -ne 0) {
        $detail = ($stderr + $stdout).Trim()
        throw "nssm $($Arguments[0]) failed (exit $($process.ExitCode)): $detail"
    }
    return $stdout.TrimEnd()
}

function Get-CitronModelName {
    param([string] $ModelPath, [string] $Directory, [string] $RubyPath)
    $rubyCode = "require 'citron/gguf'; require 'citron/server'; " +
        "path = ARGV.fetch(0); model = Citron::GGUF.new(path); " +
        "puts Citron::Server.model_name(path, model)"
    $psi = New-Object System.Diagnostics.ProcessStartInfo
    $psi.FileName = $RubyPath
    $psi.WorkingDirectory = $Directory
    $psi.Arguments = "-Ilib -e $(ConvertTo-QuotedArgument $rubyCode) -- $(ConvertTo-QuotedArgument $ModelPath)"
    $psi.UseShellExecute = $false
    $psi.RedirectStandardOutput = $true
    $psi.RedirectStandardError = $true
    $psi.CreateNoWindow = $true
    $process = [System.Diagnostics.Process]::Start($psi)
    $stdout = $process.StandardOutput.ReadToEnd()
    $stderr = $process.StandardError.ReadToEnd()
    $process.WaitForExit()
    if ($process.ExitCode -ne 0) {
        throw "could not read model name from $ModelPath (exit $($process.ExitCode)): $($stderr.Trim())"
    }
    $name = $stdout.Trim()
    if (-not $name) { throw "model metadata did not provide a name for $ModelPath" }
    return $name
}

# --- ruby
if (-not $Ruby) {
    $Ruby = Find-Tool 'ruby' @(
        'C:\Ruby34-x64\bin\ruby.exe',
        'C:\Ruby32-x64\bin\ruby.exe',
        'C:\Ruby31-x64\bin\ruby.exe')
}
if (-not $Ruby) { throw 'ruby not found. Pass -Ruby <path>' }
Write-Host "ruby      : $Ruby"

# --- nssm
if (-not $Nssm) {
    $Nssm = Find-Tool 'nssm' @(
        (Join-Path $env:LOCALAPPDATA 'Microsoft\WinGet\Links\nssm.exe'),
        'C:\Program Files\nssm\win64\nssm.exe')
}
if (-not $Nssm) {
    Write-Host 'nssm not found, installing ...'
    & winget install --id NSSM.NSSM --exact --silent --accept-package-agreements --accept-source-agreements --disable-interactivity
    $Nssm = Find-Tool 'nssm' @(
        (Join-Path $env:LOCALAPPDATA 'Microsoft\WinGet\Links\nssm.exe'),
        'C:\Program Files\nssm\win64\nssm.exe')
}
if (-not $Nssm) { throw 'nssm not found. Install it with: winget install NSSM.NSSM' }

# --- elevate if needed
$admin = ([Security.Principal.WindowsPrincipal][Security.Principal.WindowsIdentity]::GetCurrent()).IsInRole(
    [Security.Principal.WindowsBuiltInRole]::Administrator)
if (-not $admin) {
    $argList = @(
        '-NoProfile', '-ExecutionPolicy', 'Bypass', '-File', $PSCommandPath,
        '-ServiceName', $ServiceName, '-InstallDir', "`"$InstallDir`"",
        '-Model', "`"$Model`"", '-HostAddress', $HostAddress, '-Port', $Port,
        '-ContextSize', $ContextSize, '-GpuIndex', $GpuIndex,
        '-Ruby', "`"$Ruby`"", '-Nssm', "`"$Nssm`"",
        '-HealthTimeoutSec', $HealthTimeoutSec
    )
    if ($ModelName) { $argList += @('-ModelName', "`"$ModelName`"") }
    Write-Host 'asking for Administrator rights ...' -ForegroundColor Cyan
    $p = Start-Process powershell -Verb RunAs -Wait -PassThru -ArgumentList $argList
    exit $p.ExitCode
}

$logDir = Join-Path $InstallDir 'logs'
New-Item -ItemType Directory -Force -Path $logDir | Out-Null
Start-Transcript -Path (Join-Path $logDir 'install-service.log') -Force | Out-Null
trap {
    Write-Host "INSTALL FAILED: $($_.Exception.Message)" -ForegroundColor Red
    Write-Host $_.ScriptStackTrace
    try { Stop-Transcript | Out-Null } catch { }
    exit 1
}

$listen = if ($HostAddress -match ':') { "[$HostAddress]:$Port" } else { "${HostAddress}:$Port" }
$gpuArgument = if ($GpuIndex -ge 0) { " --gpu $GpuIndex" } else { '' }
$appParameters = "bin/citron --listen `"$listen`" --model `"$Model`" --context-size $ContextSize$gpuArgument"
if (-not $ModelName) {
    $ModelName = Get-CitronModelName -ModelPath $Model -Directory $InstallDir -RubyPath $Ruby
}
$displayName = "Citron server - $ModelName"
$description = "Citron OpenAI-compatible server for $ModelName on $listen"
Write-Host "service   : $ServiceName"
Write-Host "model     : $Model"
Write-Host "name      : $ModelName"
Write-Host "listen    : $listen"
Write-Host "gpu       : $(if ($GpuIndex -ge 0) { $GpuIndex } else { 'auto' })"
Write-Host "arguments : $appParameters"
# --- replace any existing service
$svc = Get-Service -Name $ServiceName -ErrorAction SilentlyContinue
if ($svc) {
    Write-Host "removing existing service $ServiceName ..."
    if ($svc.Status -ne 'Stopped') {
        Stop-Service -Name $ServiceName -Force
        $svc.WaitForStatus('Stopped', [TimeSpan]::FromSeconds(90))
    }
    Invoke-Nssm @('remove', $ServiceName, 'confirm') | Out-Null
    Start-Sleep -Seconds 1
}

Write-Host "registering $ServiceName ..."
Invoke-Nssm @('install', $ServiceName, $Ruby) | Out-Null
Invoke-Nssm @('set', $ServiceName, 'DisplayName', $displayName) | Out-Null
Invoke-Nssm @('set', $ServiceName, 'Description', $description) | Out-Null
Invoke-Nssm @('set', $ServiceName, 'AppDirectory', $InstallDir) | Out-Null
Invoke-Nssm @('set', $ServiceName, 'AppParameters', $appParameters) | Out-Null
Invoke-Nssm @('set', $ServiceName, 'Start', 'SERVICE_AUTO_START') | Out-Null
Invoke-Nssm @('set', $ServiceName, 'ObjectName', 'LocalSystem') | Out-Null
Invoke-Nssm @('set', $ServiceName, 'AppStdout', (Join-Path $logDir 'citron.out.log')) | Out-Null
Invoke-Nssm @('set', $ServiceName, 'AppStderr', (Join-Path $logDir 'citron.err.log')) | Out-Null
Invoke-Nssm @('set', $ServiceName, 'AppRotateFiles', '1') | Out-Null
Invoke-Nssm @('set', $ServiceName, 'AppRotateOnline', '1') | Out-Null
Invoke-Nssm @('set', $ServiceName, 'AppRotateBytes', '10485760') | Out-Null
Invoke-Nssm @('set', $ServiceName, 'AppExit', 'Default', 'Restart') | Out-Null
Invoke-Nssm @('set', $ServiceName, 'AppRestartDelay', '5000') | Out-Null
Invoke-Nssm @('set', $ServiceName, 'AppThrottle', '5000') | Out-Null
Invoke-Nssm @('set', $ServiceName, 'AppStopMethodConsole', '20000') | Out-Null
& sc.exe failure $ServiceName reset= 86400 actions= restart/5000/restart/15000/restart/60000 | Out-Null

Write-Host "starting $ServiceName ..."
Start-Service -Name $ServiceName

# --- wait for Citron to answer
$probeHost = if ($HostAddress -in '0.0.0.0', '::') { '127.0.0.1' } else { $HostAddress }
$probeHost = if ($probeHost -match ':') { "[$probeHost]" } else { $probeHost }
$deadline = (Get-Date).AddSeconds($HealthTimeoutSec)
$ready = $false
$svc = Get-Service -Name $ServiceName
while ((Get-Date) -lt $deadline) {
    Start-Sleep -Seconds 2
    $svc.Refresh()
    if ($svc.Status -ne 'Running') { break }
    try {
        $resp = Invoke-WebRequest "http://${probeHost}:$Port/health" -UseBasicParsing -TimeoutSec 5
        if ($resp.StatusCode -eq 200) { $ready = $true; break }
    } catch { }
}

if (-not $ready) {
    Write-Warning "service is $($svc.Status); last log lines:"
    Get-Content (Join-Path $logDir 'citron.err.log') -Tail 30 -ErrorAction SilentlyContinue
    Get-Content (Join-Path $logDir 'citron.out.log') -Tail 30 -ErrorAction SilentlyContinue
    throw 'Citron did not answer /health'
}

Write-Host ''
Write-Host "service   : $displayName ($ServiceName, $((Get-Service -Name $ServiceName).Status), automatic)" -ForegroundColor Green
Write-Host "endpoint  : http://${probeHost}:$Port/"
Write-Host "logs      : $logDir"
Write-Host ''
Stop-Transcript | Out-Null

