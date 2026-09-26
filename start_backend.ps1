param(
    [ValidateRange(1, 65535)]
    [int]$Port = 8097,

    [ValidateSet('all', 'frontend', 'gateway', 'ingestion', 'retrieval', 'answer')]
    [string]$Service = 'all'
)

$ErrorActionPreference = 'Stop'
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
$Python = Join-Path $Root '.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $Python)) { throw 'Missing virtual environment. Run .\install.ps1 first.' }

$EnvFile = Join-Path $Root '.env'
if (-not (Test-Path -LiteralPath $EnvFile)) { throw "Missing configuration file: $EnvFile" }

# Load .env before Python starts. Values in .env deliberately win over the shell for this launcher.
foreach ($Line in Get-Content -LiteralPath $EnvFile) {
    $Trimmed = $Line.Trim()
    if (-not $Trimmed -or $Trimmed.StartsWith('#')) { continue }
    if ($Trimmed.StartsWith('export ')) { $Trimmed = $Trimmed.Substring(7).TrimStart() }
    $Separator = $Trimmed.IndexOf('=')
    if ($Separator -lt 1) { throw 'Invalid .env entry (expected NAME=VALUE).' }
    $Name = $Trimmed.Substring(0, $Separator).Trim()
    if ($Name -notmatch '^[A-Za-z_][A-Za-z0-9_]*$') { throw 'Invalid environment variable name in .env.' }
    $Value = $Trimmed.Substring($Separator + 1).Trim()
    if ($Value.Length -ge 2 -and (($Value[0] -eq '"' -and $Value[-1] -eq '"') -or ($Value[0] -eq "'" -and $Value[-1] -eq "'"))) {
        $Value = $Value.Substring(1, $Value.Length - 2)
    }
    [Environment]::SetEnvironmentVariable($Name, $Value, 'Process')
}

if ($env:CHATENGINE_AUTH_REQUIRED -ne 'false') {
    throw 'Standalone mode requires CHATENGINE_AUTH_REQUIRED=false in .env.'
}

# Backend APIs listen on loopback; the independently deployable frontend keeps the IIS port.
$Ports = [ordered]@{ ingestion = 8101; retrieval = 8102; answer = 8103; gateway = 8100; frontend = $Port }
foreach ($Name in 'ingestion', 'retrieval', 'answer') {
    $Variable = "CHATENGINE_$($Name.ToUpper())_URL"
    if (-not [Environment]::GetEnvironmentVariable($Variable, 'Process')) {
        [Environment]::SetEnvironmentVariable($Variable, "http://127.0.0.1:$($Ports[$Name])", 'Process')
    }
}
if (-not $env:CHATENGINE_GATEWAY_URL) {
    $env:CHATENGINE_GATEWAY_URL = "http://127.0.0.1:$($Ports.gateway)"
}

$Selected = if ($Service -eq 'all') { @($Ports.Keys) } else { @($Service) }
$Conflicts = foreach ($Name in $Selected) {
    $Listening = Get-NetTCPConnection -LocalPort $Ports[$Name] -State Listen -ErrorAction SilentlyContinue
    foreach ($Connection in $Listening) {
        [pscustomobject]@{
            Service = $Name
            Port = $Ports[$Name]
            ProcessId = $Connection.OwningProcess
        }
    }
}
if ($Conflicts) {
    $Details = ($Conflicts | ForEach-Object {
        "$($_.Service) port $($_.Port) (PID $($_.ProcessId))"
    }) -join ', '
    throw "Cannot start ChatEngine because ports are already in use: $Details. Stop the previous instance first."
}

$Processes = @()
Set-Location $Root
try {
    foreach ($Name in $Selected) {
        $Arguments = @(
            '-m', 'uvicorn', '--factory', "chatengine.$Name.app:create_app",
            '--app-dir', 'src', '--host', '127.0.0.1', '--port', $Ports[$Name]
        )
        if ($Name -in @('frontend', 'gateway')) { $Arguments += @('--proxy-headers', '--forwarded-allow-ips', '127.0.0.1') }
        Write-Host "Starting $Name on http://127.0.0.1:$($Ports[$Name])"
        $Process = Start-Process -FilePath $Python -ArgumentList $Arguments -NoNewWindow -PassThru
        $Process | Add-Member -NotePropertyName ServiceName -NotePropertyValue $Name
        # Reading Handle now makes ExitCode available once the process has ended.
        $null = $Process.Handle
        $Processes += $Process
    }
    # Stop everything as soon as any one service exits, so failures are never silent.
    while (-not ($Processes | Where-Object HasExited)) { Start-Sleep -Milliseconds 500 }
    $Exited = $Processes | Where-Object HasExited | Select-Object -First 1
    throw "ChatEngine $($Exited.ServiceName) exited with code $($Exited.ExitCode); stopping the others."
}
finally {
    $Processes | Where-Object { -not $_.HasExited } | Stop-Process -Force
}
