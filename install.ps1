param(
    # Interpreter used to create the virtual environment; defaults to the py launcher's 3.10.
    [string]$Python = ''
)

$ErrorActionPreference = 'Stop'
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
$Venv = Join-Path $Root '.venv'
$VenvPython = Join-Path $Venv 'Scripts\python.exe'

function Invoke-Checked {
    param([string]$Exe, [string[]]$Arguments)
    & $Exe @Arguments
    if ($LASTEXITCODE -ne 0) { throw "Command failed ($LASTEXITCODE): $Exe $($Arguments -join ' ')" }
}

if (-not (Test-Path -LiteralPath $VenvPython)) {
    if ($Python) { Invoke-Checked $Python @('-m', 'venv', $Venv) }
    else { Invoke-Checked 'py' @('-3.10', '-m', 'venv', $Venv) }
}

Invoke-Checked $VenvPython @('-m', 'pip', 'install', '--upgrade', 'pip')
Invoke-Checked $VenvPython @('-m', 'pip', 'install', '--requirement', (Join-Path $Root 'requirements-dev.txt'))
Invoke-Checked $VenvPython @('-m', 'pip', 'install', '--no-deps', '--editable', $Root)

# Git does not enable versioned hooks when cloning, so activate the repository's
# automatic post-commit publisher as part of workstation setup.
if (Test-Path -LiteralPath (Join-Path $Root '.git')) {
    Invoke-Checked 'git' @('-C', $Root, 'config', 'core.hooksPath', '.githooks')
}
