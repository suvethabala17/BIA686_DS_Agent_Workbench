<#
.SYNOPSIS
  One command to run the DS Agent Workbench on Windows: sync the venv, check .env, start the dashboard, open it.

.EXAMPLE
  powershell -ExecutionPolicy Bypass -File scripts\start.ps1
  powershell -ExecutionPolicy Bypass -File scripts\start.ps1 -Port 8010 -NoBrowser

  Stop the server with Ctrl+C.
#>
param(
    [int]$Port = 8000,
    [switch]$NoBrowser
)
# "Continue", not "Stop": Windows PowerShell 5.1 turns any stderr line of a native program (uv prints its
# progress there) into a terminating error under "Stop". Every native call below checks $LASTEXITCODE instead.
$ErrorActionPreference = "Continue"
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root

function Write-Step($msg) { Write-Host "==> $msg" -ForegroundColor Cyan }

function Test-Runs([string[]]$cmd) {
    # true when "<cmd> --version" works; output and errors are swallowed
    $exe = $cmd[0]; $pre = @(); if ($cmd.Length -gt 1) { $pre = $cmd[1..($cmd.Length - 1)] }
    if (-not (Get-Command $exe -ErrorAction SilentlyContinue) -and -not (Test-Path $exe)) { return $false }
    try { & $exe @pre --version *> $null; return ($LASTEXITCODE -eq 0) } catch { return $false }
}

# ---- 1. uv (the Python package manager this project uses) ----
Write-Step "Looking for uv"
$uv = $null
$candidates = @(
    , @("uv")
    , @("$env:USERPROFILE\.local\bin\uv.exe")
    , @("$env:LOCALAPPDATA\Python\bin\python.exe", "-m", "uv")  # Python install manager
    , @("py", "-m", "uv")
    , @("python", "-m", "uv")
)
foreach ($c in $candidates) { if (Test-Runs $c) { $uv = $c; break } }
if (-not $uv) {
    Write-Host "uv was not found. Installing it for this user from https://astral.sh/uv (official installer)..."
    powershell -ExecutionPolicy Bypass -NoProfile -Command "irm https://astral.sh/uv/install.ps1 | iex"
    $env:Path = "$env:USERPROFILE\.local\bin;$env:Path"
    if (-not (Get-Command uv -ErrorAction SilentlyContinue)) { throw "uv installation failed; see https://docs.astral.sh/uv/" }
    $uv = @("uv")
}
function Invoke-Uv { $exe = $uv[0]; $pre = @(); if ($uv.Length -gt 1) { $pre = $uv[1..($uv.Length - 1)] }; & $exe @pre @args }

# ---- 2. the virtual environment ----
Write-Step "Syncing the virtual environment (uv sync)"
Invoke-Uv sync --frozen
if ($LASTEXITCODE -ne 0) { throw "uv sync failed" }

# ---- 3. .env (API keys; values are never printed) ----
Write-Step "Checking .env"
if (-not (Test-Path ".env")) {
    Copy-Item ".env.example" ".env"
    Write-Host "Created .env from .env.example. Add at least one API key to it (ANTHROPIC_API_KEY for the default"
    Write-Host "claude_dev profile; GROQ_API_KEY or GEMINI_API_KEY for the free tiers), then run this script again."
}
Invoke-Uv run python scripts/check_llm_keys.py --keys-only
if ($LASTEXITCODE -ne 0) {
    Write-Host "The dashboard will start, but agent runs need a key. You can still browse past runs and evals." -ForegroundColor Yellow
}

# ---- 4. the dashboard (FastAPI + the static web app), then the browser ----
$url = "http://127.0.0.1:$Port/"
Write-Step "Starting the dashboard on $url (Ctrl+C to stop)"
if (-not $NoBrowser) {
    # open the browser once the API answers (background job, so the server keeps the console)
    Start-Job -ScriptBlock {
        param($u)
        for ($i = 0; $i -lt 90; $i++) {
            try { Invoke-WebRequest -UseBasicParsing -TimeoutSec 2 "$($u)api/health" | Out-Null; Start-Process $u; return } catch { Start-Sleep -Seconds 1 }
        }
    } -ArgumentList $url | Out-Null
}
Invoke-Uv run uvicorn dsagent.api.app:app --host 127.0.0.1 --port $Port
