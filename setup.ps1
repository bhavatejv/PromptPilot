# PromptPilot one-time setup for Windows PowerShell
# Usage:  powershell -ExecutionPolicy Bypass -File .\setup.ps1
$ErrorActionPreference = "Stop"
Write-Host "Creating virtual environment (.venv)..." -ForegroundColor Cyan
py -3 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
Write-Host "Installing dependencies..." -ForegroundColor Cyan
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
if (-not (Test-Path ".env")) {
    Copy-Item ".env.example" ".env"
    Write-Host "Created .env - open it and paste your GEMINI_API_KEY (or leave empty for demo mode)." -ForegroundColor Yellow
}
Write-Host "Running tests..." -ForegroundColor Cyan
.\.venv\Scripts\python.exe -m pytest -q
Write-Host "Setup complete. Start the app with: .\run.ps1" -ForegroundColor Green
