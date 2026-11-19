# RadiGenRAG Local Host Launcher (PowerShell)
Write-Host "=====================================================================" -ForegroundColor Cyan
Write-Host " Starting RadiGenRAG-Oncology Local Development Servers" -ForegroundColor Green
Write-Host "=====================================================================" -ForegroundColor Cyan

$rootDir = Split-Path -Parent $MyInvocation.MyCommand.Path

# 1. Start FastAPI Backend
Write-Host "[1/2] Starting FastAPI Backend on http://127.0.0.1:8000 ..." -ForegroundColor Yellow
$pyCmd = if (Test-Path "$rootDir\venv\Scripts\python.exe") { "$rootDir\venv\Scripts\python.exe" } else { "python" }
Start-Process powershell -ArgumentList "-NoExit", "-Command", "cd '$rootDir'; & '$pyCmd' -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000 --reload"

# 2. Start Vite Frontend
Write-Host "[2/2] Starting React Vite Frontend on http://localhost:5173 ..." -ForegroundColor Yellow
Start-Process powershell -ArgumentList "-NoExit", "-Command", "cd '$rootDir\frontend'; npm run dev"

Write-Host ""
Write-Host "=====================================================================" -ForegroundColor Cyan
Write-Host " RadiGenRAG Services Launched:" -ForegroundColor Green
Write-Host "   - Frontend UI:        http://localhost:5173/" -ForegroundColor White
Write-Host "   - Backend API:       http://127.0.0.1:8000/" -ForegroundColor White
Write-Host "   - Interactive Docs:  http://127.0.0.1:8000/docs" -ForegroundColor White
Write-Host "=====================================================================" -ForegroundColor Cyan
