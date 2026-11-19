@echo off
title RadiGenRAG Local Host Launcher
echo =====================================================================
echo  Starting RadiGenRAG-Oncology Local Development Servers
echo =====================================================================

cd /d "%~dp0"

echo [1/2] Starting FastAPI Backend on http://127.0.0.1:8000 ...
start "RadiGenRAG Backend (FastAPI)" cmd /k "cd /d %~dp0 && (if exist venv\Scripts\python.exe (venv\Scripts\python.exe -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000 --reload) else (python -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000 --reload))"

echo [2/2] Starting React Vite Frontend on http://localhost:5173 ...
start "RadiGenRAG Frontend (Vite)" cmd /k "cd /d %~dp0frontend && npm run dev"

echo.
echo =====================================================================
echo  RadiGenRAG Services Launched:
echo    - Frontend UI:        http://localhost:5173/
echo    - Backend API:       http://127.0.0.1:8000/
echo    - Interactive Docs:  http://127.0.0.1:8000/docs
echo =====================================================================
timeout /t 5 >nul
