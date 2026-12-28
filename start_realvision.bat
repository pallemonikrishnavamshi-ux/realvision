@echo off
title REALVISION 2.0 — Backend Inference Server
setlocal enabledelayedexpansion

set "ROOT=%~dp0"
set "UVICORN=%ROOT%backend\.venv\Scripts\uvicorn.exe"
if not exist "%UVICORN%" (
  echo [ERROR] Python virtualenv not found at: %UVICORN%
  exit /b 1
)

echo ========================================================
echo   REALVISION 2.0 — MediaDNA Backend (Port 8000)
echo   Developer: Krishna Vamshi (Individual Project)
echo ========================================================

netstat -ano | findstr ":8000 " | findstr "LISTENING" >nul
if %errorlevel%==0 (
  echo [INFO] Backend already running on http://127.0.0.1:8000 (skipping duplicate start).
  exit /b 0
)

if exist "%ROOT%.env" (
  echo [INFO] Loading environment overrides from .env
) else (
  echo [WARN] .env not found; using defaults (local SQLite + local storage).
)

echo [START] Starting FastAPI backend on http://127.0.0.1:8000 ...
start "REALVISION Backend (8000)" /D "%ROOT%backend" "%UVICORN%" app.main:app --host 127.0.0.1 --port 8000

echo [WAIT] Probing http://127.0.0.1:8000/health ...
powershell -NoProfile -Command "for ($i=0; $i -lt 15; $i++) { try { $r = Invoke-RestMethod 'http://127.0.0.1:8000/health' -TimeoutSec 3; Write-Host ('[OK] Backend healthy: ' + $r.status + ' v' + $r.version); exit 0 } catch { Start-Sleep -Seconds 1 } }; Write-Host '[WARN] Backend still starting up.'"
exit /b 0
