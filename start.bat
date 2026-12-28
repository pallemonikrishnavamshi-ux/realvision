@echo off
title REALVISION 2.0 Launcher
setlocal enabledelayedexpansion

set "ROOT=%~dp0"
set "VENV_PY=%ROOT%backend\.venv\Scripts\uvicorn.exe"
if not exist "%VENV_PY%" (
  echo [ERROR] Python virtualenv not found at: %VENV_PY%
  echo Please install backend dependencies in backend\.venv first.
  pause
  exit /b 1
)

echo ========================================================
echo   REALVISION 2.0 — MediaDNA Intelligence Engine
echo   Developer: Krishna Vamshi (Individual Project)
echo ========================================================

REM Check backend port 8000
netstat -ano | findstr ":8000 " | findstr "LISTENING" >nul
if %errorlevel%==0 (
  echo [INFO] Backend already listening on http://127.0.0.1:8000
) else (
  echo [START] Starting FastAPI backend on http://127.0.0.1:8000 ...
  start "REALVISION Backend" /D "%ROOT%backend" "%VENV_PY%" app.main:app --host 127.0.0.1 --port 8000
)

REM Check frontend port 5173
netstat -ano | findstr ":5173 " | findstr "LISTENING" >nul
if %errorlevel%==0 (
  echo [INFO] Frontend already listening on http://127.0.0.1:5173
) else (
  echo [START] Starting Vite frontend on http://127.0.0.1:5173 ...
  start "REALVISION Frontend" /D "%ROOT%frontend" cmd /c "npm run dev -- --host 127.0.0.1 --port 5173"
)

echo [WAIT] Waiting for backend health check...
timeout /t 4 /nobreak >nul
powershell -NoProfile -Command "try { $r = Invoke-RestMethod 'http://127.0.0.1:8000/health' -TimeoutSec 10; Write-Host '[OK] Backend status:' $r.status 'version:' $r.version } catch { Write-Host '[WARN] Backend still starting; refresh browser shortly.' }"

echo Opening http://127.0.0.1:5173/ ...
start "" "http://127.0.0.1:5173/"
exit /b 0
