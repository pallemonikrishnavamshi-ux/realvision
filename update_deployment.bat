@echo off
title REALVISION 2.0 — Update Local Backend & Verify
setlocal

set "ROOT=%~dp0"
set "PY=%ROOT%backend\.venv\Scripts\python.exe"
set "PYTEST=%ROOT%backend\.venv\Scripts\pytest.exe"

echo ========================================================
echo   REALVISION 2.0 — Safe Backend Update & Restart
echo   NOTE: Frontend updates deploy automatically on Vercel
echo         when pushed to GitHub main.
echo ========================================================

echo [1/4] Pulling latest commits from origin/main...
git -C "%ROOT%" pull --ff-only origin main
if errorlevel 1 (
  echo [ERROR] git pull failed. Resolve local changes first.
  exit /b 1
)

echo [2/4] Ensuring backend dependencies are installed...
"%PY%" -m pip install -r "%ROOT%backend\requirements.txt" --quiet
"%PY%" -m pip install "psycopg[binary]>=3.2.0,<4.0.0" --quiet

echo [3/4] Running backend regression tests...
"%PYTEST%" "%ROOT%backend\tests" -v
if errorlevel 1 (
  echo [ERROR] Tests failed! Backend was NOT restarted.
  exit /b 1
)

echo [4/4] Restarting local FastAPI backend (keeping Cloudflare Tunnel URL alive)...
powershell -NoProfile -Command "$conns = Get-NetTCPConnection -LocalPort 8000 -State Listen -ErrorAction SilentlyContinue; foreach ($c in $conns) { Stop-Process -Id $c.OwningProcess -Force -ErrorAction SilentlyContinue; Write-Host ('[STOPPED] Port 8000 PID ' + $c.OwningProcess) }"
timeout /t 2 /nobreak >nul
call "%ROOT%start_realvision.bat"

echo.
echo [DONE] Backend updated and running. Active Cloudflare Tunnel URL was preserved!
exit /b 0
