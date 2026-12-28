@echo off
title REALVISION 2.0 — Cloudflare Quick Tunnel
setlocal enabledelayedexpansion

set "ROOT=%~dp0"
set "LOG=%ROOT%backend\data\cloudflared.log"

set "CF="
where cloudflared >nul 2>&1
if %errorlevel%==0 set "CF=cloudflared"
if "%CF%"=="" if exist "C:\Program Files (x86)\cloudflared\cloudflared.exe" set "CF=C:\Program Files (x86)\cloudflared\cloudflared.exe"
if "%CF%"=="" if exist "C:\Program Files\cloudflared\cloudflared.exe" set "CF=C:\Program Files\cloudflared\cloudflared.exe"

if "%CF%"=="" (
  echo [ERROR] cloudflared not found. Install via: winget install --id Cloudflare.cloudflared
  exit /b 1
)

tasklist /FI "IMAGENAME eq cloudflared.exe" 2>nul | findstr /I "cloudflared.exe" >nul
if %errorlevel%==0 (
  echo [INFO] cloudflared is already running. Check %LOG% for active URL.
  if exist "%LOG%" powershell -NoProfile -Command "$m = Select-String -Path '%LOG%' -Pattern 'https://[a-z0-9-]+\.trycloudflare\.com' | Select-Object -Last 1; if ($m) { Write-Host '[URL]' $m.Matches.Value }"
  exit /b 0
)

if not exist "%ROOT%backend\data" mkdir "%ROOT%backend\data"
if exist "%LOG%" del /f /q "%LOG%" >nul 2>&1

echo [START] Starting Cloudflare Quick Tunnel for http://127.0.0.1:8000 ...
start "REALVISION Cloudflare Tunnel" /MIN cmd /c ""%CF%" tunnel --url http://127.0.0.1:8000 --no-autoupdate --logfile "%LOG%""

echo [WAIT] Waiting for public HTTPS URL...
powershell -NoProfile -Command "for ($i=0; $i -lt 25; $i++) { if (Test-Path '%LOG%') { $m = Select-String -Path '%LOG%' -Pattern 'https://[a-z0-9-]+\.trycloudflare\.com' | Select-Object -Last 1; if ($m) { Write-Host ''; Write-Host '========================================================'; Write-Host ('[PUBLIC BACKEND URL] ' + $m.Matches.Value); Write-Host ('[HEALTH CHECK URL]   ' + $m.Matches.Value + '/health'); Write-Host 'NOTE: If this URL changed, update VITE_API_BASE_URL in Vercel and redeploy.'; Write-Host '========================================================'; exit 0 } }; Start-Sleep -Seconds 1 }; Write-Host '[WARN] Tunnel URL not printed yet; inspect %LOG%'"
exit /b 0
