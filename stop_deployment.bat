@echo off
title REALVISION 2.0 — Stop Deployment
echo Stopping REALVISION backend (port 8000), local frontend (port 5173), and Cloudflare Tunnel...
taskkill /IM cloudflared.exe /F >nul 2>&1
if %errorlevel%==0 echo [STOPPED] cloudflared.exe
powershell -NoProfile -Command "foreach ($p in 5173,8000) { $conns = Get-NetTCPConnection -LocalPort $p -State Listen -ErrorAction SilentlyContinue; foreach ($c in $conns) { Stop-Process -Id $c.OwningProcess -Force -ErrorAction SilentlyContinue; Write-Host ('[STOPPED] Port ' + $p + ' PID ' + $c.OwningProcess) } }"
echo Done. Local SQLite database, Supabase data, and uploaded media remain completely intact.
