@echo off
title REALVISION 2.0 — Full Deployment Launcher
setlocal

set "ROOT=%~dp0"
echo ========================================================
echo   REALVISION 2.0 — Free Cloud Deployment Launcher
echo   Backend: Local FastAPI + Cloudflare Quick Tunnel ($0/mo)
echo   Frontend: Vercel Hobby ($0/mo)
echo   DB/Storage: Supabase Free ($0/mo)
echo   Developer: Krishna Vamshi (Individual Project)
echo ========================================================

call "%ROOT%start_realvision.bat"
if errorlevel 1 exit /b 1

call "%ROOT%start_tunnel.bat"
if errorlevel 1 exit /b 1

echo.
echo Keep this laptop awake and connected to the internet while visitors use the website.
echo Run stop_deployment.bat anytime to stop backend and tunnel cleanly.
exit /b 0
