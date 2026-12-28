@echo off
title REALVISION 2.0 Stopper
echo Stopping REALVISION servers on ports 5173 and 8000 (data and database are preserved)...
powershell -NoProfile -Command "foreach ($p in 5173,8000) { $conns = Get-NetTCPConnection -LocalPort $p -State Listen -ErrorAction SilentlyContinue; foreach ($c in $conns) { Stop-Process -Id $c.OwningProcess -Force -ErrorAction SilentlyContinue; Write-Host ('[STOPPED] Port ' + $p + ' PID ' + $c.OwningProcess) } }"
echo Done. Saved analyses and database remain intact.
