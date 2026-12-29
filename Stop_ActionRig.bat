@echo off
setlocal EnableExtensions
title Stop ActionRig Studio

echo Stopping ActionRig Studio background processes...

powershell -NoProfile -ExecutionPolicy Bypass -Command ^
  "$root = [regex]::Escape('%~dp0'.TrimEnd('\')); " ^
  "Get-CimInstance Win32_Process | Where-Object { " ^
  "  ($_.CommandLine -match 'actionrig_dual_bridge\.py') -or " ^
  "  (($_.Name -eq 'node.exe') -and ($_.CommandLine -match $root) -and ($_.CommandLine -match 'vite')) " ^
  "} | ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }"

echo Done! ActionRig Studio and the local GPU bridge have been stopped.
echo (Your other apps on port 3000/3001 were left untouched.)
ping 127.0.0.1 -n 3 >nul
exit /b 0
