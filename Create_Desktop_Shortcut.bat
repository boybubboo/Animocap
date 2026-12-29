@echo off
setlocal EnableExtensions
title Create ActionRig Studio Shortcut

set "ROOT=%~dp0"
if "%ROOT:~-1%"=="\" set "ROOT=%ROOT:~0,-1%"

echo Creating taskbar-ready "ActionRig Studio" shortcut on your Desktop...

powershell -NoProfile -ExecutionPolicy Bypass -Command ^
  "$root = '%ROOT%'; " ^
  "$desktop = [Environment]::GetFolderPath('Desktop'); " ^
  "$lnkPath = Join-Path $desktop 'ActionRig Studio.lnk'; " ^
  "$ws = New-Object -ComObject WScript.Shell; " ^
  "$s = $ws.CreateShortcut($lnkPath); " ^
  "$s.TargetPath = Join-Path $env:WINDIR 'System32\wscript.exe'; " ^
  "$s.Arguments = [char]34 + (Join-Path $root 'ActionRig_OneClick.vbs') + [char]34; " ^
  "$s.WorkingDirectory = $root; " ^
  "$s.IconLocation = (Join-Path $root 'actionrig.ico') + ',0'; " ^
  "$s.Description = 'ActionRig Studio - One-Click Local RTX Motion Capture'; " ^
  "$s.Save(); " ^
  "Write-Host ('Created: ' + $lnkPath)"

echo.
echo Done! Right-click "ActionRig Studio" on your Desktop and choose:
echo   Show more options -^> Pin to taskbar
echo.
pause
exit /b 0
