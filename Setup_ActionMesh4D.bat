@echo off
title ActionRig Studio - Setup ActionMesh v2 4D
cd /d "%~dp0"
if not exist ".actionmesh_venv\Scripts\python.exe" goto no_venv
".actionmesh_venv\Scripts\python.exe" -u "local_bridge\setup_actionmesh4d.py"
echo.
pause
exit /b 0

:no_venv
echo [ERROR] .actionmesh_venv not found. Run Switch_To_Python312.bat first.
pause
exit /b 1
