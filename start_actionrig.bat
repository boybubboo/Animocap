@echo off
setlocal EnableExtensions
title ActionRig Studio Launcher

cd /d "%~dp0"

echo ================================================================
echo   ActionRig Studio - One-Click Local RTX Launcher
echo ================================================================
echo.

if not exist "package.json" goto missing_project

REM 1. Verify Node.js is available
node -v >nul 2>&1
if errorlevel 1 goto missing_node

REM 2. Verify real Python is available (catches Microsoft Store stub)
set "PY_CMD="
python --version >nul 2>&1
if not errorlevel 1 set "PY_CMD=python"
if defined PY_CMD goto check_deps

py -3 --version >nul 2>&1
if not errorlevel 1 set "PY_CMD=py -3"
if defined PY_CMD goto check_deps

goto missing_python

:check_deps
REM 3. Install frontend dependencies once
if exist "node_modules\.bin\vite.cmd" goto deps_ready
echo [1/3] First-time setup: installing web app packages via npm install...
call npm install
if errorlevel 1 goto npm_retry
goto launch_services

:npm_retry
echo [1/3] Retrying npm install with legacy peer resolution...
call npm install --legacy-peer-deps
if errorlevel 1 goto npm_failed
goto launch_services

:deps_ready
echo [1/3] Web app packages already installed.

:launch_services
REM 4. Start the dual-engine Python GPU bridge in its own window
echo [2/3] Starting local RTX GPU bridge: Google GNM + Meta ActionMesh v2...
echo       First launch auto-installs PyTorch CUDA inside .actionmesh_venv.
start "ActionRig GPU Bridge - Port 8765" /D "%~dp0." cmd /k %PY_CMD% local_bridge\actionrig_dual_bridge.py

REM 5. Launch Vite dev server on dedicated http://localhost:3173 in its own window
echo [3/3] Starting ActionRig Studio at http://localhost:3173 ...
start "ActionRig Web App - Port 3173" /D "%~dp0." cmd /k node_modules\.bin\vite.cmd --port 3173 --strictPort --host 127.0.0.1

REM Wait briefly so Vite binds port 3173, then open the browser automatically
ping 127.0.0.1 -n 5 >nul
start "" "http://localhost:3173"

echo.
echo Done! Your browser is opening http://localhost:3173
echo ActionRig will auto-connect to the GPU bridge once it finishes booting.
echo Keep the two terminal windows open while using the studio.
echo.
pause
exit /b 0

:missing_project
echo [ERROR] Could not find package.json in this folder:
echo %CD%
echo Make sure you extracted the whole ZIP first and run start_actionrig.bat
echo from inside the extracted Animocap folder.
echo.
pause
exit /b 1

:missing_node
echo [ERROR] Node.js was not found on your computer.
echo Please install the LTS version from: https://nodejs.org/
echo Then restart your computer or double-click start_actionrig.bat again.
echo.
pause
exit /b 1

:missing_python
echo [ERROR] Python 3.10+ was not found on your computer.
echo Please install Python from: https://www.python.org/downloads/
echo IMPORTANT: Check the box "Add Python to PATH" during installation.
echo Then double-click start_actionrig.bat again.
echo.
pause
exit /b 1

:npm_failed
echo.
echo [ERROR] npm install failed. Check the messages above for details.
echo.
pause
exit /b 1
