@echo off
setlocal EnableExtensions
title ActionRig Studio Launcher

cd /d "%~dp0"

echo ================================================================
echo   ActionRig Studio — One-Click Local RTX Launcher
echo ================================================================
echo.

REM 1. Verify Node.js is available
where node >nul 2>&1
if errorlevel 1 (
    echo [ERROR] Node.js was not found on your PATH.
    echo Please install the LTS version from https://nodejs.org/ and run this file again.
    pause
    exit /b 1
)

REM 2. Verify Python is available (prefer python, fallback to py -3)
set "PY_CMD="
where python >nul 2>&1
if not errorlevel 1 set "PY_CMD=python"
if not defined PY_CMD (
    where py >nul 2>&1
    if not errorlevel 1 set "PY_CMD=py -3"
)
if not defined PY_CMD (
    echo [ERROR] Python 3.10+ was not found on your PATH.
    echo Please install Python from https://www.python.org/downloads/ (check "Add Python to PATH").
    pause
    exit /b 1
)

REM 3. Install frontend dependencies once
if not exist "node_modules" (
    echo [1/3] First-time setup: installing web app packages (npm install)...
    call npm install
    if errorlevel 1 (
        echo [ERROR] npm install failed. Check the messages above.
        pause
        exit /b 1
    )
) else (
    echo [1/3] Web app packages already installed.
)

REM 4. Start the dual-engine Python GPU bridge in its own window
echo [2/3] Starting local RTX GPU bridge (Google GNM + Meta ActionMesh v2)...
echo       (First launch auto-installs PyTorch CUDA + dependencies inside .actionmesh_venv.)
start "ActionRig GPU Bridge (:8765)" cmd /k "cd /d ""%~dp0"" && %PY_CMD% local_bridge\actionrig_dual_bridge.py"

REM 5. Launch Vite dev server on http://localhost:3000 in its own window
echo [3/3] Starting ActionRig Studio at http://localhost:3000 ...
start "ActionRig Web App (:3000)" cmd /k "cd /d ""%~dp0"" && npm run dev"

REM Wait briefly so Vite binds port 3000, then open the browser automatically
timeout /t 4 /nobreak >nul
start "" "http://localhost:3000"

echo.
echo Done! Chrome is opening http://localhost:3000
echo ActionRig will auto-connect to the GPU bridge the moment it finishes booting.
echo Keep the two small terminal windows open while using the studio.
echo.
timeout /t 6 /nobreak >nul
