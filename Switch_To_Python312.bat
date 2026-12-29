@echo off
setlocal EnableExtensions
title ActionRig Studio - Switch Bridge to Python 3.12

cd /d "%~dp0"
set "LOG=%~dp0setup_py312.log"

echo ================================================================
echo   ActionRig Studio - Install Python 3.12 for Real AI Engines
echo ================================================================
echo.
echo Note: Your downloaded weights in .actionmesh_models are NOT touched.
echo       Your Python 3.15 stays installed for your other apps.
echo.

REM 1. Check if Python 3.12 is already available via py launcher
py -3.12 --version >nul 2>&1
if not errorlevel 1 goto have_py312

echo [1/4] Python 3.12 not found - installing via winget...
where winget >nul 2>&1
if errorlevel 1 goto no_winget

winget install -e --id Python.Python.3.12 --accept-package-agreements --accept-source-agreements
if errorlevel 1 goto winget_failed

py -3.12 --version >nul 2>&1
if errorlevel 1 goto restart_needed

:have_py312
echo [1/4] Using Python 3.12:
py -3.12 --version

REM 2. Stop running GPU bridge so .actionmesh_venv files are unlocked
echo.
echo [2/4] Stopping any running GPU bridge process...
powershell -NoProfile -ExecutionPolicy Bypass -Command "Get-CimInstance Win32_Process | Where-Object { $_.CommandLine -match 'actionrig_dual_bridge\.py' } | ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }"
ping 127.0.0.1 -n 3 >nul

REM 3. Recreate .actionmesh_venv cleanly with Python 3.12 (leaves .actionmesh_models untouched)
echo [3/4] Rebuilding .actionmesh_venv with Python 3.12...
if exist ".actionmesh_venv" rmdir /s /q ".actionmesh_venv"
py -3.12 -m venv ".actionmesh_venv"
if errorlevel 1 goto venv_failed

set "VPY=%~dp0.actionmesh_venv\Scripts\python.exe"

echo [4/4] Installing CUDA PyTorch, bridge packages, Google GNM, and ActionMeshV2...
echo ActionRig Python 3.12 Setup Log > "%LOG%"
"%VPY%" -m pip install --upgrade pip -q >> "%LOG%" 2>&1

echo   - Installing PyTorch CUDA wheels...
"%VPY%" -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126 >> "%LOG%" 2>&1
if errorlevel 1 "%VPY%" -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124 >> "%LOG%" 2>&1

echo   - Installing FastAPI, Uvicorn, OpenCV, NumPy, HuggingFace Hub, MediaPipe...
"%VPY%" -m pip install fastapi uvicorn python-multipart opencv-python numpy huggingface_hub mediapipe >> "%LOG%" 2>&1

if not exist "local_bridge\repos\GNM" goto skip_gnm
echo   - Installing Google GNM v4 prediction stack...
"%VPY%" -m pip install -e "local_bridge\repos\GNM[predict]" >> "%LOG%" 2>&1
if errorlevel 1 echo     [WARN] Google GNM hit an issue - check setup_py312.log
if not errorlevel 1 echo     [OK] Google GNM installed cleanly!

:skip_gnm
if not exist "local_bridge\repos\ActionMeshV2" goto skip_am
echo   - Installing Meta ActionMesh v2 Python packages...
"%VPY%" -m pip install -r "local_bridge\repos\ActionMeshV2\requirements.txt" >> "%LOG%" 2>&1
"%VPY%" -m pip install --no-deps -e "local_bridge\repos\ActionMeshV2" >> "%LOG%" 2>&1
echo     [OK] ActionMeshV2 Python packages processed.

:skip_am

echo ok> ".actionmesh_venv\.deps_installed_v5"

echo.
echo ================================================================
echo   Done! Click your ActionRig Studio taskbar icon to launch.
echo   Full details saved to setup_py312.log
echo ================================================================
echo.
pause
exit /b 0

:no_winget
echo [ERROR] winget was not found on your PC.
echo Please install Python 3.12 manually from https://www.python.org/downloads/
echo Then run Switch_To_Python312.bat again.
pause
exit /b 1

:winget_failed
echo [ERROR] Could not install Python 3.12 automatically via winget.
echo Please install Python 3.12 manually from https://www.python.org/downloads/
echo Then run Switch_To_Python312.bat again.
pause
exit /b 1

:restart_needed
echo.
echo Python 3.12 finished installing! Please close this window and
echo double-click Switch_To_Python312.bat once more to build the environment.
pause
exit /b 0

:venv_failed
echo [ERROR] Failed to create Python 3.12 virtual environment.
pause
exit /b 1
