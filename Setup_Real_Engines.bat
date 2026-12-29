@echo off
setlocal EnableExtensions
title ActionRig Studio - Setup Real Engines

cd /d "%~dp0"
set "VPY=%~dp0.actionmesh_venv\Scripts\python.exe"
set "LOG=%~dp0setup_engines.log"

echo ================================================================
echo   ActionRig Studio - Real Engine Check and Setup
echo ================================================================
echo.
echo ActionRig Studio Engine Setup Log > "%LOG%"

if not exist "%VPY%" goto no_venv

echo [1/4] Checking Python, Git, and CUDA build tools...
"%VPY%" -c "import sys; print('Python:', sys.version.split()[0])"
"%VPY%" -c "import sys; print('Python:', sys.version.split()[0])" >> "%LOG%"

where git >nul 2>&1
if errorlevel 1 goto no_git
echo   [OK] Git found.
echo [OK] Git found. >> "%LOG%"

set "HAS_NVCC=0"
where nvcc >nul 2>&1
if not errorlevel 1 set "HAS_NVCC=1"
if "%HAS_NVCC%"=="1" echo   [OK] CUDA Toolkit (nvcc) found.
if "%HAS_NVCC%"=="0" echo   [INFO] CUDA Toolkit (nvcc) not on PATH.

set "HAS_CL=0"
where cl >nul 2>&1
if not errorlevel 1 set "HAS_CL=1"
if "%HAS_CL%"=="1" echo   [OK] Visual Studio C++ compiler (cl.exe) found.
if "%HAS_CL%"=="0" echo   [INFO] Visual Studio C++ Build Tools (cl.exe) not on PATH.

if not exist "local_bridge\repos" mkdir "local_bridge\repos"

echo.
echo [2/4] Setting up Google GNM v4 repo...
if not exist "local_bridge\repos\GNM" (
    git clone --depth 1 https://github.com/google/GNM.git "local_bridge\repos\GNM" >> "%LOG%" 2>&1
)
"%VPY%" -c "import sys; raise SystemExit(0 if sys.version_info >= (3,12) else 1)"
if errorlevel 1 goto gnm_old_py

echo   Installing google/GNM prediction extras...
"%VPY%" -m pip install -e "local_bridge\repos\GNM[predict]" >> "%LOG%" 2>&1
if errorlevel 1 echo   [WARN] google/GNM install hit an issue - check setup_engines.log
if not errorlevel 1 echo   [OK] google/GNM package installed!
goto setup_actionmesh

:gnm_old_py
echo   [SKIP] google/GNM requires Python 3.12+. Recreate venv with Python 3.12 to enable it.
echo [SKIP] google/GNM requires Python 3.12+. >> "%LOG%"

:setup_actionmesh
echo.
echo [3/4] Setting up Meta ActionMesh v2 repo...
if not exist "local_bridge\repos\ActionMeshV2" (
    git clone --depth 1 https://github.com/facebookresearch/ActionMeshV2.git "local_bridge\repos\ActionMeshV2" >> "%LOG%" 2>&1
)
if exist "local_bridge\repos\ActionMeshV2\.git" (
    pushd "local_bridge\repos\ActionMeshV2"
    git submodule update --init --recursive >> "%LOG%" 2>&1
    popd
)
if exist "local_bridge\repos\ActionMeshV2\requirements.txt" (
    echo   Installing ActionMeshV2 Python requirements...
    "%VPY%" -m pip install -r "local_bridge\repos\ActionMeshV2\requirements.txt" >> "%LOG%" 2>&1
    "%VPY%" -m pip install --no-deps -e "local_bridge\repos\ActionMeshV2" >> "%LOG%" 2>&1
)

echo.
echo [4/4] Checking ActionMeshV2 CUDA extensions (diso + gsplat)...
if "%HAS_CL%"=="0" goto need_build_tools
if "%HAS_NVCC%"=="0" goto need_build_tools
echo   Compiling diso and gsplat (this takes a few minutes)...
"%VPY%" -m pip install diso --no-build-isolation >> "%LOG%" 2>&1
"%VPY%" -m pip install gsplat --no-binary gsplat --no-build-isolation >> "%LOG%" 2>&1
echo   [DONE] Check setup_engines.log for full build results.
goto finish

:need_build_tools
echo   [INFO] To compile diso and gsplat on Windows, install:
echo          1. Visual Studio Build Tools (Desktop development with C++)
echo          2. NVIDIA CUDA Toolkit (matching your PyTorch CUDA version)
echo          Then run Setup_Real_Engines.bat again from a VS Developer Prompt.
echo [INFO] Missing cl.exe or nvcc for diso/gsplat. >> "%LOG%"
goto finish

:no_venv
echo [ERROR] .actionmesh_venv not found. Run ActionRig Studio once first.
pause
exit /b 1

:no_git
echo [ERROR] Git is not installed on your PC.
echo Install Git from https://git-scm.com/download/win then run this again.
echo [ERROR] Git not found. >> "%LOG%"
pause
exit /b 1

:finish
echo.
echo Done! Restart ActionRig Studio once via Shut Down Studio + taskbar icon.
echo Full log saved to setup_engines.log
echo.
pause
exit /b 0
