@echo off
setlocal EnableExtensions
title ActionRig Studio - Setup ActionMesh v2 4D (CUDA Build)

cd /d "%~dp0"
set "VPY=%~dp0.actionmesh_venv\Scripts\python.exe"
set "LOG=%~dp0setup_actionmesh4d.log"

echo ================================================================
echo   ActionRig Studio - ActionMesh v2 4D One-Click Setup
echo ================================================================
echo.
echo This installs Visual Studio C++ Build Tools and the NVIDIA CUDA
echo Toolkit (if missing), then compiles diso and gsplat for 4D mesh
echo generation on your GPU.
echo.
echo Note: Expect a large download (several GB) and 10-20 minutes total.
echo       Windows may ask for Administrator permission once or twice.
echo.
echo ActionRig Studio ActionMesh 4D Setup Log > "%LOG%"

if not exist "%VPY%" goto no_venv

echo [1/6] Detecting PyTorch CUDA version and GPU compute capability...
set "TORCH_CUDA="
set "GPU_ARCH="
set "CUDA_INFO=%TEMP%\actionrig_cuda_info.txt"
"%VPY%" -c "import torch; c=torch.version.cuda or ''; cc=torch.cuda.get_device_capability(0) if torch.cuda.is_available() else (0,0); print(f'{c}|{cc[0]}.{cc[1]}')" > "%CUDA_INFO%" 2>> "%LOG%"
if exist "%CUDA_INFO%" (
    for /f "usebackq tokens=1,2 delims=|" %%A in ("%CUDA_INFO%") do (
        set "TORCH_CUDA=%%A"
        set "GPU_ARCH=%%B"
    )
    del /q "%CUDA_INFO%" >nul 2>&1
)
echo   PyTorch CUDA : %TORCH_CUDA%
echo   GPU Arch     : %GPU_ARCH%
echo PyTorch CUDA: %TORCH_CUDA%  GPU Arch: %GPU_ARCH% >> "%LOG%"

if "%TORCH_CUDA%"=="" goto no_torch_cuda
if "%GPU_ARCH%"=="0.0" goto no_torch_cuda

REM Determine winget CUDA version prefix (e.g. 12.6 or 12.4)
set "CUDA_MM="
for /f "tokens=1,2 delims=." %%A in ("%TORCH_CUDA%") do set "CUDA_MM=%%A.%%B"

echo.
echo [2/6] Checking Visual Studio C++ Build Tools (cl.exe / vcvars64.bat)...
set "VCVARS="
call :find_vcvars
if not "%VCVARS%"=="" goto have_vs

where winget >nul 2>&1
if errorlevel 1 goto no_winget
echo   Not found - installing Visual Studio 2022 C++ Build Tools via winget...
echo   (A Visual Studio installer progress window may appear; please wait.)
winget install -e --id Microsoft.VisualStudio.2022.BuildTools --accept-package-agreements --accept-source-agreements --override "--passive --wait --add Microsoft.VisualStudio.Workload.VCTools --includeRecommended" >> "%LOG%" 2>&1
call :find_vcvars
if "%VCVARS%"=="" goto vs_install_failed

:have_vs
echo   [OK] Found MSVC environment:
echo        %VCVARS%
echo [OK] VCVARS=%VCVARS% >> "%LOG%"

echo.
echo [3/6] Checking NVIDIA CUDA Toolkit (nvcc.exe)...
set "CUDA_BIN="
call :find_nvcc
if not "%CUDA_BIN%"=="" goto have_cuda

where winget >nul 2>&1
if errorlevel 1 goto no_winget
echo   Not found - installing NVIDIA CUDA Toolkit %CUDA_MM% via winget...
echo   (Large download; please leave this window open until it finishes.)
winget install -e --id Nvidia.CUDA -v %CUDA_MM% --accept-package-agreements --accept-source-agreements >> "%LOG%" 2>&1
if errorlevel 1 (
    echo   Exact version %CUDA_MM% not matched in winget - trying latest Nvidia.CUDA...
    winget install -e --id Nvidia.CUDA --accept-package-agreements --accept-source-agreements >> "%LOG%" 2>&1
)
call :find_nvcc
if "%CUDA_BIN%"=="" goto cuda_install_failed

:have_cuda
echo   [OK] Found CUDA bin:
echo        %CUDA_BIN%
echo [OK] CUDA_BIN=%CUDA_BIN% >> "%LOG%"

echo.
echo [4/6] Loading MSVC + CUDA build environment...
call "%VCVARS%" >> "%LOG%" 2>&1
for %%I in ("%CUDA_BIN%\..") do set "CUDA_HOME=%%~fI"
set "CUDA_PATH=%CUDA_HOME%"
set "PATH=%CUDA_BIN%;%PATH%"
set "TORCH_CUDA_ARCH_LIST=%GPU_ARCH%"
set "DISTUTILS_USE_SDK=1"
set "MSSDK=1"
set "USE_NINJA=1"

where cl >nul 2>&1
if errorlevel 1 goto vs_load_failed
where nvcc >nul 2>&1
if errorlevel 1 goto cuda_load_failed
echo   [OK] cl.exe and nvcc.exe ready!
nvcc --version >> "%LOG%" 2>&1

echo.
echo [5/6] Preparing ActionMeshV2 repo and build helpers (ninja, wheel, setuptools)...
if not exist "local_bridge\repos" mkdir "local_bridge\repos"
if not exist "local_bridge\repos\ActionMeshV2" (
    where git >nul 2>&1
    if errorlevel 1 goto no_git
    git clone --depth 1 https://github.com/facebookresearch/ActionMeshV2.git "local_bridge\repos\ActionMeshV2" >> "%LOG%" 2>&1
)
if exist "local_bridge\repos\ActionMeshV2\.git" (
    pushd "local_bridge\repos\ActionMeshV2"
    git submodule update --init --recursive >> "%LOG%" 2>&1
    popd
)
"%VPY%" -m pip install --upgrade ninja wheel setuptools packaging >> "%LOG%" 2>&1
if exist "local_bridge\repos\ActionMeshV2\requirements.txt" (
    "%VPY%" -m pip install -r "local_bridge\repos\ActionMeshV2\requirements.txt" >> "%LOG%" 2>&1
    "%VPY%" -m pip install --no-deps -e "local_bridge\repos\ActionMeshV2" >> "%LOG%" 2>&1
)

echo.
echo [6/6] Compiling CUDA extensions: diso and gsplat (arch %GPU_ARCH%)...
echo   - Building diso (this usually takes 1-3 minutes)...
"%VPY%" -m pip install diso --no-build-isolation >> "%LOG%" 2>&1
if errorlevel 1 goto diso_failed
echo   [OK] diso compiled and installed!

echo   - Building gsplat (this usually takes 3-8 minutes)...
"%VPY%" -m pip install gsplat --no-binary gsplat --no-build-isolation >> "%LOG%" 2>&1
if errorlevel 1 goto gsplat_failed
echo   [OK] gsplat compiled and installed!

echo.
echo Verifying ActionMesh 4D imports...
"%VPY%" -c "import diso, gsplat; print('[OK] diso and gsplat imported cleanly!')"
if errorlevel 1 goto verify_failed

echo.
echo ================================================================
echo   SUCCESS! ActionMesh v2 4D is READY on your RTX GPU!
echo   Restart ActionRig Studio (Shut Down Studio + taskbar icon),
echo   then open the 4D Mesh tab to generate animated 3D meshes.
echo   Full log saved to setup_actionmesh4d.log
echo ================================================================
echo.
pause
exit /b 0

:find_vcvars
set "VS_PATH="
set "VSWHERE=%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe"
set "VS_TMP=%TEMP%\actionrig_vs_path.txt"
if exist "%VSWHERE%" (
    "%VSWHERE%" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath > "%VS_TMP%" 2>nul
    if exist "%VS_TMP%" (
        set /p VS_PATH=<"%VS_TMP%"
        del /q "%VS_TMP%" >nul 2>&1
    )
)
if not "%VS_PATH%"=="" if exist "%VS_PATH%\VC\Auxiliary\Build\vcvars64.bat" set "VCVARS=%VS_PATH%\VC\Auxiliary\Build\vcvars64.bat"
if "%VCVARS%"=="" if exist "%ProgramFiles(x86)%\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" set "VCVARS=%ProgramFiles(x86)%\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat"
if "%VCVARS%"=="" if exist "%ProgramFiles%\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat" set "VCVARS=%ProgramFiles%\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat"
if "%VCVARS%"=="" if exist "%ProgramFiles%\Microsoft Visual Studio\2022\Professional\VC\Auxiliary\Build\vcvars64.bat" set "VCVARS=%ProgramFiles%\Microsoft Visual Studio\2022\Professional\VC\Auxiliary\Build\vcvars64.bat"
exit /b 0

:find_nvcc
set "CUDA_ROOT=%ProgramFiles%\NVIDIA GPU Computing Toolkit\CUDA"
if not "%CUDA_MM%"=="" if exist "%CUDA_ROOT%\v%CUDA_MM%\bin\nvcc.exe" set "CUDA_BIN=%CUDA_ROOT%\v%CUDA_MM%\bin"
if not "%CUDA_BIN%"=="" goto find_nvcc_trim
if exist "%CUDA_ROOT%" for /f "usebackq tokens=*" %%D in (`dir /b /ad /o-n "%CUDA_ROOT%\v*" 2^>nul`) do call :try_cuda_dir "%%D"
if not "%CUDA_BIN%"=="" goto find_nvcc_trim
for /f "usebackq tokens=*" %%W in (`where nvcc 2^>nul`) do call :try_cuda_path "%%~dpW"
:find_nvcc_trim
if not "%CUDA_BIN%"=="" if "%CUDA_BIN:~-1%"=="\" set "CUDA_BIN=%CUDA_BIN:~0,-1%"
exit /b 0

:try_cuda_dir
if not "%CUDA_BIN%"=="" exit /b 0
if exist "%CUDA_ROOT%\%~1\bin\nvcc.exe" set "CUDA_BIN=%CUDA_ROOT%\%~1\bin"
exit /b 0

:try_cuda_path
if not "%CUDA_BIN%"=="" exit /b 0
set "CUDA_BIN=%~1"
exit /b 0

:no_venv
echo [ERROR] .actionmesh_venv not found. Run ActionRig Studio or Switch_To_Python312.bat first.
pause
exit /b 1

:no_torch_cuda
echo [ERROR] PyTorch CUDA is not active in .actionmesh_venv. Run Switch_To_Python312.bat first.
pause
exit /b 1

:no_winget
echo [ERROR] winget was not found. Please install Visual Studio 2022 Build Tools
echo         (Desktop development with C++) and NVIDIA CUDA Toolkit %CUDA_MM% manually.
pause
exit /b 1

:no_git
echo [ERROR] Git was not found. Install Git for Windows, then run this script again.
pause
exit /b 1

:vs_install_failed
echo [ERROR] Visual Studio C++ Build Tools did not finish cleanly.
echo         Check setup_actionmesh4d.log or install "Desktop development with C++" manually.
pause
exit /b 1

:cuda_install_failed
echo [ERROR] NVIDIA CUDA Toolkit %CUDA_MM% was not found after install.
echo         If winget just finished, close this window and run Setup_ActionMesh4D.bat once more
echo         (or download CUDA Toolkit %CUDA_MM% from developer.nvidia.com/cuda-downloads).
pause
exit /b 1

:vs_load_failed
echo [ERROR] vcvars64.bat ran but cl.exe is still not on PATH. Check setup_actionmesh4d.log.
pause
exit /b 1

:cuda_load_failed
echo [ERROR] CUDA bin was found but nvcc.exe failed to run. Check setup_actionmesh4d.log.
pause
exit /b 1

:diso_failed
echo [ERROR] Building diso failed. Showing last 20 lines of setup_actionmesh4d.log:
echo.
powershell -NoProfile -Command "Get-Content -Tail 20 '%LOG%'"
pause
exit /b 1

:gsplat_failed
echo [ERROR] Building gsplat failed. Showing last 20 lines of setup_actionmesh4d.log:
echo.
powershell -NoProfile -Command "Get-Content -Tail 20 '%LOG%'"
pause
exit /b 1

:verify_failed
echo [ERROR] diso or gsplat failed to import. Check setup_actionmesh4d.log.
pause
exit /b 1
