@echo off
setlocal EnableExtensions
title Save HuggingFace Token (Optional Speed Boost)

echo ================================================================
echo   Optional: Save HuggingFace Read Token for Faster Downloads
echo ================================================================
echo.
echo Your token is saved ONLY in your Windows user environment (HF_TOKEN).
echo It is never uploaded to GitHub or stored inside the ActionRig app.
echo.
echo Get a free Read token at: https://huggingface.co/settings/tokens
echo.
set /p "HF_INPUT=Paste your hf_... token and press Enter (or leave blank to cancel): "
if "%HF_INPUT%"=="" goto cancelled

setx HF_TOKEN "%HF_INPUT%" >nul
if errorlevel 1 goto failed

echo.
echo Done! Saved HF_TOKEN locally for future model downloads.
echo Next time you launch ActionRig Studio, downloads will use Fast Auth.
echo.
pause
exit /b 0

:cancelled
echo.
echo Cancelled - nothing was changed.
echo.
pause
exit /b 0

:failed
echo.
echo [ERROR] Could not save HF_TOKEN. Make sure it does not contain quotes.
echo.
pause
exit /b 1
