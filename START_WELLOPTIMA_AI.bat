@echo off
setlocal
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\start_welloptima.ps1" %*
if errorlevel 1 (
    echo.
    echo [FAILED] WELLOPTIMA AI launcher encountered an error.
    pause
    exit /b 1
)
exit /b 0
