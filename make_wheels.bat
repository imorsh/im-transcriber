@echo off
chcp 65001 >nul
setlocal EnableExtensions
set "ROOT=%~dp0"
cd /d "%ROOT%"
set "PIP_BREAK_SYSTEM_PACKAGES=1"
set "BASE="
if exist "%ROOT%.python\cpython-3.12.15-windows-x86_64-none\python.exe" set "BASE=%ROOT%.python\cpython-3.12.15-windows-x86_64-none\python.exe"
if not defined BASE for %%I in (python.exe) do if not defined BASE set "BASE=%%~$PATH:I"
if not defined BASE (
    echo Python 3.12+ not found.
    pause
    exit /b 1
)
if not exist "%ROOT%vendor\wheels" mkdir "%ROOT%vendor\wheels"
echo Downloading wheels for offline setup into vendor\wheels ...
"%BASE%" -m pip download -r "%ROOT%requirements.txt" -d "%ROOT%vendor\wheels"
if errorlevel 1 (
    echo Download failed.
    pause
    exit /b 1
)
echo Done. Copy vendor\wheels with the project: setup.bat will install offline.
pause
exit /b 0
