@echo off
chcp 65001 >nul
setlocal EnableExtensions
set "ROOT=%~dp0"
set "PY=%ROOT%.python\cpython-3.12.15-windows-x86_64-none\python.exe"
if not exist "%PY%" for %%I in (python.exe) do set "PY=%%~$PATH:I"
if not exist "%PY%" (
    echo Python not found. Run setup.bat first.
    pause
    exit /b 1
)
cd /d "%ROOT%"
"%PY%" -X utf8 "%ROOT%build_portable.py"
pause