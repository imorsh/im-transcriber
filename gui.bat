@echo off
chcp 65001 >nul
setlocal EnableExtensions
set "ROOT=%~dp0"
set "PYW=%ROOT%.python\cpython-3.12.15-windows-x86_64-none\pythonw.exe"
set "PY=%ROOT%.python\cpython-3.12.15-windows-x86_64-none\python.exe"

if not exist "%PY%" (
    for %%I in (python.exe) do set "PY=%%~$PATH:I"
    set "PYW=%PY%"
)
if not exist "%PY%" (
    echo Python not found. Install Python 3.12 and: pip install -r requirements.txt
    pause
    exit /b 1
)

cd /d "%ROOT%"
if exist "%PYW%" (
    start "" "%PYW%" -m app.gui
) else (
    start "" "%PY%" -m app.gui
)
