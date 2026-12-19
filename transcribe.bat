@echo off
chcp 65001 >nul
setlocal EnableExtensions
set "ROOT=%~dp0"
set "PY=%ROOT%.python\cpython-3.12.15-windows-x86_64-none\python.exe"
set "PYW=%ROOT%.python\cpython-3.12.15-windows-x86_64-none\pythonw.exe"

if not exist "%PY%" (
    for %%I in (python.exe) do set "PY=%%~$PATH:I"
    set "PYW=%PY%"
)
if not exist "%PY%" (
    echo.
    echo [ERROR] Python not found. Install Python 3.12 or put a portable one in "%ROOT%.python\"
    echo         и установите зависимости: pip install -r requirements.txt
    echo.
    pause
    exit /b 1
)

cd /d "%ROOT%"

rem No arguments (double click): open the GUI
if "%~1"=="" (
    if exist "%PYW%" (
        start "" "%PYW%" -m app.gui
    ) else (
        start "" "%PY%" -m app.gui
    )
    exit /b 0
)

rem Files/folders dropped onto this .bat: run the CLI
"%PY%" -m app.transcribe %*
set "RC=%ERRORLEVEL%"
echo.
pause
exit /b %RC%
