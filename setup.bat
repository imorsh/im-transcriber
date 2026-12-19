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
    where py >nul 2>nul
    if not errorlevel 1 set "BASE=py"
)
if not defined BASE (
    echo Python 3.12+ not found. Install Python from https://www.python.org/ first.
    pause
    exit /b 1
)
if not exist "%ROOT%.venv\Scripts\python.exe" (
    echo Creating virtual environment .venv ...
    "%BASE%" -m venv "%ROOT%.venv"
    if errorlevel 1 (
        echo Failed to create .venv.
        pause
        exit /b 1
    )
)
set "VENV_PY=%ROOT%.venv\Scripts\python.exe"
"%VENV_PY%" -m pip install --upgrade pip >nul 2>nul
if exist "%ROOT%vendor\wheels\" goto :local_wheels
"%VENV_PY%" -m pip install -r "%ROOT%requirements.txt"
goto :installed
:local_wheels
echo Installing from local wheels vendor\wheels ^(offline^) ...
"%VENV_PY%" -m pip install --no-index --find-links "%ROOT%vendor\wheels" -r "%ROOT%requirements.txt"
:installed
if errorlevel 1 (
    echo.
    echo Installation failed - see messages above.
    pause
    exit /b 1
)
echo.
echo Dependencies installed into .venv. Run transcribe.bat to start.
pause
exit /b 0
