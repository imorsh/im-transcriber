@echo off
chcp 65001 >nul
setlocal EnableExtensions
set "ROOT=%~dp0"
set "PY=%ROOT%.python\cpython-3.12.15-windows-x86_64-none\python.exe"
set "PYW=%ROOT%.python\cpython-3.12.15-windows-x86_64-none\pythonw.exe"
if exist "%PY%" goto :found
if exist "%ROOT%.venv\Scripts\python.exe" (
    set "PY=%ROOT%.venv\Scripts\python.exe"
    set "PYW=%ROOT%.venv\Scripts\pythonw.exe"
    goto :found
)
if not defined PY for %%I in (python.exe) do set "PY=%%~$PATH:I"
if defined PY (
    set "PYW=%PY%"
    goto :found
)
where py >nul 2>nul
if not errorlevel 1 (
    set "PY=py"
    set "PYW=py"
    goto :found
)
echo Python 3.12+ not found. Run setup.bat once.
pause
exit /b 1

:found
cd /d "%ROOT%"
start "" "%PYW%" -m app.gui
