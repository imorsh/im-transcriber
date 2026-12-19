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
echo.
echo Python 3.12+ not found.
echo Install Python from https://www.python.org/ and run setup.bat once.
echo.
pause
exit /b 1

:found
cd /d "%ROOT%"
"%PY%" -c "import onnxruntime, faster_whisper, sherpa_onnx, docx" >nul 2>nul
if errorlevel 1 (
    echo.
    echo Dependencies are not installed. Run setup.bat once to install them.
    echo.
    pause
    exit /b 1
)
if "%~1"=="" (
    start "" "%PYW%" -m app.gui
    exit /b 0
)
"%PY%" -m app.transcribe %*
set "RC=%ERRORLEVEL%"
echo.
pause
exit /b %RC%
