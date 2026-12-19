@echo off
chcp 65001 >nul
setlocal EnableExtensions
set "ROOT=%~dp0"
echo Removing "downloaded from the Internet" mark (Mark of the Web) ...
powershell -NoProfile -ExecutionPolicy Bypass -Command "Get-ChildItem -LiteralPath '%ROOT%' -Recurse -File -ErrorAction SilentlyContinue | Unblock-File -ErrorAction SilentlyContinue"
echo Done. You can start transcribe.bat now.
pause
exit /b 0
