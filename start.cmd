@echo off
setlocal
cd /d "%~dp0"
set PORT=5500

if /i "%~1"=="--no-open" goto :serve

start "" powershell -NoProfile -WindowStyle Hidden -Command "Start-Sleep -Seconds 2; Start-Process 'http://127.0.0.1:%PORT%/'"

:serve
echo.
echo   Light Chaser - local server
echo   http://127.0.0.1:%PORT%/
echo   Close this window to stop the server.
echo.
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0serve.ps1" -Port %PORT%
echo.
echo Server stopped.
pause
