@echo off
setlocal
cd /d "%~dp0"
set PORT=5500

if /i "%~1"=="--no-open" goto :serve

start "" powershell -NoProfile -WindowStyle Hidden -Command "Start-Sleep -Seconds 2; $u='http://127.0.0.1:%PORT%/'; $c='C:\Program Files\Google\Chrome\Application\chrome.exe'; $e='C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe'; if (Test-Path $c) { Start-Process $c -ArgumentList '--autoplay-policy=no-user-gesture-required','--new-window',$u } elseif (Test-Path $e) { Start-Process $e -ArgumentList '--autoplay-policy=no-user-gesture-required','--new-window',$u } else { Start-Process $u }"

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
