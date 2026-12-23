@echo off
rem Phone/browser driving page with the SIMULATOR (no car, works on any Wi-Fi). Double-click this file.
rem The browser opens at http://localhost:8000. Stop: close this window.
cd /d "%~dp0"
start "" /b cmd /c "timeout /t 6 /nobreak >nul & start http://localhost:8000"
.venv\Scripts\python run_web.py --no-client-watchdog
pause
