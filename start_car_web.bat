@echo off
rem Phone/browser driving page with the REAL car (Windows). Double-click this file.
rem 1) First join the car's Wi-Fi.  2) Double-click.  3) The browser opens at http://localhost:8000
rem Stop: press k or Space in this window (= KILL), then close the window.
cd /d "%~dp0"
start "" /b cmd /c "timeout /t 6 /nobreak >nul & start http://localhost:8000"
.venv\Scripts\python run_web.py --source real --no-client-watchdog
pause
