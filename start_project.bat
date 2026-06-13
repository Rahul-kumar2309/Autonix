@echo off
title Autonix — Cyber-Physical Rescue System Starter
color 0b

echo.
echo   ══════════════════════════════════════════════════════════════
echo     Autonix — Cyber-Physical Rescue System Starter
echo   ══════════════════════════════════════════════════════════════
echo.

:: Check for Python
python --version >nul 2>&1
if %errorlevel% neq 0 (
    color 0c
    echo   [ERROR] Python is not installed or not in your PATH.
    echo           Please install Python 3.9+ to run this project.
    echo.
    pause
    exit /b
)

echo   [0/3] Terminating any existing servers on ports 5000 and 8000...
for /f "tokens=5" %%a in ('netstat -aon ^| findstr :5000 ^| findstr LISTENING') do taskkill /f /pid %%a >nul 2>&1
for /f "tokens=5" %%a in ('netstat -aon ^| findstr :8000 ^| findstr LISTENING') do taskkill /f /pid %%a >nul 2>&1

echo.
echo   [1/3] Checking requirements and installing dependencies...
cd /d "%~dp0backend"
pip install -r requirements.txt
if %errorlevel% neq 0 (
    echo.
    echo   [WARNING] Some dependencies failed to install. Continuing anyway...
)
cd /d "%~dp0"

echo.
echo   [2/3] Starting Flask Backend in a new window...
start "Autonix Backend (Port 5000)" cmd /k "cd /d "%~dp0backend" && python app.py"

echo.
echo   [3/3] Starting Frontend Server (Port 8000) in a new window...
start "Autonix Frontend (Port 8000)" cmd /k "cd /d "%~dp0" && python -m http.server 8000"

echo.
echo   [+] Giving the backend a moment to initialize...
timeout /t 3 /nobreak >nul

echo   [+] Launching Autonix Dashboard in browser...
start http://localhost:8000

echo.
echo   ══════════════════════════════════════════════════════════════
echo     SYSTEM RUNNING:
echo      - Backend:  http://localhost:5000
echo      - Frontend: http://localhost:8000
echo.
echo     Close the separate terminal windows to shut down.
echo   ══════════════════════════════════════════════════════════════
echo.
pause
