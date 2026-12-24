

@echo off
title Stochastic Enterprise Decision and Resource Optimization System

cd /d "%~dp0"

echo ==========================================
echo   STOCHASTIC OPTIMIZATION SYSTEM
echo ==========================================
echo.

if not exist ".venv\Scripts\python.exe" (
    echo ERROR: Python virtual environment not found.
    pause
    exit /b 1
)

echo Starting Streamlit dashboard...
echo.

".venv\Scripts\python.exe" -m streamlit run app\streamlit_app.py

echo.
echo Dashboard process has stopped.
pause
