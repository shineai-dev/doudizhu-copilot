@echo off
cd /d "%~dp0"
set PYTHONPATH=src
".venv\Scripts\python.exe" -m doudizhu_copilot.ui.main
if errorlevel 1 (
    echo.
    echo [doudizhu-copilot] Exited with error code %errorlevel%.
    pause
)
