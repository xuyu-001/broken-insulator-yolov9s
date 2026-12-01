@echo off
cd /d "%~dp0"
if exist ".venv\Scripts\python.exe" (
  ".venv\Scripts\python.exe" "scripts\predict.py" %*
) else (
  python "scripts\predict.py" %*
)
pause
