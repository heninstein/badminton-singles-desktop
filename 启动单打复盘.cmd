@echo off
cd /d "%~dp0"
".venv\Scripts\python.exe" -B app.py --port 18806
if errorlevel 1 pause
