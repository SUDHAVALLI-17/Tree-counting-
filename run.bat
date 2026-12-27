@echo off
cd /d "%~dp0"
python main.py
if not errorlevel 1 start outputs
pause
