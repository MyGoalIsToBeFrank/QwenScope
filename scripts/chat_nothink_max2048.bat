@echo off
cd /d "%~dp0"
python ".\chat.py" --max-new-tokens 2048
if errorlevel 1 pause
