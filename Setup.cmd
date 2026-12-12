@echo off
rem Double-click once to set up PlantChat in this folder: Python packages, the model server
rem and the AI model (see setup\README.md). Safe to run again. Options: Setup.cmd --help
cd /d "%~dp0"
set "PY="
where py >nul 2>nul && set "PY=py -3"
if not defined PY where python >nul 2>nul && set "PY=python"
if not defined PY (
  echo Python was not found. Install Python 3.12 from python.org, tick "Add python.exe to PATH", then run this again.
  pause
  exit /b 1
)
%PY% setup\setup.py %*
echo.
pause
