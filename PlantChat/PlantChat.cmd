@echo off
rem Double-click to open PlantChat in its own window (no console).
rem Uses the Python inside the folder (work package), else the .venv made by Setup.cmd.
set "PY=%~dp0..\runtime\python\pythonw.exe"
if not exist "%PY%" set "PY=%~dp0..\.venv\Scripts\pythonw.exe"
if not exist "%PY%" (
  echo PlantChat is not set up yet: run Setup.cmd in the PlantAI folder first.
  pause
  exit /b 1
)
start "" "%PY%" "%~dp0app.py" %*
