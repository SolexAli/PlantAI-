@echo off
rem Double-click to open PlantChat in its own window (no console).
start "" "%~dp0..\.venv\Scripts\pythonw.exe" "%~dp0app.py"
