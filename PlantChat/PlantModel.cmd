@echo off
rem Double-click to open PlantChat straight in the Plant builder (the semantic layer).
start "" "%~dp0..\.venv\Scripts\pythonw.exe" "%~dp0app.py" --builder
