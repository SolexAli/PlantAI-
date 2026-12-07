@echo off
rem Double-click to open the Plant model builder (the semantic layer) in its own window.
start "" "%~dp0..\.venv\Scripts\pythonw.exe" "%~dp0app.py" --builder
