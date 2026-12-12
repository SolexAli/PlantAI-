@echo off
rem First-time setup on the work laptop: Python packages for PlantChat and for reading PI,
rem then the PI check. Safe to run again (it only installs what is missing or outdated).
rem The PI AF SDK itself is not installed here: it comes with PI AF Client (ask IT).
setlocal
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
  echo Creating the Python environment in .venv ...
  py -3 -m venv .venv 2>nul || python -m venv .venv
  if errorlevel 1 (
    echo Could not create .venv. Install 64-bit Python 3.11 or newer from python.org, then run this again.
    pause
    exit /b 1
  )
)
set PY=.venv\Scripts\python.exe

echo.
echo Installing PlantChat packages ...
%PY% -m pip install --upgrade pip >nul
%PY% -m pip install -r PlantChat\requirements.txt -r PlantData\requirements.txt || goto :pipfail
echo.
echo Installing the PI packages (pythonnet, PIconnect, tzlocal) ...
%PY% -m pip install -r PlantData\requirements-work.txt || goto :pipfail

echo.
%PY% PlantData\check_pi.py %*
echo.
echo Done. Start PlantChat with PlantChat\PlantChat.cmd. With "source: auto" it uses PI when the check above passed.
pause
exit /b 0

:pipfail
echo.
echo pip could not install the packages. Behind a company proxy, try:
echo   %PY% -m pip install --proxy http://YOUR-PROXY:PORT -r PlantData\requirements-work.txt
echo or ask IT which Python package mirror to use.
pause
exit /b 1
