@echo off
setlocal enabledelayedexpansion
rem Puts the PlantAI work package together. Needs no admin rights, no Python, no internet:
rem it only uses programs that come with Windows (tar, certutil, copy) and writes to one folder.
rem   UNPACK.cmd                      into %USERPROFILE%\PlantAI
rem   UNPACK.cmd D:\Tools             into D:\Tools\PlantAI
rem Run it again with a newer PlantAI-app.zip to update: your circuits and settings stay.
cd /d "%~dp0"
set "SYS=%SystemRoot%\System32"
set "BASE=%~1"
if not defined BASE set "BASE=%USERPROFILE%"
set "DEST=%BASE%\PlantAI"
set "BLOB=%DEST%\models\ollama\blobs\sha256-@SHA@"
echo.
echo PlantAI work package
echo   from %CD%
echo   to   %DEST%
echo.

if not exist "PlantAI-app.zip" goto :missing_app
if not exist "%BASE%" mkdir "%BASE%" || goto :failed

echo [1/4] The app, its Python and the demo data
"%SYS%\tar.exe" -xf "PlantAI-app.zip" -C "%BASE%" || goto :failed

echo [2/4] The model server (portable Ollama, with the NVIDIA libraries)
if exist "%DEST%\runtime\ollama\ollama.exe" (
  echo       already there
) else (
  if not exist "ollama-windows-amd64.zip" set "LACK=ollama-windows-amd64.zip" & goto :missing
  if not exist "%DEST%\runtime\ollama.partial" mkdir "%DEST%\runtime\ollama.partial"
  "%SYS%\tar.exe" -xf "ollama-windows-amd64.zip" -C "%DEST%\runtime\ollama.partial" || goto :failed
  ren "%DEST%\runtime\ollama.partial" ollama || goto :failed
)

echo [3/4] The AI model (5 GB, takes a minute or two)
if exist "%BLOB%" (
  echo       already there
  goto :check
)
for %%P in (@PARTS@) do if not exist "%%P" set "LACK=%%P" & goto :missing
copy /b @JOIN@ "%BLOB%.partial" >nul || goto :failed
echo       checking that nothing was damaged in the download ...
set "SUM="
for /f "skip=1 tokens=* delims=" %%H in ('%SYS%\certutil.exe -hashfile "%BLOB%.partial" SHA256') do if not defined SUM set "SUM=%%H"
set "SUM=%SUM: =%"
if /i not "%SUM%"=="@SHA@" (
  del "%BLOB%.partial"
  echo.
  echo The model is damaged: one of the PlantAI-model parts did not download completely.
  echo Each part except the last must be exactly @PARTBYTES@ bytes. Download the wrong one again, then run this again.
  goto :end
)
ren "%BLOB%.partial" "sha256-@SHA@" || goto :failed

:check
echo [4/4] Check: start the model and ask it one question
"%DEST%\runtime\python\python.exe" "%DEST%\setup\check_package.py"
if errorlevel 1 goto :end
echo.
echo Ready. Start PlantChat with:
echo   %DEST%\Start PlantChat.cmd
echo You can delete the downloaded files now.
goto :end

:missing_app
set "LACK=PlantAI-app.zip"
:missing
echo.
echo %LACK% is not in this folder. Download every file of the release into one folder, then run this again.
goto :end
:failed
echo.
echo That step failed (see the message above). Common causes: not enough disk space (about 16 GB while unpacking),
echo or company rules that block programs in your user folder. In that case try another folder, for example:
echo   UNPACK.cmd D:\Tools
:end
echo.
pause
