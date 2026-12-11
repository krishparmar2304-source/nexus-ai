@echo off
rem NEXUS AI: double-click to install (first time only) and start.
rem Every path is relative to this file, so the folder can be anywhere short.
setlocal
title NEXUS AI
cd /d "%~dp0" || goto :bad_folder
if not exist app.py goto :bad_folder
set "PY=.venv\Scripts\python.exe"

rem --- 1. Virtual environment. Rebuild it if it no longer runs.
if not exist "%PY%" goto :create
"%PY%" -c "import sys" >nul 2>&1
if %errorlevel%==0 goto :packages
echo The virtual environment is broken, so it will be rebuilt.
rmdir /s /q .venv
if exist .venv goto :locked

:create
set "BASE="
py -3 -c "import sys; sys.exit(sys.version_info < (3, 11))" >nul 2>&1
if %errorlevel%==0 set "BASE=py -3"
if defined BASE goto :make
python -c "import sys; sys.exit(sys.version_info < (3, 11))" >nul 2>&1
if %errorlevel%==0 set "BASE=python"
if not defined BASE goto :no_python
:make
echo Creating the virtual environment...
%BASE% -m venv .venv
if not %errorlevel%==0 goto :install_failed

rem --- 2. Packages. Install when requirements.txt has changed since last time.
:packages
fc /b requirements.txt .venv\installed.txt >nul 2>&1
if %errorlevel%==0 goto :run
echo Installing packages. This takes a few minutes the first time...
"%PY%" -m pip install --disable-pip-version-check -r requirements.txt
if not %errorlevel%==0 goto :install_failed
echo Checking the installation...
"%PY%" -c "import streamlit, sqlalchemy, pandas, sklearn, xgboost, plotly, holidays, dotenv"
if not %errorlevel%==0 goto :import_failed
copy /y requirements.txt .venv\installed.txt >nul

rem --- 3. Start, reachable from this computer only (the app has no login).
rem     The first start also loads sample data and trains the models.
:run
echo.
echo Starting NEXUS AI. Your browser opens in a moment.
echo Keep this window open while you use it. Press Ctrl+C to stop.
echo.
"%PY%" -m streamlit run app.py --server.address localhost %*
if not %errorlevel%==0 goto :crashed
exit /b 0

:bad_folder
echo ERROR: app.py was not found. Keep start.bat inside the nexus-ai folder.
goto :stop
:no_python
echo ERROR: Python 3.11 or newer was not found.
echo Install it from https://www.python.org/downloads/ and tick "Add python.exe to PATH".
goto :stop
:locked
echo ERROR: The .venv folder is in use. Close NEXUS AI and VS Code, then try again.
goto :stop
:install_failed
echo.
echo ERROR: Setup did not finish. Check your internet connection and the message above,
echo then run start.bat again. It continues where it stopped.
goto :stop
:import_failed
echo.
echo ERROR: The packages are installed but will not load. If the message above says the
echo filename is too long, move this folder to a short path such as C:\projects\nexus-ai.
goto :stop
:crashed
echo.
echo NEXUS AI stopped with an error. The message above says why.
:stop
echo.
pause
exit /b 1
