@echo off
rem LYNCEUS setup for Windows: virtual environment, pinned packages, datasets, the llama.cpp
rem model server and the model file, then the setup check. Options pass through to
rem "python -m lynceus setup", for example:  setup.bat --no-model
setlocal
cd /d "%~dp0"
where py >nul 2>nul
if errorlevel 1 (
  echo Python is not installed. Install it with:  winget install -e --id Python.Python.3.12
  exit /b 1
)
if not exist .venv\Scripts\python.exe (
  py -3.12 -m venv .venv 2>nul || py -3 -m venv .venv
)
if not exist .venv\Scripts\python.exe (
  echo Could not create the virtual environment in .venv
  exit /b 1
)
.venv\Scripts\python -c "import sys; sys.exit(0 if sys.version_info >= (3, 12) else 1)"
if errorlevel 1 (
  echo LYNCEUS needs Python 3.12 or newer. Install it with:  winget install -e --id Python.Python.3.12
  echo then delete the .venv folder and run setup.bat again.
  exit /b 1
)
.venv\Scripts\python -m pip install --upgrade pip
.venv\Scripts\python -m pip install -r requirements.lock
if errorlevel 1 exit /b 1
.venv\Scripts\python -m pip install --no-deps -e .
if errorlevel 1 exit /b 1
.venv\Scripts\python -m lynceus setup %*
