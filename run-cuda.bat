@echo off
setlocal
cd /d "%~dp0"
set "PYTHON_EXE=python"
if not defined VIRTUAL_ENV if exist "venv\Scripts\python.exe" set "PYTHON_EXE=venv\Scripts\python.exe"
"%PYTHON_EXE%" run.py --execution-provider cuda %*
