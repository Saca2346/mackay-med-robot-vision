@echo off
rem Mackay vision kit: one-time setup on Windows (venv in kit\venv, the AI PC package versions, then a check)
cd /d "%~dp0"
set "HERE=%~dp0"
if not "%HERE:~60,1%"=="" goto longpath
:pathok
set PY=
py -3.12 --version >nul 2>nul && set "PY=py -3.12"
if not defined PY ( py -3 --version >nul 2>nul && set "PY=py -3" )
if not defined PY ( python --version >nul 2>nul && set "PY=python" )
if not defined PY goto nopython
echo Using: %PY%
if not exist venv\Scripts\python.exe %PY% -m venv venv
venv\Scripts\python -m pip install --upgrade pip
venv\Scripts\python gpu_ok.py
if errorlevel 1 goto cpu
echo Installing the GPU versions, as on the AI PC, about 4 GB with the CUDA 12 DLLs for the OCR
rem torchvision from the same CUDA index: else ultralytics pulls the CPU build from PyPI and NMS fails on CUDA
venv\Scripts\pip install torch==2.14.0 torchvision==0.29.0 --index-url https://download.pytorch.org/whl/cu130
if errorlevel 1 goto pipfail
venv\Scripts\pip install -r requirements_gpu.txt
if errorlevel 1 goto anygpu
goto check
:cpu
echo Installing the CPU versions
venv\Scripts\pip install -r requirements.txt
if errorlevel 1 goto any
goto check
:anygpu
echo An exact GPU version was not available for this Python: installing the newest compatible GPU versions
venv\Scripts\pip install -r requirements_gpu_any.txt
if errorlevel 1 goto pipfail
goto check
:any
echo An exact version was not available for this Python: installing the newest compatible versions
venv\Scripts\pip install -r requirements_any.txt
if errorlevel 1 goto pipfail
:check
venv\Scripts\python check_kit.py
pause
exit /b
:longpath
echo WARNING: this folder path is long: %HERE%
echo Windows allows 260 characters per file path and PyTorch installs files with very long names.
echo Best: clone the repo to a short path such as C:\mackay, or enable Windows Long Paths first.
echo Press a key to continue here anyway, or close this window.
pause
goto pathok
:nopython
echo Python not found. Install Python 3.12 - the AI PC version - from https://www.python.org/downloads/ and tick "Add python.exe to PATH".
pause
exit /b 1
:pipfail
echo.
echo PIP INSTALL FAILED - read the messages above. If they say "The filename or extension is too long" - WinError 206 -
echo the folder path is too long for Windows: clone the repo to a short path such as C:\mackay,
echo delete the venv folder there and run 1_SETUP.bat again, or enable Windows Long Paths first.
venv\Scripts\python check_kit.py
pause
exit /b 1
