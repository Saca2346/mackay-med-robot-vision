@echo off
rem Usage: 3_RUN.bat photo.jpg "request" [--webcam] [--depth depth.npy --intrinsics fx,fy,cx,cy]
cd /d "%~dp0"
venv\Scripts\python run.py %*
pause
