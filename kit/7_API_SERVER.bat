@echo off
rem Mackay vision kit: the reader as a local API for other programs (models load once, JSON over HTTP)
rem   7_API_SERVER.bat                     http://127.0.0.1:8765  (this PC only)
rem   7_API_SERVER.bat --host 0.0.0.0      also from other PCs on the network (no login: trusted network only)
rem   GET /health, POST /pick {"image_path": "...", "request": "angiolite 4 x 19", "webcam": false}
cd /d "%~dp0"
if not exist venv\Scripts\python.exe goto nosetup
venv\Scripts\python vision_api.py serve %*
pause
exit /b
:nosetup
echo Run 1_SETUP.bat first.
pause
exit /b 1
