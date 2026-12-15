@echo off
rem Usage: 4_DETECT_ONLY.bat photo.jpg   -> step 1 only, output\detections.json + detections.jpg
cd /d "%~dp0"
if not exist output mkdir output
venv\Scripts\python detect.py %1 output\detections.json --obb --draw output\detections.jpg
pause
