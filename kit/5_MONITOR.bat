@echo off
rem The kit with a live resource monitor: CPU, RAM, GPU, GPU memory, power every 0.5 s next to the kit's output,
rem a summary per photo, a chart and a CSV in kit\output\live_<time>\
rem Usage: 5_MONITOR.bat                    the 6 example photos
rem        5_MONITOR.bat photo.jpg "request" [--webcam] [--procs 4]
cd /d "%~dp0"
if not exist venv\Scripts\python.exe goto nosetup
venv\Scripts\python monitor_run.py %*
exit /b
:nosetup
echo Run 1_SETUP.bat first.
pause
exit /b 1
