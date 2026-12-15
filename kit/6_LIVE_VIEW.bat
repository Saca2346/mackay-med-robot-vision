@echo off
rem Mackay vision kit: the reader on photos in a window (live, the green PICK, then a slow replay) beside the resources
rem   6_LIVE_VIEW.bat                      the example photos of Tasks 1-3
rem   6_LIVE_VIEW.bat --drive FOLDER       a folder of product photos (main__*.jpg), the request found from the file name
rem   6_LIVE_VIEW.bat PHOTO "REQUEST"      one photo (add --webcam for a shelf webcam still)
cd /d "%~dp0"
if not exist venv\Scripts\python.exe goto nosetup
venv\Scripts\python live_view.py %*
exit /b
:nosetup
echo Run 1_SETUP.bat first.
pause
exit /b 1
