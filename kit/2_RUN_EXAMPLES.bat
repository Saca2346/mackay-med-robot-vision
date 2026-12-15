@echo off
rem The 6 task photos through the whole architecture -> kit\output\<photo>_<time>\
cd /d "%~dp0"
if not exist venv\Scripts\python.exe goto nosetup
if not exist example_photos\task1_mentor_photo.jpg goto nophotos
set E=example_photos
venv\Scripts\python run.py %E%\task1_drive_SeQuentPleaseNEO.jpg "Braun, DCB, 2.75mm, 30mm"
venv\Scripts\python run.py %E%\task1_mentor_photo.jpg "Braun, DCB, 2.75mm, 30mm"
venv\Scripts\python run.py %E%\task2_drive_Chroma.jpg "Chroma, 2.75 , 33"
venv\Scripts\python run.py %E%\task3_shelf_K04.png "essential pro 3 x 40" --webcam
venv\Scripts\python run.py %E%\task3_shelf_K10.png "angiolite 4 x 19" --webcam
venv\Scripts\python run.py %E%\task3_shelf_K10.png "angiolite 4 x 29" --webcam
echo.
echo Done. One folder per run in kit\output
pause
exit /b
:nosetup
echo Run 1_SETUP.bat first.
pause
exit /b 1
:nophotos
echo The example photos are not in Git: unzip the team's Drive package into the repo folder (kit\README.md).
pause
exit /b 1
