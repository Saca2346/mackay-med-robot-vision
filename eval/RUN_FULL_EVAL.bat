@echo off
rem Full evaluation of the reader on every scored image set (16 Dec 2026), Windows desktop with an NVIDIA GPU.
rem See RUN_DESKTOP.md. Needs: kit\1_SETUP.bat done (KIT READY) and the test data unzipped into eval\data
rem (eval_data_20261216.zip from the team Drive: hospital data, never in Git).
rem Runs: A) every box counted (confusion matrix): Tasks 1-2 photos, Task 3 shelf (41 requests), 3 webcam sets
rem       B) Leo's 39 Drive photos (one request per photo from the file name)
rem       C) timing with the normal defaults (stop at the first PICK): Tasks 1-2 (5 runs each), Task 3 (41 requests)
rem Results: aipc\tasks\out\eval1216_* (ignored by Git). results\ in the repository is a link to eval\data\results.

setlocal
set EVAL=%~dp0
for %%I in ("%EVAL%..") do set REPO=%%~fI
set DATA=%EVAL%data
set PY=%REPO%\kit\venv\Scripts\python.exe
set T=%REPO%\aipc\tasks
set LS=%DATA%\results\aipc_20261104\final_1108\livesets

if exist "%PY%" goto have_py
echo WRONG  no kit venv at %PY% - run kit\1_SETUP.bat first.
goto end
:have_py
if exist "%DATA%\results" goto have_data
echo WRONG  no test data at %DATA%\results - unzip eval_data_20261216.zip into %EVAL% first.
goto end
:have_data
if exist "%REPO%\results" goto have_link
mklink /J "%REPO%\results" "%DATA%\results"
:have_link

"%PY%" -c "import sys; sys.path.insert(0, r'%T%'); import final_1208 as f; print(f.FINAL_FLAGS)" > "%TEMP%\final_flags.txt"
set /p FLAGS=<"%TEMP%\final_flags.txt"
set ALL=--stop-at-pick 0 --focus -1 --expand 0
echo repository: %REPO%
echo FLAGS = %FLAGS%
echo.

echo [A1] Tasks 1-2 photos, every box counted
"%PY%" "%T%\aipc_tasks.py" score t1_orig t1_drive t2_drive %FLAGS% %ALL% --tag eval1216_score
echo [A2] Task 3 shelf, 41 requests, every box counted
"%PY%" "%T%\aipc_tasks.py" task3 %FLAGS% %ALL% --tag eval1216_t3all
echo [A3] 3 webcam sets, every box counted
"%PY%" "%T%\aipc_tasks.py" live "%LS%\box20_multi" "%LS%\box12_multi" "%LS%\box10close_multi" %FLAGS% %ALL% --tag eval1216_live
echo [B] Leo's 39 Drive photos
"%PY%" "%T%\aipc_tasks.py" drive %FLAGS% --tag eval1216_drive
echo [C1] Timing, Tasks 1-2 (defaults, 5 runs each)
"%PY%" "%T%\aipc_tasks.py" time t1_orig t1_drive t2_drive %FLAGS% --tag eval1216_time
echo [C2] Timing, Task 3 (defaults)
"%PY%" "%T%\aipc_tasks.py" task3 %FLAGS% --tag eval1216_t3time

echo.
echo DONE. Send the folders %T%\out\eval1216_* (team Drive: they hold hospital photo names, not photos).
:end
if not defined NOPAUSE pause
endlocal
