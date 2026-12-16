@echo off
rem Location mode + verify one box, compared with the current reader (16 Dec 2026). See RUN_DESKTOP.md, step 8.
rem Needs: kit\1_SETUP.bat done (KIT READY) and the test data unzipped into eval\data (team Drive, never in Git).
rem Out: eval\slot_out\ (slot_mode.json, summary.md). Task 3 (41 requests) + 3 webcam sets (40 requests).

setlocal
set EVAL=%~dp0
for %%I in ("%EVAL%..") do set REPO=%%~fI
set PY=%REPO%\kit\venv\Scripts\python.exe
set DATA=%EVAL%data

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
"%PY%" "%EVAL%slot_mode.py" --repo "%REPO%" --livesets "%DATA%\results\aipc_20261104\final_1108\livesets" --out "%EVAL%slot_out"
echo.
echo DONE. Send the folder %EVAL%slot_out to Claude through the team Drive.
:end
if not defined NOPAUSE pause
endlocal
