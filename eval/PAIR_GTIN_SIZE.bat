@echo off
rem Pair every GS1 barcode on Leo's Drive product photos with the size printed on the same box (16 Dec 2026).
rem See RUN_DESKTOP.md. Needs: kit\1_SETUP.bat done (KIT READY) and the test data unzipped into eval\data.
rem Out: eval\gtin_pair_out\ (pairs.csv, gtin_draft.csv with verified=0, check_catalog.csv, crops\).
rem The crops are hospital data: keep eval\gtin_pair_out private (team Drive); Git ignores it.

setlocal
set EVAL=%~dp0
for %%I in ("%EVAL%..") do set REPO=%%~fI
set PY=%REPO%\kit\venv\Scripts\python.exe
set P=%EVAL%data\results\drive_photos_20261029\src_photos

if exist "%PY%" goto have_py
echo WRONG  no kit venv at %PY% - run kit\1_SETUP.bat first.
goto end
:have_py
if exist "%P%\main" goto have_photos
echo WRONG  no photos at %P%\main - unzip eval_data_20261216.zip into %EVAL% first.
goto end
:have_photos
"%PY%" "%EVAL%pair_gtin_size.py" --repo "%REPO%" --photos "%P%\main" "%P%\dup" --out "%EVAL%gtin_pair_out"
echo.
echo DONE. Send the folder %EVAL%gtin_pair_out to Claude through the team Drive.
:end
if not defined NOPAUSE pause
endlocal
