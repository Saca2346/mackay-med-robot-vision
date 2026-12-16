@echo off
rem One click for the desktop tests (16 Dec 2026). See RUN_DESKTOP.md.
rem Order: the short ones first, the long full evaluation, then the report per catalogue product.
rem   1. eval\PAIR_GTIN_SIZE.bat  GTIN barcode -> size on the same box     -> eval\gtin_pair_out\
rem   2. eval\RUN_SLOT_MODE.bat   location mode vs the current reader      -> eval\slot_out\
rem   3. eval\RUN_FULL_EVAL.bat   accuracy + time on every scored image set -> aipc\tasks\out\eval1216_*
rem   4. eval\catalog_report.py   results per catalogue product and GTIN   -> eval\catalog_report.md / .csv
rem A log of everything printed goes to eval\run_all_log.txt.

setlocal
set NOPAUSE=1
set EVAL=%~dp0
for %%I in ("%EVAL%..") do set REPO=%%~fI
echo Start %DATE% %TIME% > "%EVAL%run_all_log.txt"
echo [1/4] GTIN pairing
call "%EVAL%PAIR_GTIN_SIZE.bat" >> "%EVAL%run_all_log.txt" 2>&1
echo [2/4] Location mode vs current reader
call "%EVAL%RUN_SLOT_MODE.bat" >> "%EVAL%run_all_log.txt" 2>&1
echo [3/4] Full evaluation (long)
call "%EVAL%RUN_FULL_EVAL.bat" >> "%EVAL%run_all_log.txt" 2>&1
echo [4/4] Report per catalogue product and GTIN
"%REPO%\kit\venv\Scripts\python.exe" "%EVAL%catalog_report.py" >> "%EVAL%run_all_log.txt" 2>&1
echo End %DATE% %TIME% >> "%EVAL%run_all_log.txt"
echo.
echo DONE. Read eval\catalog_report.md. Send to Claude (team Drive): eval\gtin_pair_out, eval\slot_out,
echo aipc\tasks\out\eval1216_*, eval\catalog_report.md, eval\catalog_report.csv, eval\run_all_log.txt
pause
endlocal
