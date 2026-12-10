#!/bin/bash
# 10 Dec 2026: re-render Tasks 1-2 and Leo slow videos (fixed look-source label and results file name), after pv_1210.sh.
cd "$(dirname "$0")"
until grep -q PV_1210_DONE pv_1210.log; do sleep 20; done
[ -f out/pv1210/DECIDE_results.json ] && mv out/pv1210/DECIDE_results.json out/pv1210/task3_slow_focus_results.json
export OCR_ALGO=HEURISTIC PV_EXTRA="--focus 2 --procs 6" PV_TAG="_focus"
for job in "tasks 6" "leo 6"; do
  set -- $job
  echo "== $(date +%T) $1 x$2"
  PYTHONPATH=../pylib timeout 3600 ~/trse_venv/bin/python process_video_1210.py $1 $2 2>&1 | grep -a "^\[\|PV_DONE\|Traceback\|Error" | tail -30
done
echo "PV2_1210_DONE $(date +%T)"
