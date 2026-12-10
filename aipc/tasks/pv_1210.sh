#!/bin/bash
# 10 Dec 2026: slow-motion evidence videos with the focus reader (--focus 2, 6 OCR processes).
cd "$(dirname "$0")"
export OCR_ALGO=HEURISTIC PV_EXTRA="--focus 2 --procs 6" PV_TAG="_focus"
for job in "tasks 6" "leo 6" "task3 4"; do
  set -- $job
  echo "== $(date +%T) $1 x$2"
  PYTHONPATH=../pylib timeout 3600 ~/trse_venv/bin/python process_video_1210.py $1 $2 2>&1 | grep -a "^\[\|PV_DONE\|Traceback\|Error" | tail -60
done
echo "PV_1210_DONE $(date +%T)"
