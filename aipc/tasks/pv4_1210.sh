#!/bin/bash
# 10 Dec 2026: re-render every 10 Dec video with fresh PICK crops (own key per video, crops folder cleared before saving):
# recommended set-up --focus 2 --text-identity 1, 6 OCR processes; plus the text-rule cases without focus.
cd "$(dirname "$0")"
export OCR_ALGO=HEURISTIC
rm -rf out/pv1210/crops
for job in "tasks 6" "leo 6" "task3 4"; do
  set -- $job
  echo "== $(date +%T) $1 x$2"
  PV_EXTRA="--focus 2 --text-identity 1 --procs 6" PV_TAG="_final" PYTHONPATH=../pylib timeout 3600 ~/trse_venv/bin/python process_video_1210.py $1 $2 2>&1 | grep -a "^\[\|PV_DONE\|Traceback\|Error" | tail -45
done
echo "== $(date +%T) textrule cases"
PV_EXTRA="--text-identity 1" PV_TAG="_textrule" PV_IDS="K11,K14,K20,K09,K13,N01" PYTHONPATH=../pylib timeout 3600 ~/trse_venv/bin/python process_video_1210.py task3 6 2>&1 | grep -a "^\[\|PV_DONE\|Traceback\|Error" | tail -10
echo "PV4_1210_DONE $(date +%T)"
