#!/bin/bash
# 10 Dec 2026 (owner): search only for the requested box. A/B on the same load: final defaults + --stop-at-pick 1 (base),
# + --focus 2 (read only the boxes the skim points at + 2 others), and focus with 6 OCR processes. Measured (measure_1208.py).
cd "$(dirname "$0")"
export OCR_ALGO=HEURISTIC
FINAL=$(python3 -c "from final_1208 import FINAL_FLAGS; print(FINAL_FLAGS)")
m() { T=$1; shift; echo "== $(date +%T) $T"; PYTHONPATH=../pylib timeout 3600 ~/trse_venv/bin/python measure_1208.py $T -- "$@" 2>&1 | tail -1 | cut -c1-100; echo "engine_errors $(grep -ac OCR_ENGINE_ERROR chain_last_$T.log)"; }
echo "start $(date +%T) gpu $(nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader) load $(cut -d' ' -f1-3 /proc/loadavg)"
for cfg in "base:--stop-at-pick 1" "focus2:--stop-at-pick 1 --focus 2" "focus2p6:--stop-at-pick 1 --focus 2 --procs 6"; do
  tag=${cfg%%:*}; extra=${cfg#*:}
  m fc_${tag}_time time t1_drive t1_orig t2_drive --runs 5 $FINAL $extra
  m fc_${tag}_t3 task3 $FINAL $extra --claude-slots 1
  m fc_${tag}_drive drive $FINAL $extra --drive-outlines 1
done
echo "FOCUS_1210_DONE $(date +%T)"
