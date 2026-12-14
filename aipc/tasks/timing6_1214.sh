#!/bin/bash
# 14 Dec 2026 (owner: option 1 = --rescue 2 --rescue-late 1 default; the team's kit used ~20 GB of GPU): clean GPU timing
# and GPU memory of the new defaults, and two memory cuts: OCR_WS=0 (cuDNN without max workspace) and 4 OCR processes.
cd "$(dirname "$0")"
export OCR_ALGO=HEURISTIC
FINAL=$(python3 -c "from final_1208 import FINAL_FLAGS; print(FINAL_FLAGS)")
m() { T=$1; shift; echo "== $(date +%T) $T load=$(cut -d' ' -f1 /proc/loadavg) gpu=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader)"; PYTHONPATH=../pylib timeout 3600 ~/trse_venv/bin/python measure_1208.py $T -- "$@" 2>&1 | tail -1 | cut -c1-90; echo "engine_errors $(grep -ac OCR_ENGINE_ERROR chain_last_$T.log)"; }
m tm6_t3 task3 $FINAL --claude-slots 1
m tm6_time time t1_drive t1_orig t2_drive --runs 5 $FINAL
OCR_WS=0 m tm6ws_t3 task3 $FINAL --claude-slots 1
m tm6p4_t3 task3 $FINAL --procs 4 --claude-slots 1
OCR_WS=0 m tm6wsp4_t3 task3 $FINAL --procs 4 --claude-slots 1
echo "TIMING6_DONE $(date +%T)"
