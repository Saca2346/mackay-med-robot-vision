#!/bin/bash
# 13 Dec 2026: rescue read v2, band rule + one-glyph rule + two along variants must agree (_across: wide across tokens away from the band's ends, or >= 0.85 of the
# band width; along sizes when the bands read none). (1) identity check vs the boxes' true identity, Task 3 + 3 webcam
# sets, v1 vs v2 (rescue_eval4.py, 8 parts, 3 OCR threads each); (2) the reader on every scored set, every green
# counted; (3) defaults + v2 + late as they run; (4) clean GPU timing when the card has room and the load is low.
cd "$(dirname "$0")"
export OCR_ALGO=HEURISTIC
cd ../code
for i in 0 1 2 3 4 5 6 7; do EVAL_THREADS=3 OMP_NUM_THREADS=3 PYTHONPATH=../pylib ~/trse_venv/bin/python ../tasks/rescue_eval4.py ../tasks/tc_text_t3.json ../tasks/out/rv6_$i.json ../tasks $i 8 > ../tasks/rv6_$i.log 2>&1 < /dev/null & done
cd ../tasks
FINAL=$(python3 -c "from final_1208 import FINAL_FLAGS; print(FINAL_FLAGS)")
CPU="--procs 24 --proc-device cpu --proc-threads 1 --refine-device cpu"
ALL="--stop-at-pick 0 --focus -1 --expand 0"
S="../livesets/box20_multi ../livesets/box12_multi ../livesets/box10close_multi"
m() { T=$1; shift; echo "== $(date +%T) $T load=$(cut -d' ' -f1 /proc/loadavg)"; PYTHONPATH=../pylib timeout 7200 ~/trse_venv/bin/python measure_1208.py $T -- "$@" 2>&1 | tail -1 | cut -c1-90; echo "engine_errors $(grep -ac OCR_ENGINE_ERROR chain_last_$T.log)"; }
m v5_t3 task3 $FINAL $CPU $ALL --rescue 2 --claude-slots 1
m v5_score score t1_drive t1_orig t2_drive $FINAL $CPU $ALL --rescue 2
m v5_live live $S $FINAL $CPU $ALL --rescue 2
m v5d_t3 task3 $FINAL $CPU --rescue 2 --rescue-late 1 --claude-slots 1
echo "RESCUE5_CPU_DONE $(date +%T)"
wait
echo "RV6_EVAL_DONE $(date +%T) $(grep -ah ^DONE rv6_*.log | wc -l) parts"
for k in $(seq 1 4320); do
  used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1); free=$((24564 - used))
  load=$(cut -d" " -f1 /proc/loadavg | cut -d. -f1)
  [ $free -ge 7500 ] && [ $load -lt 48 ] && break
  sleep 60
done
echo "TIMING_START $(date +%T) free=${free}MiB load=$(cut -d' ' -f1-3 /proc/loadavg)"
m tm5_t3 task3 $FINAL --rescue 2 --rescue-late 1 --claude-slots 1
m tm5def_t3 task3 $FINAL --claude-slots 1
m tm5_time time t1_drive t1_orig t2_drive --runs 5 $FINAL --rescue 2 --rescue-late 1
m tm5nl_t3 task3 $FINAL --rescue 2 --claude-slots 1
echo "RESCUE5_ALL_DONE $(date +%T)"
