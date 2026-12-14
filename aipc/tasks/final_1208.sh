#!/bin/bash
# The final runs of the AI PC reader from 8 Dec 2026 (owner): job 103 of 10 Nov + --look 1 + 12 OCR processes (the same
# string as final_1208.py; 13 Dec: + the owner's defaults, 6 OCR processes). Each run is measured (measure_1208.py: CPU, RAM, GPU every 0.5 s).
#   bash final_1208.sh [TAG_PREFIX] [REPEATS] [MODES]     MODES: any of "time task3 live drive" (default "time task3")
cd "$(dirname "$0")"
PFX=${1:-f12}; N=${2:-1}; MODES=${3:-"time task3"}
export OCR_ALGO=HEURISTIC
FINAL="--imgsz 544x960 --workers 27 --cls-cpu 1 --proc-threads 1 --order skim --snap 1 --refine 1 --refine-device cuda --draw-imgsz 1280 --variants 1 --lazy 1 --ordered-prefetch 1 --priority 1 --refine-webcam 0 --webcam-ends 1 --views B:1280:0+B:544x960:0 --alt-views 1 --alt-lazy 1 --skim-name 1 --split-sizes 1 --spine-size 1 --par-variants 1 --pick-crops 1 --look 1 --procs 6 --top-k 6 --ref-order 1 --text-identity 1 --rescue 2 --rescue-late 1 --focus 2 --expand 1 --stop-at-pick 1 --shared-reader 1 --ref-name 1"
S="../livesets/box20_multi ../livesets/box12_multi ../livesets/box10close_multi"
m() { T=$1; shift; echo "== $(date +%T) $T"; PYTHONPATH=../pylib timeout 3600 ~/trse_venv/bin/python measure_1208.py $T -- "$@" 2>&1 | tail -1 | cut -c1-100; echo "engine_errors $(grep -ac OCR_ENGINE_ERROR chain_last_$T.log)"; }
echo "start $(date +%T) gpu $(nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader) load $(cut -d' ' -f1-3 /proc/loadavg)"
for r in $(seq 1 $N); do
  for mode in $MODES; do
    case $mode in
      time)  m ${PFX}_time_r$r time t1_drive t1_orig t2_drive --runs 5 $FINAL ;;
      task3) m ${PFX}_t3_r$r task3 $FINAL --claude-slots 1 ;;
      live)  m ${PFX}_live_r$r live $S $FINAL ;;
      drive) m ${PFX}_drive_r$r drive $FINAL --drive-outlines 1 ;;
    esac
  done
done
echo "FINAL_1208_DONE $(date +%T)"
