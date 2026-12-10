#!/bin/bash
# 9 Dec 2026: --top-k 6 (read the skim's first 6 boxes, then the rest) and --second-reader p6m (PP-OCRv6 medium on the
# boxes left with one source when nothing is verified) against the 8 Dec final flags (12 OCR processes + --look 1).
cd "$(dirname "$0")"
export OCR_ALGO=HEURISTIC
FINAL="--imgsz 544x960 --workers 27 --cls-cpu 1 --proc-threads 1 --order skim --snap 1 --refine 1 --refine-device cuda --draw-imgsz 1280 --variants 1 --lazy 1 --ordered-prefetch 1 --priority 1 --refine-webcam 0 --webcam-ends 1 --views B:1280:0+B:544x960:0 --alt-views 1 --alt-lazy 1 --skim-name 1 --split-sizes 1 --spine-size 1 --par-variants 1 --pick-crops 1 --look 1 --procs 12"
m() { T=$1; shift; echo "== $(date +%T) $T"; PYTHONPATH=../pylib timeout 3600 ~/trse_venv/bin/python measure_1208.py $T -- "$@" 2>&1 | tail -1 | cut -c1-60; echo "engine_errors $(grep -ac OCR_ENGINE_ERROR chain_last_$T.log) $(grep -a Traceback -A3 chain_last_$T.log | tail -2)"; }
for c in base:"" topk:"--top-k 6" topk2:"--top-k 6 --second-reader p6m"; do
  n=${c%%:*}; x=${c#*:}
  m tk_${n}_time time t1_drive t1_orig t2_drive --runs 5 $FINAL $x
  m tk_${n}_t3 task3 $FINAL --claude-slots 1 $x
  m tk_${n}_drive drive $FINAL --drive-outlines 1 $x
done
echo "TOPK_1209_DONE $(date +%T)"
