#!/bin/bash
# 8 Dec 2026: (1) FAST_LINES=1 (PR #3 recogniser-only size-label reads) and (2) the official PaddlePaddle PP-OCRv6
# tiny / small / medium (OCR_VARIANT p6t / p6s / p6m) against the production engine (v6s = RapidOCR's PP-OCRv6 small),
# all with the 8 Dec final flags (final_1208.sh: job 103 + --look 1 + 12 OCR processes), measured (measure_1208.py).
cd "$(dirname "$0")"
export OCR_ALGO=HEURISTIC
FINAL="--imgsz 544x960 --workers 27 --cls-cpu 1 --proc-threads 1 --order skim --snap 1 --refine 1 --refine-device cuda --draw-imgsz 1280 --variants 1 --lazy 1 --ordered-prefetch 1 --priority 1 --refine-webcam 0 --webcam-ends 1 --views B:1280:0+B:544x960:0 --alt-views 1 --alt-lazy 1 --skim-name 1 --split-sizes 1 --spine-size 1 --par-variants 1 --pick-crops 1 --look 1 --procs 12"
m() { T=$1; shift; echo "== $(date +%T) $T OCR_VARIANT=${OCR_VARIANT:-v6s} FAST_LINES=${FAST_LINES:-0}"; PYTHONPATH=../pylib timeout 2400 ~/trse_venv/bin/python measure_1208.py $T -- "$@" 2>&1 | tail -1 | cut -c1-80; echo "engine_errors $(grep -ac OCR_ENGINE_ERROR chain_last_$T.log) fast_errors $(grep -ac OCR_FAST_ERROR chain_last_$T.log)"; }
both() { m ${1}_time time t1_drive t1_orig t2_drive --runs 5 $FINAL; m ${1}_t3 task3 $FINAL --claude-slots 1; }
echo "start $(date +%T) gpu $(nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader)"
unset OCR_VARIANT FAST_LINES
both oab_base
export FAST_LINES=1; both oab_fast; unset FAST_LINES
for v in p6s p6t p6m; do export OCR_VARIANT=$v; both oab_$v; done
unset OCR_VARIANT
echo "OCR_AB_1208_DONE $(date +%T)"
