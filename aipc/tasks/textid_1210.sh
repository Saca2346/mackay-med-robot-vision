#!/bin/bash
# 10 Dec 2026, owner's rule (product + size text, unique on the shelf): A/B on the scored sets (every green counted):
# score t1_drive t1_orig t2_drive, task3 (41 requests), live (3 recorded sets). base = final defaults; tid = + --text-identity 1.
cd "$(dirname "$0")"
export OCR_ALGO=HEURISTIC
FINAL=$(python3 -c "from final_1208 import FINAL_FLAGS; print(FINAL_FLAGS)")
S="../livesets/box20_multi ../livesets/box12_multi ../livesets/box10close_multi"
m() { T=$1; shift; echo "== $(date +%T) $T"; PYTHONPATH=../pylib timeout 3600 ~/trse_venv/bin/python measure_1208.py $T -- "$@" 2>&1 | tail -1 | cut -c1-90; echo "engine_errors $(grep -ac OCR_ENGINE_ERROR chain_last_$T.log)"; }
for cfg in "tb:" "tt:--text-identity 1"; do
  tag=${cfg%%:*}; extra=${cfg#*:}
  m ${tag}_score score t1_drive t1_orig t2_drive $FINAL $extra
  m ${tag}_t3 task3 $FINAL $extra --claude-slots 1
  m ${tag}_live live $S $FINAL $extra
done
echo "TEXTID_1210_DONE $(date +%T)"
