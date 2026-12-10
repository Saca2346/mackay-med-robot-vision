"""The final flags of the AI PC reader (owner): job 103 of 10 Nov + --look 1 + 12 OCR processes (8 Dec)
+ --top-k 6 --ref-order 1 (9 Dec: Leo's Drive photos 3 -> 7 of 9 PICKs under 2 s, decisions identical; topk_1209.sh).
Optional, not default: --second-reader p6m (Task 3 11 -> 13 right boxes, 0 wrong, but those two at 7-11 s).

12 processes keep every time target with about 45 % less GPU memory and 42 % less RAM than 24 / 20 (8 Dec, procs_1208.sh;
decisions identical). One source for the Python tools (live_window_1208.py, look_check_1208.py, the kit's run.py);
final_1208.sh holds the same string for the shell runs.
"""
FINAL_FLAGS = ("--imgsz 544x960 --workers 27 --cls-cpu 1 --proc-threads 1 --order skim --snap 1 --refine 1 "
               "--refine-device cuda --draw-imgsz 1280 --variants 1 --lazy 1 --ordered-prefetch 1 --priority 1 "
               "--refine-webcam 0 --webcam-ends 1 --views B:1280:0+B:544x960:0 --alt-views 1 --alt-lazy 1 --skim-name 1 "
               "--split-sizes 1 --spine-size 1 --par-variants 1 --pick-crops 1 --look 1 --procs 12 --top-k 6 --ref-order 1")
