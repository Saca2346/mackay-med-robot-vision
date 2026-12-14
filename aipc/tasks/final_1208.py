"""The final flags of the AI PC reader (owner): job 103 of 10 Nov + --look 1 + 12 OCR processes (8 Dec)
+ --top-k 6 --ref-order 1 (9 Dec: Leo's Drive photos 3 -> 7 of 9 PICKs under 2 s, decisions identical; topk_1209.sh).
Optional, not default: --second-reader p6m (Task 3 11 -> 13 right boxes, 0 wrong, but those two at 7-11 s).

12 processes keep every time target with about 45 % less GPU memory and 42 % less RAM than 24 / 20 (8 Dec, procs_1208.sh;
decisions identical). One source for the Python tools (live_window_1208.py, look_check_1208.py, the kit's run.py);
final_1208.sh holds the same string for the shell runs.

13 Dec 2026 (owner's written decision, Saca): the defaults are now the trimmed set-up of 10 Dec plus the text rule and the
rescue read: --text-identity 1 --rescue 1 --focus 2 --expand 1 --stop-at-pick 1, and 6 OCR processes (focus + 6 processes:
about 6 GiB of the shared GPU instead of 11-20). FLAGS_1209 keeps the string of 8-9 Dec to reproduce earlier runs.
--shared-reader 1 (13 Dec): one OCR engine object in the main process instead of one per thread (never run with
OCR processes): main process 5.6 -> 2.9 GB, same decisions (Task 3 41 / 41, Tasks 1-2).
--ref-name 1 (13 Dec, owner's decision after the test): the text rule may take the product name from a REF read on the box
(printed size + REF of the requested product and size + requested date, unique on the shelf). Task 3 with these defaults
16 -> 17 / 20 (K18), 0 wrong, 0 absent green (dfr_t3 vs df_t3); all 2,274 pairs TP 86 -> 89 %, FP 0 (rn_*).
14 Dec (owner, option 1): --rescue 2 --rescue-late 1. Rescue read v2 (rescue_read.py): band sizes only from wide across
tokens, never one glyph; along sizes when the bands read none, agreed by 2+ along variants. Rescue evidence alone vs
the true identity of 1,040 boxes (Task 3 + 3 webcam sets): complete but WRONG identities 22 -> 5, wrong sizes 177 -> 6,
wrong box accepted for a real request 7 -> 0; complete and right 122 -> 457. Reader, every green counted: 89 -> 93 of
100, 0 wrong on 2,274 pairs. --rescue-late 1: rescue reads after the batch's normal reads (same reads, same rule).
Runs that count EVERY green box (confusion matrix) add --stop-at-pick 0 --focus -1 --expand 0; a free card may use --procs 12.
"""
FLAGS_1209 = ("--imgsz 544x960 --workers 27 --cls-cpu 1 --proc-threads 1 --order skim --snap 1 --refine 1 "
               "--refine-device cuda --draw-imgsz 1280 --variants 1 --lazy 1 --ordered-prefetch 1 --priority 1 "
               "--refine-webcam 0 --webcam-ends 1 --views B:1280:0+B:544x960:0 --alt-views 1 --alt-lazy 1 --skim-name 1 "
               "--split-sizes 1 --spine-size 1 --par-variants 1 --pick-crops 1 --look 1 --procs 12 --top-k 6 --ref-order 1")
FINAL_FLAGS = (FLAGS_1209.replace("--procs 12", "--procs 6")
               + " --text-identity 1 --rescue 2 --rescue-late 1 --focus 2 --expand 1 --stop-at-pick 1 --shared-reader 1"
               " --ref-name 1")
