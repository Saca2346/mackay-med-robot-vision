# Handoff log (Claude Code, Codex, people)

Newest entry first. One entry per finished piece of work: date, who, what changed, how it was tested, what is open.

## 2026-12-14 (night) - Claude Code: extra rescue passes only for boxes the skim ties to the request

* Owner chose (14 Dec): keep the evening fixes, recover the speed. `late_round` asks the rescue read for its 2.0x scale and
  180-degree pass (`rescue_read.evidence(..., extra)`) only for a box whose skim saw the requested name, a requested
  number or the requested date; the others are read as before the fixes. Each box still gets one of the two rescue
  versions already checked against the true identity (0 wrong). `RESCUE_EXTRA_ALL=1` = every box (A/B).
* AI PC (`gate_1214.sh`): reader on every scored set 95 of 100, 0 wrong on 2,274 pairs (same as every box). Task 3, same
  window, twice, A (before the fixes) / B (every box) / C (gated): right 18 / 20 / 20, wrong 0 / 0 / 0; median
  1.41-1.60 / 1.66-1.75 / 1.63-1.64 s; max 3.5-4.1 / 5.3-5.7 / 4.7-5.5 s; under 2 s 11-12 of 18 / 11-12 of 20 / 12 of 20.
  K05 3.2-3.3 -> 0.8 s, K01 2.8-3.2 -> 2.1-2.2 s; K13 / K19 now picked at 3.0-4.3 s; K09 / K18 0.6-1.5 s slower.
  Tasks 1-2 (C): every PICK under 1.5 s.
* Kit setup on the owner's laptop (GeForce MX350, compute capability 6.1, 2 GB, Python 3.14): `1_SETUP.bat` took the
  GPU build whenever nvidia-smi worked; now `kit/gpu_ok.py` (7.5+ and 6 GB+) decides (clean branch).

## 2026-12-14 (evening) - Claude Code: reader fixes - date order, along 2.0x, 180-degree pass, quarter diameters

* Owner (14 Dec): go on with the reader fixes and report. `aipc_tasks.date_hit`: the skim (and the look's rescue words)
  matching the requested printed date puts that box first (order only; Task 3 K05 3.9 -> 0.9-1.1 s, K17 1.6-1.9 -> 1.0 s).
  `rescue_read`: along scale 2.0x added (K19 diameter now agreed by 2 variants); a second pass on the box turned 180 degrees
  when a size (bands) or the name + REF (along tiles) stayed unread; a diameter that is not a multiple of 0.25 mm is
  dropped (the 180-degree pass read Chroma's stacked 3.5 / 36 as 3.53). Switches for A/B timing: RESCUE_V3=0,
  DATE_ORDER=0 (default on).
* Checked on the AI PC (`final4_1214.sh`): identity check of 1,040 box reads: 0 wrong identities, 0 wrong sizes, 0 wrong
  boxes for real requests, complete and right 449 -> 568 (cut REFs read 10 -> 13; a REF alone never picks). Reader,
  every green counted: 93 -> 95 of 100, 0 wrong on 2,274 pairs (Task 3 20 / 20: K13, K19 found). A/B GPU timing on
  Task 3, same window, twice (`ab_1214.sh`): median 1.75-1.93 -> 2.04-2.13 s, max 4.7-5.7 -> 6.5-6.9 s (heavier rescue
  of other candidates delays later batches; K18 4.7-5.7 -> 6.5-6.9 s); K13 / K19 now picked at 4.0-4.9 s.
* Owner chose: keep the fixes and limit the extra passes to boxes whose skim matches the request (next entry).
* Tests: 712 passed.

## 2026-12-14 - Claude Code: rescue read v2 + late rescue as defaults, safety check of the rescue read, team kit in the repo

* Found while measuring v2 (13 Dec): the rescue read v1 (default of 13 Dec) misreads sizes. A band cuts text printed
  ALONG the spine into single glyphs ("5.50 mm" -> "5" "mm" -> diameter 5; the date "2028" -> length 8 or 20) and cuts
  numbers at its ends ("15..." -> "50"). Check against each box's TRUE identity (`rescue_eval4.py`, rescue evidence
  alone, no normal read, no shelf uniqueness; first still of each Task 3 case + each request of the 3 webcam sets,
  1,040 box reads): v1 22 complete but wrong identities, 177 wrong sizes, 7 wrong boxes accepted for real requests;
  v2 5 / 6 / 0, complete and right 122 -> 457. In the full reader runs both stayed at 0 wrong (the normal read and the
  uniqueness check stopped them), but v1 alone was not safe.
* `rescue_read.py` v2 (`--rescue 2`): band sizes only from wide ACROSS tokens (>= 0.75 as wide as tall, >= 0.44 of the
  band width, not touching its ends, or >= 0.85 of the width), never from one glyph; a size the bands read nothing for
  from the along tiles, only when 2+ of the 4 along variants read the same value and none another; "Pro4.00" split.
* Owner's decision 14 Dec (option 1): `--rescue 2 --rescue-late 1` are defaults (`final_1208.py` / `.sh`, kit; AGENTS.md
  rule 1). Reader on every scored set, every green counted (CPU OCR, `v5_*`): 93 of 100 (89 before), 0 wrong on 2,274
  pairs. Missed: Task 3 K13 and K19, Task 2 Drive Chroma 3.5 x 36, webcam box20 1, box10close 3.
* GPU timing, card idle, load < 11 (`timing6_1214.sh`): Task 3 18 / 20, 0 wrong, 0 absent green, PICK median 1.34 s,
  max 3.77 s, 12 of 18 under 2 s (over: K01 2.76, K05 2.52, K08 2.52, K09 2.30, K12 2.42, K18 3.77); Tasks 1-2 every
  PICK under 1.1 s. GPU peak 7.0 GB (Task 3) / 9.0 GB (Drive photos), RAM USS 8.8 GB. `--procs 4`: 5.2 GB GPU, 6.9 GB
  RAM, the same 41 decisions, median 1.68 s. cuDNN without max workspace: no gain (7.4 GB), not kept.
* The team's kit on Drive (`hasil_20261209.zip`, 9 Dec) still ran 12 OCR processes on every box (no focus / stop at
  PICK): the ~20 GB of GPU the owner saw. New: `kit/` in this repo (scripts of the tested kit, repo paths) + a team
  files zip for Drive (models, refiner, example photos; not in Git). `aipc_tasks.py` now runs from a clone directly
  (code folder found in either layout, `KIT_DET_DEVICE`, optional Task 3 result files), so no kit port is needed.
  `tests/test_kit_flags.py`: the kit's flags must equal `final_1208.py` FINAL_FLAGS except the device options.
* Logged only: the rescue read's normal / rescue / merged identity per rescued box (`STAGE["rescue_log"]`).
* Later the same day (commits a3e45c3, 3fd3da9, f08a31b): the 5 wrong identities left were traced to band tokens
  ("5mm", "3.01", "20" spanning the band; "55" at 0.50 width) and one inverted band "30" (a dropped point). Now
  strong band > 2+ agreeing along > weak band (whole-band token with a decimal), band / along conflict = not read,
  {10 x diameter} alone is not a length (`_sizes`, `tests/test_rescue_rules.py`). Final check (`final3_1214.sh`, 1,040
  reads): v2 0 wrong identities, 0 wrong sizes, 0 wrong boxes, 449 complete and right; reader 93 / 100, 0 wrong on
  2,274 pairs. Kit from a fresh clone + fresh venv on the AI PC GPU: KIT READY, the 6 examples right.
* Tests: 711 passed. Not done: owner review of the remaining misses; K13 / K19 / webcam close set need a closer view.

## 2026-12-13 - Claude Code: rescue read (`--rescue 1`), focus expand, date gate in the AI PC reader; midterm deck

* Owner (13 Dec): tests still above 2 s at times; targets < 2 s and recall > 95 %; key results + videos for the 16 Dec meeting.
* Cause of the Task 3 misses found on the real stills: K09 / K12 / K13 / K18 / K19 sizes are printed large but white on black
  blocks across a long narrow spine; one OCR pass of the spine (or its 5:1 tiles at 1.5x) returns nothing there. K18's REF
  and date are readable in 4:1 tiles; K08 / K18 dates are about 8 px tall.
* `aipc/tasks/rescue_read.py` (new) + `aipc_tasks.py --rescue 1` (opt-in): a box left with one source or none is read once more
  (across bands 1.6x its width at 3x, as is and inverted; along tiles 4:1 at 1.5x / 2.5x, as is and inverted), merged with
  its normal read (a field read in both with different values = not read; a size counts only when one value is read over
  all bands) and decided by the same `redecide` two-source rule (+ `--text-identity 1` when on). With `--look 1` the look
  also runs it on every box and adds what it saw to the skim text (order only). `--expand 1`: with `--focus`, no PICK in the
  focused boxes -> the skipped boxes are read after all.
* Safety gap fixed: the AI PC reader applied AGENTS.md rule 2 (dated request -> printed date read before PICK) only inside the
  text rule; `_date_gate` now turns any MATCH without the requested printed date into needs_confirmation (every mode).
* Measured on the AI PC, accuracy only (`rescue_1213.sh`, `out/rc_*`, `out/rs_*`): the shared GPU was full (another user's
  job held 20.8 of 24 GB for 5+ h), so OCR ran in 24 CPU processes; Task 3 without rescue on CPU = the same 14 boxes as on
  the GPU. Text rule -> + rescue: Task 3 14 -> 16 / 20 (K09, K19), webcam 20-box set 16 -> 18, Tasks 1-2 and the other two
  webcam sets unchanged; all 2,274 pairs TP 82 -> 86, FP 0 -> 0 (recall 82 -> 86 %). Laptop check of the rescue read alone:
  0 wrong on 6 Task 3 stills x 20 boxes x 41 requests (4,920 pairs). Still without PICK on Task 3: K12 (4.00 missed on its own
  still), K13 / K18 (name "Ultimaster Nagomi" not read; REF + size + date read), K08 (size missed on its own still).
* GPU timing queued (`gpu_wait_1213.sh`, starts when >= 13 GB free -> 12 processes, else >= 7 GB -> 6): Task 3 base / rescue
  / rescue + focus 2 + expand / rescue + focus 2, Tasks 1-2 timing, and process videos `task3_slow_rescue*.mp4`.
* Deck `hasil_20261213/Vision_Midterm_KR_20261216/` (10 slides: A1-2 steps 4 / 6 / 7 / 9, key results, confusion matrix,
  real case + rescue crops, speed / GPU, videos, problems, next targets). Tests: 706 passed (src unchanged).
* Owner's written decision (13 Dec, later the same day): the defaults are now `--text-identity 1 --rescue 1 --focus 2
  --expand 1 --stop-at-pick 1` with 6 OCR processes (`final_1208.py` FINAL_FLAGS; FLAGS_1209 keeps the old string;
  `final_1208.sh`; kit `3_commands/run.py`: 6 processes on a GPU, `--classic` = before 13 Dec, `--ref-name` test).
  AGENTS.md rule 1 records the text-rule exception for the AI PC reader (laptop `src/` unchanged).
* Owner asked to TEST "REF as the product name": `--ref-name 1` (`_ref_name_tag`): printed size (one diameter, one length),
  a REF of the requested product and size, and the printed date when requested = the text rule's single source, PICK only
  when unique on the shelf. CPU runs (`refname_1213.sh`, `out/rn_*`, every green counted): Task 3 16 -> 17 (K18), Task 2
  Drive 24 -> 25, webcam 10-close 6 -> 7; all 2,274 pairs TP 86 -> 89, FP 0. Not a default (owner to decide).
  New defaults as they run (`df_t3`, focus + expand + stop): Task 3 16 / 20, 0 wrong, 0 absent green (expand used on 25 of
  41 requests: every absent request reads the whole shelf before "not on shelf"). Kit smoke test on the laptop CPU: Task 1
  mentor photo PICK box 4 (9.3 s on CPU, 2 processes).
* GPU queue replaced (`gpu_wait_1213b.sh`; the first one stopped by PID before it started): new defaults Task 3 / Tasks 1-2 /
  Leo Drive with resources, `--ref-name 1`, 12 processes when >= 13 GB free, process videos.
* Owner asked what fills the RAM and whether it can be cut. `ram_breakdown_1213.py` (PSS per process of the reader's tree,
  every 0.5 s; `ram_1213.sh`, OCR in CPU processes because the GPU was full): defaults with 6 OCR processes peak 7.7 GB =
  main process 5.6 GB (278 threads) + 6 OCR workers 0.31-0.36 GB each + crop worker 0.03 GB. The main process built one
  RapidOCR engine (det + cls + rec) per thread (27 workers + 24 variant threads), never run with OCR processes.
  `--shared-reader 1`: one engine object for all threads -> main 2.9 GB, total 4.8 GB (-37 %); Tasks 1-2 picks identical,
  Task 3 identical on all 41 requests (`sr_t3` vs `df_t3`, 24 CPU processes: USS 11.2 -> 8.5 GB). Made a default
  (`final_1208.py`, `.sh`, kit). The earlier 15-16 GB were the 24-CPU-process accuracy runs (24 x ~0.33 GB + 5.6 GB main,
  RSS counts shared pages twice). GPU OCR processes also map the CUDA libraries in RAM: to be measured when the GPU is free.
  GPU queue restarted with the new FINAL_FLAGS.
* Owner's decision (13 Dec, after the test): `--ref-name 1` is a default too (`final_1208.py` FINAL_FLAGS, `.sh`, server,
  kit `run.py`; `--classic` turns it off; AGENTS.md rule 1 updated). Evidence: defaults as they run on Task 3 (`dfr_t3` vs
  `df_t3`, focus + expand + stop) 16 -> 17 / 20 (K18), 0 wrong, 0 absent green; every green counted (`rn_*`) 86 -> 89 of
  100, FP 0 on 2,274 pairs. Kit smoke test (laptop CPU): Task 1 mentor photo PICK box 4. GPU queue restarted as
  `gpu_wait_1213c.sh` (`tm_def_*` = new defaults, `tm_noref_t3` = without REF name). Deck rebuilt (89 % default, K18 PICK).
* GPU timing of these defaults (`gpu_wait_1213c.sh`, the card shared with other jobs during the runs): Tasks 1-2 every
  PICK < 2 s (max 1.53 s); Task 3 17 / 20, 0 wrong, PICK median 1.71 s, max 5.46 s, 12 of 17 under 2 s. Slow: K01 / K05
  (rescue reads of OTHER Sled Bags, K03 / K17, queued ahead of the requested box's normal read) and K09 / K18 / K19
  (the rescue read itself).
* Owner (13 Dec): go on until PICK < 2 s and recall > 95 %. Work in progress, opt-in, NOT default yet:
  * `--rescue 2` (`rescue_read.V2`): a size the bands read nothing for is taken from the along variants (K08's "5.50" /
    "12" run along the spine; bands cut them into single digits), exactly one value; a letter word glued to a diameter
    ("Pro4.00", K12) is split. A first version took the union of band and along sizes and lost K18 (a 2.5x tile read
    the large "3.0" as "30" -> length ambiguous); now a size the bands read stays as in v1.
    Union version, rescue evidence alone, 20 Task 3 stills x 20 boxes x 41 requests (16,400 pairs, no shelf
    uniqueness): v1 109 right / 0 wrong, v2 212 / 0. Final version on the AI PC (CPU OCR, every green counted): Task 3
    17 -> 19 / 20 (K08, K12), 0 wrong, 0 absent green; the other sets and its 16,400-pair check still running.
  * `--rescue-late 1`: the rescue reads start after the batch's normal reads (a PICK there ends the search), queued in
    skim order. Same reads, same rule; GPU timing queued (`rescue2_1213.sh`).
* Safety fix (default): the text rule's "unique on the shelf" check also counts a box already turned into a text MATCH
  (`TEXT_MATCH`); before, its new reason no longer carried the text tag, so a second box with the same product + size
  could also pass. Stricter only.
* Open: results of `rescue2_1213.sh`, then the owner's decision on `--rescue 2 --rescue-late 1` as defaults; K13 (thin
  name, length read as 30 and 33) needs a closer view.

## 2026-12-11 - Claude Code: PR #3 merged with main; fast_lines on RapidOCR 3.9.2

* Owner asked to resolve PR #3's conflict and merge it. Conflict only in this file: both sides kept, newest first
  (8-10 Dec from main / PR #4, then 3-7 Dec from PR #3).
* `src/box_ocr.py` `_read_lines` (opt-in `ocr.fast_lines`): RapidOCR 3.10 loads the recogniser lazily
  (`_load_rec_model`), 3.9.2 (laptop, AI PC, kit) builds it as `text_rec`; now uses whichever exists. Before the fix
  `tests/test_ocr_fast_lines.py` failed 3 times on 3.9.2 (AttributeError); behaviour on 3.10 unchanged.
* Tests (laptop, RapidOCR 3.9.2): 706 passed.

## 2026-12-10 - Claude Code: focus reading (search only for the requested box), GPU before / after, service measured on the AI PC

* Owner asked: search only for the requested box (no whole-shelf reading), compare with the old 20-24 GB set-up, why the GPU
  need was so large, what happens when it is not available (shared lab PC), PP-OCRv6 small vs medium, slower evidence videos,
  why boxes are "not read" and how to fix it; a shorter deck in the 3 Dec template.
* `aipc/tasks/aipc_tasks.py`: `--focus K` (default -1 = off). After the skim order only the boxes whose skim showed the
  requested name / number / REF are read, plus at most K others; the rest is never read (`STAGE` focus_read / focus_skipped /
  focus_list). Order only; MATCH still needs one read with two sources. Not a default (owner decision).
* Measured on the AI PC, Task 3 41 requests, process tree + nvidia-smi every 0.5 s (`focus_1210.sh`, `out/fc_*`):
  24 processes read-all (8 Dec `res_*`): GPU 19.7 GiB (Tasks 1-2) / 16.8 (Task 3, 20 proc.), RAM 35.3 GiB, 20 reads / request.
  12 + stop at PICK: 11.0 GiB, 15.6 reads. 12 + `--focus 2`: 10.7 GiB, 6.6 reads, "not on shelf" 3.30 -> 1.54 s median.
  6 + `--focus 2`: 5.5-6.1 GiB, RAM 13 GiB, 6.2 reads. Every set-up: 11 / 20 right, 0 wrong, 0 absent green; Tasks 1-2 same boxes.
  Leo Drive (high-resolution photos): 12 processes still 16.5-17.0 GiB (each process keeps its largest crop's arena); 6 proc.
  9.6 GiB, one look-alike-heavy photo (Accuforce 5 x 15) 13.3 s. `--focus 6`: 9.2 reads, same 11 / 0, K09 / K11 / K12 / K13
  still not read (the skim ranks them low) -> a larger margin does not help.
* Not read under focus: K09, K11, K12, K13 (skim did not point). Read without focus they give one source -> no PICK lost today;
  once a second source is readable they would be. Remedies offered: better skim on small print, expand-if-not-found, closer
  verify view, name variants (owner review).
* PR #3 time-based service on the AI PC (`pr3_svc/`, own folder, real model B + OCR; `svc_1210.sh`, measure_resources.py):
  OCR on CUDA: service GPU 1.8 GiB, RAM 2.7 GiB, about 1 core; 7 / 20 right, 0 wrong. OCR on CPU: GPU 0.5 GiB, RAM 2.1 GiB,
  up to 16 cores; 9 / 20, 0 wrong. Replaces the 2-4 GB estimate.
* PP-OCRv6 small vs medium (8 Dec runs): medium with 12 processes filled the card (23.5 GiB), mentor photo 0.57 -> 3.02 s;
  with 4 processes 13 / 20 right but no PICK on the mentor photo and Task 3 max 11.2 s. Small stays the reader.
* Videos (`process_video_1210.py`, modes task3 / tasks / leo, PV_EXTRA, PV_TAG; `pv_1210.sh`, `pv2_1210.sh`): slow motion x6
  (Tasks 1-2, Leo) and x4 (Task 3), focus + 6 processes, "not read" tiles. Deck `hasil_20261210/Vision_Update_20261210.html`
  (11 slides, 3 Dec template); full 23-slide deck kept beside it.
* Catalog: only the note column of the 28 rows rewritten to "Owner-verified YYYY-MM-DD"; inventory untouched, a checklist page for
  the 7 "CEK ULANG" rows (owner).
* Owner's written decision (10 Dec, Saca): barcode stays off / optional; LOT, REF, GTIN need not be read; identity from the
  main print (product + size detail, + printed date when requested) when it is unique on the shelf, even among boxes of the
  same brand and product. Implemented opt-in as `--text-identity 1` in `aipc_tasks.py` only (`_text_tag`, `_text_unique`,
  same test in `score`); `src/box_verifier.py` unchanged. A/B on every scored set (`textid_1210.sh`, `out/tb_*`, `out/tt_*`),
  every green counted: TP 70 -> 82, FP 0 -> 0, FN 30 -> 18, TN 2,174 (N 2,274); 13 text-rule decisions, all on the requested
  box (Task 3 K11 K14 K20; webcam sets K09 K11 K12 K14 K19 K20). Task 3 with stop at PICK (`textid2_1210.sh`): text rule
  14 / 20 right, 0 wrong, max 3.56 s; text rule + focus 13 / 20 (K11 not pointed at by the skim), every PICK < 2 s, "not on
  shelf" 1.72 s. Still without PICK: K08, K18 (dated, printed date not read), K13 (size only partly read). AGENTS.md rule 1
  not edited: the owner decides whether the rule becomes the default and how AGENTS.md records it.
* Bug fixed (10 Dec): PICK crops in videos could come from an earlier run (`save_parts` wrote into an existing folder with
  the same key; text-rule PICKs had no OCR record). `save_parts` now clears its folder, `full()` keeps the record for
  text-rule candidates, `process_video_1210.py` uses its own key per video. Every 10 Dec video re-rendered (`pv4_1210.sh`,
  `*_slow_final.mp4`, `task3_slow_textrule.mp4`) and the first renders deleted. Deck `hasil_20261210/Vision_Update_20261210/`
  (index.html + videos/, 15 slides, real cases first; three zips for download).
* Not committed (owner's word). Open: make `--text-identity 1 --focus 2 --stop-at-pick 1` the default (owner), the remedies
  above, Scoreflex GTIN, Leo's 23 products not in the catalogue.

## 2026-12-09 - Claude Code: top-k reading, REF order, second reader; new defaults; packages for Isaac Sim and Leon

* Owner: Leo's one-product shelf photos (same box, other sizes) still took 2-3.4 s. On them the target was 1st-4th in
  the reading order but 19-33 other box reads ended before it (all boxes read at once, competing for the GPU).
* `aipc_tasks.py` (AI PC only, all order / scheduling, every decision from the same full reads): `--top-k K` reads the
  skim's first K boxes, then the rest; `--ref-order 1` puts a box first when a REF in its skim text names the requested
  size (src/box_ref.parse_refs, e.g. SCCDSR14150400049 = angiolite 4 x 49); `--second-reader p6m` (PP-OCRv6 medium in its
  own 2 processes, SECOND_PROCS) reads the boxes left with ONE source when nothing was verified; `--stop-at-pick 1`
  drops box reads not started after the PICK (demo only). A/B `tasks/topk_1209.sh`, `topk3` in `topk3_1209.sh`, tags
  `tk_*`, 12 processes + look, 0 OCR engine errors:
  - top-k 6: decisions identical (41 of 41 Task 3, every time-set and Drive PICK box); Drive < 2 s 3 -> 5 of 9.
  - top-k 6 + REF order: identical decisions; Drive median 2.19 -> 1.41 s, < 2 s 3 -> 7 of 9 (Angiolite 3.60 -> 1.27,
    Ryurei 3.42 -> 1.51, Nagomi 1.95 -> 1.16 s; Accuforce 3.72 -> 2.86, demo samples 2.27 -> 2.09 s still over).
  - + second reader: Task 3 right 11 -> 13 (K13 at 11.1 s, K18 at 7.0 s), 0 wrong, 0 absent green (it ran on 21
    absent requests); GPU 15.6 GiB. Not default.
* **Defaults (owner): `final_1208.py` / `.sh` now add `--top-k 6 --ref-order 1`.** Measured (`f13_*`): T1 0.67 s, mentor
  0.60 s, T2 0.71 s; Task 3 11 of 11 < 2 s, median 1.21 s, max 1.97 s; GPU 11.1 GiB, RAM 20.9 GiB. Kit on the laptop
  CPU: Task 2 17.9 -> 6.5 s.
* Packages (`hasil_20261209`, not in git): the updated Mackay_Vision_Complete kit (Isaac Sim: `run.py --depth
  --intrinsics`, new defaults, `MODEL_DATASHEET.md`), `2_video_datasheet_json` (dashboard videos rendered with the new
  defaults by `process_video_1208.py`, datasheet, events / result / grasp JSON), `3_detect_json_package` (`detect.py`
  = kit `identify.py`: every box with the product read on it, `verified` = two-source rule; 7 of 7 on the mentor's photo,
  104 s on a laptop CPU).
* Owner's desktop test (other PC, CPU, 6 OCR processes, both packages unchanged): every example the same box as the AI
  PC (3.2-4.4 s per PICK), synthetic depth identical, `detect.py` output identical to the example. Found: (1) `1_SETUP.bat`
  line 9 had parentheses inside an `if (...)` block ("from was unexpected") - fixed; (2) a nested Downloads path made
  `pip install torch` fail with WinError 206 (path > 260 chars) while the script still printed KIT READY - fixed: the
  script warns on a path over 60 characters, stops with a message when any pip install fails, and `check_kit.py` checks
  the torch install record; README says to use a short path such as `C:\Mackay_Vision_Complete`. Zips rebuilt.

## 2026-12-08 - Claude Code: look-ahead skim (`--look 1`) in the AI PC reader; process-only videos

* Owner asked: fix and improve the time targets not reached yet. Where the time went (final run `fqzg*`): the skim
  (reading order only) took 0.37 s (Task 1), 0.68 s (Task 2) and 0.49-0.59 s per Task 3 request inside the PICK time.
* `aipc/tasks/aipc_tasks.py --look 1` (AI PC only, laptop `src/` unchanged): `look(frame)` skims every box of a shelf view
  BEFORE the request (while the robot positions itself) and keeps each box's skim text with its place and look; a box
  of the request's own frame reuses it when IoU >= 0.6 and NCC >= 0.9 (16 x 128 grey print), else it is skimmed as
  before. Order only, never evidence; every decision comes from the full reads of the request's own frame; the look's
  OCR cache is cleared. Photo tasks look at the same photo; Task 3 looks once at the still of another take (N01); live
  sets at the first still of their first take; Drive at the same photo. The look time is logged, not in the PICK time.
* A/B on a quiet AI PC (`tasks/look_1208.sh`, tags `lk_*`, final flags of job 103, alternated, 5 runs per set):
  T1 Drive 1.01 / 1.02 -> **0.78 / 0.76 s**, mentor's photo 0.82 / 0.84 -> **0.60 / 0.65 s**, T2 1.25 / 1.27 ->
  **0.81 / 0.83 s** (max 0.87 s: the 1 s target reached on Tasks 1 and 2; look 0.25-0.61 s). Task 3 (look on N01):
  < 2 s 8/11 -> **11/11**, median 1.61 -> 1.28 s, max (Accuforce K16) 2.18 -> 1.77 s, < 1 s 1/11; 826 of 840 boxes
  reused the look, 14 skimmed again. Live replays: box20 median 1.75 -> 1.29 s (< 2 s 8 -> 11 of 13), box12 2.27 ->
  1.89 s (1 -> 2 of 4), close camera 5.65 -> 4.70 s (0 of 4, still slow). Drive: the 8 PICKs 0.66-3.44 s (were
  0.95-4.24), 2 of 8 < 2 s as before.
* Decisions identical: 41 Task 3 requests (fqzg_t3 = lk_t3_0 = lk_t3_1), 40 live requests, every time-set PICK box,
  0 wrong green everywhere. One Drive photo differs ("demo samples") in the untimed discovery (another request chosen,
  as already seen on 10 Nov; OCR engine errors on the shared card: 82 / 21 retry fails in that run); the same request
  with and without the look (`look_check_1208.py`, 3 + 3 alternated): PICK box 17 every time, 1.55-1.74 vs 1.83-2.07 s.
* Resources measured (`tasks/measure_1208.py`, whole process tree every 0.5 s, card idle before: 1 MiB, 0 %; final
  flags + --look 1). Time sets, 24 OCR processes (27 processes): GPU memory peak 20.2 GB (avg 17.3), GPU util peak
  99 % (87 % while reading); RAM RSS peak 36.1 GB (USS 28.4 GB, avg RSS 33.9 GB) of 125 GB; CPU peak 3,132 % of one
  thread = 98 % of the 32 threads (about 19 threads busy while reading); model + processes ready in 18 s. Task 3,
  20 OCR processes: GPU memory peak 17.2 GB (avg 15.4), RSS peak 31.6 GB (USS 25.1), CPU peak 2,559 % (80 %), about 19
  threads while reading. Roughly 0.8 GB GPU and 1.1 GB RAM per OCR process. `out/res_time_res.json`, `out/res_t3_res.json`.
* Fewer OCR processes (owner; `tasks/procs_1208.sh`, same flags + --look 1, GiB, one session, 0 OCR engine errors in
  every run). Decisions identical to 20 processes on all 41 Task 3 requests and every time-set PICK box.

  | OCR processes | GPU mem peak | RAM RSS peak | CPU threads reading | T1 / mentor / T2 PICK (median of 5) | Task 3 median / max / < 2 s | all boxes read (T3 median) |
  |---|---|---|---|---|---|---|
  | 24 (T3: 20) | 19.7 (16.8) GiB | 35.3 (30.8) GiB | 19 | 0.80 / 0.63 / 0.78 s | 1.33 / 1.88 s / 11 of 11 | 2.40 s |
  | 12 | 11.1 GiB | 20.5 GiB | 12 | 0.71 / 0.56 / 0.72 s | 1.23 / 1.83 s / 11 of 11 | 3.10 s |
  | 8 | 8.2 GiB | 16.0 GiB | 9 | 0.61 / 0.53 / 0.75 s | 1.02 / 2.09 s / 10 of 11 | 3.76 s |

  12 processes keep every target with about 45 % less GPU memory and 42 % less RAM; 8 is fastest to most PICKs but one
  Task 3 request went over 2 s (2.09 s). Only reading every box to the end gets slower. One Task 3 pass per setting
  (the run-to-run spread seen today is about 0.1 s).
* **Owner: 12 OCR processes are the default** (with --look 1): `tasks/final_1208.py` / `final_1208.sh` hold the final
  flags; `live_window_1208.py`, `look_check_1208.py` and the kit's `run.py` (GPU default 12, new `--look PHOTO|same`) use
  them. Three repeats (`bash final_1208.sh f12 3 "time task3"`, tags `f12_*`, 0 OCR engine errors): every repeat 41 of
  41 Task 3 decisions identical, 0 wrong, 0 absent green, every time-set PICK box the same. Over the 15 runs per set:
  T1 Drive median 0.63 s (max 0.78), mentor's photo 0.55 s (0.67), T2 0.73 s (0.85): 15 of 15 under 1 s each. Task 3,
  33 PICKs: median 1.22 s, max 1.87 s, 33 of 33 under 2 s, 6 under 1 s (per repeat median 1.25 / 1.13 / 1.20 s). GPU
  memory peak 10.7-11.7 GiB, RAM RSS peak 20.5-20.9 GiB, CPU peak 48-51 % of 32 threads. The Mackay_Vision_Complete kit
  was updated to the 8 Dec reader (same packaging changes, `CHANGES_FROM_AIPC.md` regenerated). Not repeated with 12:
  the live replays and Drive (measured with 20 processes above).
* OCR experiments (owner: fast_lines and PP-OCRv6 tiny / small / medium), 12 processes + look, tags `oab_*`
  (`tasks/ocr_ab_1208.sh`, `ocr_ab2_1208.sh`, `ocr_profile_1208.py`, `ocr_crops_1208.py`; models: official PaddlePaddle
  ONNX from huggingface, SHA-256 checked, in `../ocr_models/v6p_*`; modelscope.cn is not reachable from here).
  - GPU profile of one OCR call (real reader inputs): size label 105 ms = det 42 % / rec 54 % / cls 3 %; spine tile
    68 ms = det 20 % / rec 74 %. The CPU figure "det 89 %" of PR #3 does not hold on the GPU.
  - fast_lines: recogniser-only 55 vs 109 ms per label, but the text equals the full read on only 8 of 46 labels (digit
    tokens equal on 23 of 46). AND it never runs in the pipeline: PR #3 puts it in `SizeTextReader.read()`, which no
    production path calls (labels go through `read_orient` / `read_once` in `box_evidence.py` /
    `box_target_evidence.py`; PR #3's time service too). The `oab_fast` run = the base run (fast counter empty).
  - p6s (PaddlePaddle small): same text as RapidOCR small on the checked crops; 41 of 41 Task 3 decisions as base.
    p6t (tiny): 8.3 GiB GPU, faster on Task 3 (median 1.11 s) but lost K07 (10 of 11) and slower on Task 1 (0.96 /
    1.26 s): not adopted. p6m (medium) with 12 processes: the 24 GiB card ran out of memory (3,334 engine errors):
    invalid. Medium again with 4 processes (`oab_p6m4`, 10.7 GiB, 0 errors): Task 3 13 right boxes green instead of
    11 (K13, K18 new, 0 wrong, 0 absent green) but median 1.76 s, max 11.2 s, 7 under 2 s, all boxes read 8.6 s; Task 1
    1.03 s, Task 2 1.31 s, and the mentor's photo got NO PICK in any of 5 runs (base: box 4). Not a replacement.
  - 229 spine crops, REF (proxy truth, `out/ocr_crops_1208.json`): v6s 112 exact / 1 wrong (231 ms), p6s 112 / 1,
    p6t 109 / **5 wrong** (188 ms), p6m 108 / **0 wrong** (254 ms; 1 gained, 5 lost against v6s).
  - Conclusion: keep PP-OCRv6 small. Tiny loses boxes and reads wrong REFs. Medium is slower and needs fewer processes,
    but reads no wrong REF and found 2 more Task 3 boxes: worth testing only as a second reader for boxes left with
    one source (recall), not as the first reader. No default changed.
* Videos without narration (owner): `tasks/live_window_1208.py` + `rec_1208.sh` (Xvfb, ffmpeg, real speed, look
  first, then the request: boxes -> PICK + crops; T1, mentor, T2, Task 3 K04 K10 K16 K21 K07, absent N02),
  `evidence_video.py --plain` (status sentences off) for Leo's Drive photos. Laptop copies:
  `results/aipc_20261104/look_1208/` (`live1208.mp4`, `videos/drive_run.mp4`, `drive_images_grid_39.jpg`, run JSONs).
* OPEN: 1 s on the shelf (1/11), the close-camera live set (4.7 s), Drive photos with 20-35 boxes (> 2 s), OCR engine
  errors on the shared card; laptop / kit adoption of `--look` is the owner's decision.

## 2026-12-07 - Claude Code: resource measurement script for the AI PC and laptop (`scripts/measure_resources.py`)

* What: runs the real `time_detect.py serve`, sends looks / requests, samples CPU, RAM (and private bytes on Windows),
  NVIDIA memory (card minus baseline, own process on Linux) and utilisation, and on Windows the "GPU Process Memory" /
  "GPU Engine" counters of the service through typeperf (Intel iGPU too), per phase. Output only in
  `results/sesi_resources/` (bukti_* refused). Documented in `docs/TIME_BASED_DETECTION.md` section 4.
* Tested: `tests/test_measure_resources.py` (5: fake service phases / summary, bukti refusal, nvidia-smi and typeperf
  parsers). In this container (4 cores, no GPU, no detector file) with the real service loop and OCR, detector replaced
  by dataset labels: RSS 230 MB idle, 340 MB peak, CPU about 85 % of 4 cores while reading, under 5 % idle; a missing
  model ends with a clear status.
* Open: run on the AI PC (`--ocr-cuda` and CPU) and the laptop (`intel:gpu.0`) with the real detector; the nvidia-smi
  and typeperf paths have never run on real hardware (localized Windows counter names are matched by instance only).
  Committed in PR #3.

## 2026-12-07 - Claude Code: skim per shelf view in the time-based service (`SkimCache`, `look`)

* What changed: `src/time_detect.py` gets `SkimCache` (skim text per box place, reused when IoU >= 0.6, spine print
  NCC >= 0.9, age <= 120 s; the picked box is dropped), `TimeBasedDetector.skim_texts` / `look`, a `skim_cached` field in
  `tick`, and a `look` event. `scripts/time_detect.py serve` keeps one cache for the whole service (`--skim-cache-s`,
  0 = off) and accepts `{"look": "shelf.jpg"}` / `{"look": true}` lines. The skim stays ordering-only; decisions and the
  two-source / printed-date rules are untouched (`read_target_evidence` / `box_verifier` unchanged).
* Tested: `tests/test_time_detect.py` 18 pass (+4 cache / look tests). Full suite: 673 passed, 28 failed; the same 28
  (`test_run_target.py`, `test_validate_box_targets.py`) fail without these changes. Service path with real RapidOCR on
  CPU, 15 requests on dataset photos with label boxes (no YOLO file here): 15/15 same decisions as without the cache,
  mean 4.1 s -> 2.8 s per request, median 2.4 s, 5/15 under 2 s; a `look` costs about 2.0-2.2 s. Logs in the session
  scratch folder only.
* Open: live RealSense test (moving camera, light changes vs the NCC 0.9 threshold), the real detector, OCR on the AI PC
  GPU. Under 2 s for every request needs GPU OCR or fewer OCR calls per read (the second changes the evidence code:
  owner decision). Committed in PR #3.

## 2026-12-07 - Claude Code: time-based detection on real dataset photos; read planner fix

* Owner asked for a real-case version of the explainer (dataset photos / videos). Ran `src/time_detect.py` with the real
  OCR + decision code on 2 dataset photos (IMG_20260923_132238_085, _132254_538; 19-20 boxes each). The reviewed OBB
  labels stood in for YOLO (model weights not reachable here). Photos, logs and the video stay outside the repo.
* Found: 4 look-alike boxes (Permanent Sled Bag) with equal skim evidence -> the planner re-read #8 before trying #10,
  so a dated request ended HOLD although #10 gives "text + printed date". Fix in `TimeBasedDetector._next`: with equal
  skim evidence an unread box goes before a re-read. Regression test `test_untried_pointed_box_before_a_reread`
  (fails without the fix, passes with it). No decision rule changed.
* Result after the fix, CPU, budget 8 s: 8 requests -> 6 PICK (2.9-5.4 s, 1-3 reads of 19-20 boxes), 2 TIMEOUT
  (angiolite: size text too small from that distance, skim missed it; a product not on the shelf). Reading all 20 boxes
  of the same photo: 11.5 s / 13.0 s per request. Full suite: 669 passed, the same 28 failed.
* Not tested: real YOLO, AI PC GPU, live camera, the other dataset photos. Committed in PR #3.

## 2026-12-07 - Claude Code: time-based (deadline) detection, light AI PC service (`docs/TIME_BASED_DETECTION.md`)

* Owner asked: time-based detection (how it works, algorithm, output format); stop reading too many photos / spines and
  the slow loops; AI PC GPU use 20-24 GB; models opened and closed every run; explain why the architecture is heavy.
* New `src/time_detect.py`: deadline engine (Budget, tracking with SimpleTracker, skim only NEW tracks as a mosaic =
  one OCR call per page of 14 spines, read planner on the skim score, PICK stops reading, HOLD / TIMEOUT at the
  deadline, JSONL events v1). Reads are never fused across frames; MATCH still only from `read_target_evidence`.
* New `scripts/time_detect.py`: persistent service (`photo` / `serve` / `live`), detector + 2 OCR engines in one process,
  warm-up once, `--ocr-cuda` with `gpu_mem_limit`, `kSameAsRequested`, `HEURISTIC`; sets `REQUIRED_EXPIRY`; logs to
  `results/sesi_time/<time>/events.jsonl`, refuses `results/bukti_*`.
* `src/box_ocr.py`: `SizeTextReader(cuda_options=None)` passthrough to the onnxruntime CUDA provider; default unchanged.
* Tested: `tests/test_time_detect.py` (13 pass); mosaic vs per-crop OCR on 12 synthetic spines, CPU: same text 12/12,
  1300 -> 520 ms; service smoke test with real OCR + decision code and a fake detector: one-source read -> no PICK.
  Full suite here: 668 passed, 28 failed = the same 28 as on 3 Dec (`data/rak/inventaris.csv` not in git).
* Not tested: AI PC GPU (2-4 GB is an estimate), YOLO inside the service, real photos / Tasks 1-3, live camera,
  accuracy vs the final `read_all` reader. Open: AI PC A/B with `nvidia-smi`; committed in PR #3.

## 2026-12-03 - Claude Code: OCR speed, level 1 (recogniser-only lines, opt-in `ocr.fast_lines`)

* Owner asked: the OCR is too big / too slow for Leon's flow (175 boxes per sim photo, identity still from the sim);
  1) change the OCR part, 2) a smaller / more effective OCR model, 3) only if still slow, a different model.
* Measured first (RapidOCR 3.10, PP-OCRv6 small): one call on a 475 x 140 label = det 273 ms + cls 5 ms + rec 29 ms;
  the text-DETECTION model is ~89 % of the time, and the YOLO size_label box already says where the text is.
* `src/box_ocr.py`: `cut_lines()` (columns + lines from projection profiles, dark frame ignored) and
  `SizeTextReader(fast_lines=True)`: recogniser only on those lines, own orientation and 180 degrees, kept only when
  clear (same rule as the normal read: mean conf >= retry_flip_below and a word of >= 4 chars), else the normal read.
  Crops below 40 px skip it. **Off by default**; config key `ocr.fast_lines` read by `scripts/test_webcam_box.py`
  and `src/box_target_view.py` (no profile sets it). Decisions, thresholds and the two-source rule are unchanged.
* Bench (`ocr_bench.py`, scratch; Drive synthetic crops 09_grasp_output, 3 spines + 3 size labels at 32-140 px,
  blur 0.8, JPEG 80, 2 threads): same reads (98 % size, REF 40 -> 43 %), 0 confident wrong; label 140 px 83 -> 34 ms,
  spine 140 px 164 -> 81 ms; at 32 px spines it is slower (fallback), hence the 40 px floor. INT8 dynamic quantisation
  of det + rec: slower (82 vs 59 ms) and **1 confident wrong REF** -> rejected. PP-OCRv6 tiny det / rec not tested
  (model download blocked here). Synthetic crops only: no real-crop or live A/B yet.
* Tests: `tests/test_ocr_fast_lines.py` (8). Full suite here: 655 passed, 28 failed; the same 28 fail without this
  change (`data/rak/inventaris.csv` is not in git: test_run_target.py, test_validate_box_targets.py).
* Open: bench on real crops (laptop / AI PC, incl. `--configs base,dettiny,tiny,fasttiny`); replay A/B with
  `ocr.fast_lines: true` before any profile turns it on (owner); not committed (owner's word).

## 2026-11-10 - Claude Code: product and brand as two crops, final runs repeated (`fqzg*`)

* Owner asked: the crop called BRAND held the product name (Essential Pro); keep the product apart from the brand (the
  maker, iVascular), with names that agree with the inventory CSV and the earlier records; one example first
  (`ex1110_drive`, Drive photo Essential Pro), then, on the owner's OK, every box and the decks.
* `tasks/pick_parts.py`: crops PRODUCT (name tokens on the MATCH outline, inside the PICK time), BRAND (maker tokens
  there; else `brand_from_spine`: the straightened box read once more after the clock, whole and its two ends scaled up,
  display only, `brand_read_s` logged), DETAIL, BARCODE. Labels from `NAMES` (agrees with the inventory CSV of 9 Nov,
  `data/gtin_catalog.csv` and `src/box_verifier.BRANDS`; src unchanged). `upright_maker`: the brand crop's display turn
  by the surer maker reading of the two turns (cls off), else `upright` (one 20-box K21 TERUMO crop was upside down;
  turned again on the laptop, display only). `evidence_video.crop_items` / `crop_sheet.py`: four tiles, old logs still
  drawn (old "brand" shown as PRODUCT).
* Runs (queue/103, 104; tags `fqzg*`, `fqzab_*`): decisions identical to `fqzf*` (133 of 135 compared; the 2 differ in
  the untimed Drive discovery: demo carton now asks Essential Pro 3 x 40, box 17, which had two sources on 8 Nov too;
  checked on the photo). Times on a loaded server: T1 1.13 s (mentor's photo 0.94), T2 1.41, T3 median 1.73 (7/11 < 2 s,
  Accuforce 2.13-2.41), recordings 1.75 / 2.27 / 5.65 s, Drive 0.9-4.2 s. Same-load A/B 8 Nov vs 10 Nov crop code,
  alternated twice: T1 1.21/1.14 vs 1.20/1.16, mentor 0.95/0.95 vs 0.90/0.94, T2 1.35/1.40 vs 1.40/1.32: no cost.
  Crops over 44 PICKs: product 41, brand 39 (16 outline + 23 box after PICK; not legible on the 4 close-camera boxes and
  the Nagomi Drive photo), detail 44, barcode 23. Claude checked every crop by eye, not the owner.
* Pictures `final_1108/stills_g`, `videos_g`, `deck_g`; summary deck Version 13, big deck Version 29.
  Tests: 675 passed. Committed 11 Nov (owner's word).
* Later (owner): slide 1 of the summary deck without a cover, straight to how the program is started on the AI PC.
  `tasks/demo_start.sh` on the AI PC (copy `final_1108/videos_g/aipc_start_demo_start.sh`), recorded with `asciinema rec`
  (`aipc_start_run.cast`), drawn to `aipc_start_run.mp4` at real speed with a recording clock (pyte, scratch only).
  One Task 1 run, final flags, tag `demo1110` (scratch): PICK box 1 in 1.263 s, 32 s with model loading; crops product
  SeQuent Please NEO, brand B. Braun (outline read). Summary deck Version 15: new slide `start` replaces `cover`.
  Drive folder "AI PC Vision · 10 Nov 2026" (owner's Drive) holds a README; the videos are uploaded by the owner (the
  Drive connector takes no files of this size).
* Then (owner): the same start slide as slide 1 of the big deck (cover removed), and the AI PC specification slide of
  the summary deck replaced by every box detected on Leo's 39 Drive photos. `tasks/det_sheet_mv.py` (AI PC, detection
  only: final views B:1280 + B:544x960, `group_labels` + `drop_wide` as the reader) -> `out/detsheet_drive1110`
  (numbered sheets + `dets.json` with outlines; copy in `final_1108/detsheet_drive1110`): every photo's count equals the
  `fqzg_drive` run, 936 in total. Grid `deck_g/drive_det_grid_39.jpg` (`drive_det_grid.py`): product, maker, box count,
  border = `fqzg_drive` result (PICK 9, catalogue one source 6, not in catalogue 23, no box 1). Known false box: a
  handwritten shelf label on the Orsiro photo. Summary deck Version 17 (`drivedet` after `drive`, `aipc` removed),
  big deck Version 32 (43 slides: `start` first, `drivedet` before `drive1`).
- Slide 1 re-recorded with the model running live (owner: the terminal-only video showed no model at work):
  `tasks/live_window.py` (new viewer, not production) imports `aipc_tasks` with the final flags and calls its own
  `boxes` / `read_all` / `save_parts`, showing photo -> cyan boxes -> green PICK + crops in a window; recorded on
  the AI PC on Xvfb :91 with ffmpeg x11grab (`rec_live.sh`, `live_start.sh`), real speed, 1:46, clock added on the
  laptop. One run each: T1 Drive box 1 1.18 s, T2 Drive box 17 1.49 s, T3 K04 essential pro 1.90 s, K10 angiolite
  1.91 s (shelf position of the green box not checked in this recording), N01 absent: none. Load 24.8 s. Files in
  `final_1108/videos_g/aipc_live_run*`; summary deck Version 19, big deck Version 34; old start slides backed up in
  the scratchpad (`*_start_1110_terminal_backup.html`).
- 11 Nov (owner): last slide of the summary deck = confusion matrix only, with the formulas computed. `cm` replaces
  `open` (Version 20, still 10 slides). Cells re-read from the run files: rd_zh (T1 Drive 7/0/0/56, T1 mentor
  7/0/0/42, T2 24/0/2/676), fqzg_t3 11/0/9/800, fqzg_live 21/0/19/600 -> TP 70, FP 0, FN 30, TN 2,174, N 2,274:
  precision 100 %, recall 70.0 %, specificity 100 %, accuracy 98.7 %, F1 0.824, NPV 98.6 %, MCC 0.831, FP-rate 95 %
  bound 0.14 %. The open items now only in the big deck's `next` slide.
- 11 Nov (owner): committed and pushed on this branch, with the five AI PC scripts of 10 Nov copied into the repo
  (`aipc/tasks/live_window.py`, `live_start.sh`, `rec_live.sh`, `demo_start.sh`, `det_sheet_mv.py`; documentation and
  detection-sheet tools, not production). Pull request to `main` opened for the other teams. Models, inventory, photos
  and videos stay off GitHub (Drive, private).

## 2026-11-09 - Claude Code: hand-over to Codex (`docs/CODEX_RESUME_AIPC_20261109.md`)

* Owner asked: the Task 1-3 result photos and videos were missing from the deck; merge the WhatsApp copy into Task 1 and
  drop the WhatsApp / WA name; write a resume; then commit and push so the work can continue in Codex.
* Cause of the missing pictures: Git Bash turned the `/_blob/<id>` arguments of a patch script into
  `C:/Program Files/Git/_blob/...`, so the Task 1-3 slides of deck Version 23 pointed at nothing. Fixed in Version 24;
  each Task 1-3 slide now shows its result photo and plays its run video from it.
* The mentor's Task 1 photo (`t1_orig`) is "Task 1, mentor's photo" in the deck, the video titles
  (`evidence_video.py`) and the crop sheets (`crop_sheet.py`); the separate WhatsApp column of the speed table is merged
  into Task 1. No result changed.
* `docs/CODEX_RESUME_AIPC_20261109.md`: state, final configuration and results, where photos / videos / runs are, tools,
  open items in order, pitfalls. Tests: 672 passed. Committed and pushed on the owner's word.

## 2026-11-08 (night) - Claude Code: brand, detail and barcode crops of every PICK (aipc/README.md `--pick-crops 1`)

* Owner asked: the brand, detail and barcode crops were missing; add the crop task from the box and run the process
  again. Commit / push only on the owner's word: nothing of the evening or night is committed (`6c91e53` not pushed).
* `aipc_tasks.py --pick-crops 1` + `tasks/pick_parts.py`: after the MATCH, inside the PICK time, the PICKed box gets
  BRAND (product-name tokens the OCR read on the MATCH outline, cut from that OCR input), DETAIL (size, REF, GTIN-text
  tokens, one block of print per line) and BARCODE (bars only, `src/box_crops.find_barcode` on the box straightened at
  full resolution, in its own process beside the outline; located, never decoded: decoding stays off). The OCR inputs
  and tokens of each outline read are recorded thread-locally; no new OCR for brand / detail; display only, after the
  decision. Saved after the clock to `out/<tag>/crops/<key>/` (+ `crops.json`, barcode corners in photo px).
* Runs (queue/100-102): thread version `fqzc*` (barcode on a thread held the GIL: outline +0.05-0.1 s) -> process
  version. Same-load A/B without / with crops (`fqzp2*` / `fqzq*`): T1 1.04 / 1.15 s, T1 mentor's photo 0.91 / 0.87, T2 1.26 / 1.26,
  T3 median 1.69 / 1.62, 7 / 7 of 11 < 2 s. Final `fqzf*` (CPU load 11-60): T1 1.05 s (mentor's photo 0.87), T2 1.28, T3 1.79 s
  (8/11 < 2 s, Accuforce 2.17-2.24), recordings 13/4/4 green (median 1.61/2.24/5.22 s), Drive 9 PICKs 1.1-4.5 s.
  Every decision identical to `fqzp*` (820 Task 3 pairs, recordings, every timing run's box; Drive PICKs; the untimed
  Drive discovery differs on 2 photos by OCR memory errors). Crops: brand 41 / detail 44 / barcode 24 of 44 PICKs
  (barcode not found = no 1-D bars on that face, e.g. Sled Bag 2-D code, iVascular spines, or bars too fine).
* Display turn of the crops (0 / 180): confidence, string closeness, classifier on / off and the direction classifier
  each failed on some digit blocks; final rule (`pick_parts.upright`): tokens read in the run, then RapidOCR's
  classifier on the run's own lines asked on both turns, then on / off. The `fqzf*` crops were turned again on the laptop
  with it (`tasks/recheck_upright.py`, display only, recorded in crops.json); stable (a second pass turns none).
  Claude checked all 44 crop rows by eye (sheets `crop_sheet.py`), not the owner.
* Pictures / videos: `pick_still.py` and `evidence_video.py` add the BRAND | DETAIL | BARCODE strip (stacked under a
  portrait photo); video titles no longer run under the clock. Deck Version 23 (42 slides): new slides 18-19 (crops),
  Task 1-3, recordings, Drive, videos, speed, cover, next, housekeeping, evidence updated.
* Tests: `tests/test_aipc_pick_parts.py` (11). OPEN: Accuforce over 2 s on a busy server; decoding the located barcodes
  (and a 2-D reader for the Sled Bag) only after the rule gap is closed (owner).

## 2026-11-08 (evening) - Claude Code: untidy outlines in the deck, Accuforce under ~2 s (aipc/README.md "8 Nov")

* Owner asked: find the pictures whose outline is untidy like the Task 2 slide (and Task 3), tidy them, continue what was
  open, then report; commit / push only on the owner's word (the evening changes are NOT committed; `6c91e53` is the
  afternoon work, not pushed).
* Cause: slides 15-17 and the three video slides still showed 7 Nov output (Task 2: a slanted outline into the stacked
  box above; Task 3 K07: top into the shelf bar). The final 8 Nov outlines of Task 1/2 and of the 9 Drive greens are tight
  (checked by zoom). On webcam stills the final 1280 outline stopped 20-35 px short of the dark Accuforce bottoms
  (K07/K16/K21); the refiner puts those bottoms right but the tops into the shelf bar / blinds.
* `--webcam-ends 1` (`tasks/webcam_ends.py`, drawing only): 1280 outline, each END moved to the refiner's end only where
  the band between them looks like the side it joins (mean Lab, no threshold); bands past the photo edge: kept. Designed
  after seeing the Task 3 / recording stills (no truth for webcam frames). Claude's zoom check of the 32 webcam PICKs:
  24 of 64 ends moved, 12 better, 10 within 8 px, 2 worse (box20 K03 top ~8 px over, box20 K18 bottom 18 px in).
  Same decisions (`fqzw_t3`, `fqzw_live`).
* `--par-variants 1`: a likely box's 4 outlines read at the same time (`VPOOL`), the same rule on the same list (incl.
  the first-outline conflict stop and `--alt-lazy`). Same decisions everywhere. Same load A/B (`fqzw*` vs `fqzp*`):
  T1 1.13 -> 1.04 s, WA 0.85 -> 0.81, T2 1.34 -> 1.26, T3 7 -> 9 of 11 < 2 s, slowest 3.23 -> 2.05 s (Accuforce
  2.00-2.05). Recordings 13/4/4 green, median 1.57 / 2.16 / 5.17 s. Afternoon numbers (CPU load 30-47) stay in the deck
  next to the evening ones (load 6-32): the load explains most of the rest.
* Deck pictures / videos now drawn from the final logs: `tasks/pick_still.py`; `evidence_video.py` shows the green box at
  the logged PICK time, puts the zoom away from the box, and shows the still read last for multi-still recordings.
  Deck Version 22 (40 slides): Task 1-3, videos, recordings, speed, fail-case pictures (+ Accuforce ends), cover, next.
* OPEN: two Accuforce requests at 2.02 / 2.05 s; 1 s reached only on the WhatsApp copy (0.81 s); a batched OCR process
  is the next speed step. The end rule has no owner truth: owner outlines of ~10 shelf stills would test it.

## 2026-11-08 - Claude Code: fail cases fixed first, tilted boxes, then speed (aipc/README.md "8 Nov")

* Owner asked: fix the fail cases, find the tilted / missed boxes with the best model, aim at 98% of boxes read,
  accurate and precise, then speed (< 2 s). All of it is AI PC only (`aipc/tasks`, `aipc/det`); laptop `src/` and
  configs unchanged; 661 tests passed.
* Tilted boxes: model B was trained at 1280 but ran at 544x960. `det/det_probe.py` on the 28-Sep photos turned 0/20/35
  degrees: B 544x960 94.7/93.9/92.3% recall, B 1280 98.2/98.8/98.5% (seen = upper bound); held-out YOLO26s / YOLO12s lose
  2.8 / 3.6 points at 35 degrees at 544x960 and none at 1280. 1280 alone misses packed white Orsiro boxes, so the final
  detector is `--views "B:1280:0+B:544x960:0"` (ordered merge, `multiview.py`). Leo's Drive photos: 851 -> 936 boxes;
  Claude's visual count of all 39 photos: ~14 visible boxes without an outline, ~98% found (not owner truth).
* Reading: `--split-sizes 1`, `--spine-size 1` (`size_split.py`), `--alt-views 1` (each box also read from the other
  view's outline, 4 variants each). Asked box green T1 / T2 / WA / T3: 6/17/2/9 (34) -> 7/24/7/11 = 49 of 60, wrong 0,
  absent 0 (`rd_altb`, `rd_altz`, `rd_zh`). `--alt-views` was designed after seeing the T1/T2 per-box reads (chosen on
  the test photos; disclosed in the deck). `--refine-webcam 0`: K04/K10 tops no longer run into the shelf bar.
* Speed (accuracy unchanged in the accuracy runs): `--alt-lazy 1`, `--skim-name 1`, OCR processes `OCR_ALGO=HEURISTIC`
  (aipc_tasks `--algo` only reached the main process). Quiet GPU, CPU load 30-60 from other users (`fq8_load.log`):
  T1 1.36 s, WA 1.15 s, T2 1.60 s, T3 median 1.99 s (6 of 11 greens < 2 s), Accuforce 3.5-3.9 s (`fqzh*`).
  Recordings, 5 stills per take: 13 / 4 / 4 green (laptop 12 / 4 / 3), median 1.7 / 3.0 / 5.9 s, wrong 0.
  Drive (`--drive-outlines 1`, discovery on every outline): size read 420 of 936 boxes, two sources 141, 8 of 14
  catalogue photos green + the demo samples carton, 9/9 right box (Claude check). The earlier deck called the demo
  samples photo sweets: wrong, it is a carton of ~20 stent / balloon boxes.
* Runs: `acc_chain.sh`, `alt_chain.sh`, then `queue_runner.sh` with `queue/*.job` (one GPU run at a time, time limit
  each). On 7 Nov a Drive run waited 18 h: started while the detector probe used the GPU, an OCR worker failed to get
  memory, the pool broke. `ocr_worker.py` now logs the onnxruntime message and retries once at 0.75 scale; the errors
  are BFCArena out-of-memory on the shared card (Drive runs still 70-80 per run, most retried OK).
* OPEN: Accuforce 3.5-3.9 s and 1 s target (one batched OCR process); owner relabel of Leo's 39 photos (936 pre-drawn
  outlines) for 98% on new photos and packed boxes; 11 held boxes need a second frame / closer photo; laptop adoption
  of the 8 Nov options is the owner's decision. A third view (YOLO12s hold at 1600) reads more Drive sizes (499 vs 420)
  and finds the Elutax boxes, same task cells, but Task 3 median 2.08 s (3 of 11 < 2 s; `fqv3h*`): kept as an option.
* Deck Version 20, 40 slides (new: tilted boxes, fail-case fixes).

## 2026-11-07 - Claude Code: final AI PC reader, recordings, Leo's Drive photos, OCR engines, YOLOv8/12 (aipc/README.md)

* Final reader adds `--draw-imgsz 1280`: the PICKed box is detected again at 1280 px and refined for the drawn outline
  only (0.02-0.20 s, decisions unchanged). Held-out tight 19.4 -> 25.8%. Quiet GPU (`tasks/final_quiet.sh`): Task 1
  1.18 s (max 1.33), WhatsApp copy no box (1.67 s), Task 2 1.55 s (max 1.96), Task 3 9/0/0, median 1.96 s, 5 of 9
  under 2 s. Slower than 5 Nov (1.07 / 1.25 / 1.6 s) because of the outline; stated in the deck.
* OPEN: Task 3 outline tops of K04 and K10 run into the shelf bar (refiner never trained on webcam stills). Needs
  owner outlines of ~10 shelf stills.
* Recordings replayed on the AI PC (first still per take, ids read by Claude): 20 boxes 12 green / 0 wrong (median
  1.94 s), 12 boxes 3 / 0, close camera 0 / 0. Laptop live: 12, 4, 3. OPEN: replay 3-5 frames per take.
* Leo's Drive folder (`aipc_tasks.py drive`): 39 photos, 6 green (Chroma, SeQuent Please NEO, Essential Pro,
  Angiolite, Ryurei, Xperience Pro), each the asked size, checked by Claude (not a person). Elutax: no box found.
  8 catalogue photos reach one source only and stay held.
* OCR engines (`tasks/ocr_gpu.sh`, `ocr_table.py`): PP-OCRv6 small kept (T1 6, T2 17, WA 2, T3 9; PICK 1.24 / 1.48 s).
  PP-OCRv5 server + English reader 7 / 20 / 2 / 8 but 2x slower to read all; EasyOCR and Tesseract ~0. No engine gave
  a wrong green. The v5 server reader's Task 2 timing run hung 12 h (dead worker, "cannot schedule new futures after
  shutdown") and was stopped by PID.
* Detectors YOLOv8s/m and YOLO12s/m (holdout, `det/queue5.sh`, `tasks/det_tasks.sh`): held-out recall 89.6 / 90.8 /
  89.2 / 84.6%, none beats YOLO26s. Task photos (T1 · T2 · WA · T3, 0 FP): v8s 1·11·1·8, 12s 6·23·4·9, v8m 5·3·1·11,
  12m 3·14·2·8. YOLO12s is the best held-out candidate there (YOLO26s 6·20·4·9) but choosing on them is choosing on
  the test; model B kept. OPEN: retrain YOLO12s on all 196 photos and test on new photos.
* Evidence videos re-rendered green-only with a full-resolution zoom. Deck 38 slides.

## 2026-11-06 - Claude Code: learned edge refiner, stage times, product and fail-case lists (aipc/README.md)

* Edge refiner (`aipc/det/refine_lib.py`): small CNN on full-resolution strips across each end of the detected rectangle;
  sides by a constant (a side net could not find the sides of touching boxes). Trained on the owner outlines of the 109
  dev photos only. Set-up chosen 3 times, all reported: on 16 validation photos twice (test 20.2% then 12.4% tight:
  noise), then 5-fold CV on all dev (`cv_refine.py`: CV 18.5%, test 19.4%). 28-Sep test, pipeline outlines (model B
  544x960, SEEN): tight 14.0 -> 19.4%, 2%/10% 39.9 -> 52.9%, ends short 48.8 -> 29.9%, ends past 27.2 -> 22.7%, sides past
  58.4 -> 51.9%, sides short 20.4 -> 26.2%; held-out YOLO26s 4.1 -> 10.6%.
* In the reader: `--refine 1 --refine-device cuda` (drawing only, decisions unchanged: Task 3 9/0/0, same PICK boxes);
  12-28 ms; interleaved A/B (`tasks/refine_ab.sh`): PICK Task 1 0.952 -> 0.950 s, Task 2 1.162 -> 1.151 s.
* OPEN: the refiner never saw webcam stills (no owner outlines). By eye on 5 Task 3 PICK zooms: bottom ends better on
  all, top end past the box on K04 and K10. Needs owner outlines of ~10 shelf stills to test and train there.
* Stage times (`tasks/stages.sh`, quiet GPU, logged only): detect ~10 ms, crops 17-122 ms, skim 0.24-0.44 s, PICK
  Task 1 0.96 s (0.80-1.08), Task 2 1.13 s, Task 3 median 1.67 s; detection + crops 1-4% of the time, OCR ~90%.
* Deck (31 slides): products slide (7 brands, 13 lines), stage times, refiner + zooms, every held box by name.

## 2026-11-05 - Claude Code: AI PC reader fixes, video evidence, a gap in the two-source rule (aipc/README.md)

* OPEN, OWNER, SAFETY: a GTIN source (barcode or the GTIN text read by OCR) is compared with the request on product and
  size only (`src/box_verifier.py` ~line 520), never with the requested date. All Sled Bags share one GTIN, so for a dated
  Sled Bag request name text + GTIN = two sources on every Sled Bag. Found with barcode decoding on (AI PC experiment,
  `--barcode 1`): K01 "permanent sled bag 2029-04-26" also turned K17 and K05 green (2 FP), 0 extra TP anywhere. Not
  seen in any run with barcodes off (GTIN digits not read at those distances), but the OCR path is live in production.
  Proposed: for a dated request a GTIN agrees only with the same printed date or the barcode's own expiry (AI 17). Not
  changed: it is the owner's rule. Barcode decoding stays off.
* Final AI PC reader (four outlines): Task 1 1.07 s, Task 2 1.25 s, WhatsApp 1.53 s (no box), Task 3 median 1.6 s (6 of
  9 greens under 2 s; Accuforce 3.4-4.0 s). Under 2 s reached for all three; 1 s not with this reader (one outline:
  Task 1 0.85 s but 3 of 7 held). Cells unchanged: 35/25/0/1574 (equiv on all 814 pairs + 41 requests).
* Fixes, all scheduling only: lazy outline crops (Task 2 skim 1.16 -> 0.69 s), ordered prefetch (27 racing threads lost
  the skim order; Task 2 2.99 -> 1.40 s on an idle GPU), priority queue (Task 3 2.5 -> 1.6 s), reader threads off the GPU
  (OOM with 27 idle CUDA engines). The 4 Nov 16:25 0.68 / 1.02 s was a lucky race and is not reproducible. Earlier deck
  claim "slow because of another user's job" was wrong; corrected in the deck.
* Evidence videos replayed from run logs (`aipc/tasks/evidence_video.py`; laptop `results/aipc_20261104/videos/`).
* Deck now 26 slides: computed confusion metrics (precision 100%, recall 58.3%, FP rate < 0.19% at 95%), architecture
  table (params / GFLOPs), videos, fixes, rule gap.
* Last two detector candidates trained after the timing runs (`det/queue3.sh`, `det/queue4.sh`, one at a time): on the
  28-Sep test YOLO26s 1600 recall 91.3% / precision 86.9% / tight 1.1%, YOLO11m 1280 90.2% / 87.3% / 1.3%. Task photos
  TP (T1 T2 WA T3, `tasks/task_eval.sh`, OCR on CPU): m1600 1 24 1 9, s1600 5 9 4 10, YOLO11m 3 8 3 10 (duplicate
  outlines on the WhatsApp photo, 8 Task 3 stills not 20 boxes); 0 FP for all. None better everywhere: model B kept.

## 2026-11-04 - Claude Code: Tasks 1-3 on photos on the AI PC, detectors, tight outlines (aipc/README.md)

* Whole request on the AI PC (RTX A5000 + 32 threads), laptop decision code unchanged: `aipc/tasks/aipc_tasks.py`
  (server folder `~/Downloads/claude_offline_20261101/aipc_20261104/`). No production config change.
* Time, photo on disk -> PICK, one outline, GPU shared with our training: Task 1 0.68 s, Task 2 1.02 s, Task 3 median
  0.96 s (laptop 2.3-2.6 / 5.7-6.4 / live 2.0 s). Four outlines (final reader) while another user's benchmark held the GPU at
  95-100%: 1.46 / 3.34 / 2.57 s; one outline under that load 0.99 / 1.76 s. `when_free.sh` reruns `final.sh` on a quiet GPU
  (tag `final_B_free`), then removes `det/PAUSE`.
* Same model B moved to the AI PC lost TP (OpenVINO vs .pt outlines differ by pixels at the GTIN text): fixed by reading 4
  outlines (as detected, sides +-6%, ends +2%; green only if one reaches two sources and none reads another identity).
  Task 1 6/1/0/56, Task 2 18/8/0/676, WhatsApp 2/5/0/42, Task 3 9/11/0/800: 0 FP in 1,574 pairs. `--lazy 1` skips the other
  outlines when the first reads another identity: identical cells on all pairs (`equiv.sh`).
* Detectors trained without the 28-Sep photo session (87 photos, 676 owner boxes): YOLO26s/m 1280, m 1600: recall 92-93%,
  tight 1-1.5%; model B (SEEN) 96-98%. Model B kept. s 1600 and YOLO11m queued (`det/queue3.sh`).
* Edge correction of the drawn outline (`det/snap_eval.py`, chosen on dev photos only): pipeline outlines tight 5.7 -> 14.0%,
  end error 28.2 -> 17.8 px; sides short 13.4 -> 20.4%. Drawing only, never the read crops.
* Product look model retrained on the owner's review of 4 Nov (`aipc/look/`): shelf 99.9-100%, role unchanged (order only).
* Truth: Task photo sizes and 6 Task 3 slots (K08 K11 K12 K14 K19 K20) read by Claude, not owner-reviewed.
* 1,223 old videos (10.9 GB) moved to the server with SHA-256 check before delete (`../arsip_video_20261104/`).
* Deck "AI PC Vision Tasks 1-3" (20 slides, Claude Slides). `pytest tests`: 661 passed.

## 2026-11-02 - Claude Code: Tasks 1-3 before and now, fresh numbers and deck (results/tasks_final_20261102/FINDINGS.md)

* Photos with today's program: Task 1 6/1/0/56 (PICK box 2, 3.3 s), Task 2 18/8/0/676 (PICK box 16, 11.6 s), same as 29 Oct.
* Task 3 replays of the 29 Oct recordings: 13 of 20 green, median 2.0 s, 0 wrong green, 0 of 21 absent green; look model on
  gives the same count. Replays, not live; photo truth read by Claude, owner review pending.
* Deck (9 slides, with videos: `build_videos.py`, `photo_videos.py`) rebuilt for Tasks 1-3 at the same Slides link; the
  29-10 deck files are in `deck_29-10_backup/`.
* Task 2 photo time fixed in the photo scripts only (`photo_tasks.ordered_scan`: skim every box once, read the box showing
  both requested sizes first; order only, same decisions): Task 1 3.0 -> 2.3-2.6 s, Task 2 11.1 -> 5.7-6.4 s, same box in
  33 of 33 timed requests; 4 of 24 sizes slower and sizes green nowhere +1.8-8.5 s. Designed on the same two photos: confirm
  on a new photo. `photo_speed.py`, `speed_t*_drive.json`.
* No production config change. `pytest tests`: 661 passed.

## 2026-11-02 - Claude Code: product look model, role A (owner option A) integrated, off in production (results/look_ab_20261102/FINDINGS.md)

* `src/box_product_id.py`: the product image model sets the reading order and acts as a cross-check. It holds a MATCH
  as CONFIRM after 3 reads in a row that are sure of another product. It is never identity evidence, and the
  two-source rule is unchanged. It runs in a background thread (CPU, 1 thread, every 10 frames).
* Model: one B0 model (seed 2): 97.9% on the photo split, 100% on the sealed shelf at 60/115/126 px, 0 false
  vetoes. Labels are machine-made; the owner's review is pending (review.html).
* Replay A/B on 57 takes of 1 Nov:
  * greens 17 → 20, wrong greens 0;
  * OCR on other boxes 594 → 378;
  * paired green median 6.89 → 4.40 s;
  * frame median 225 → 211 ms;
  * 1 hold, and it was correct (K20 Agent while K12 was requested).
* Production configs and `data/box_classes.txt` are unchanged; the model is enabled only in the test profiles there.
  `pytest tests` passes. Open: live A/B (`UJI_LOOK_LIVE.bat`), then the owner's OK before any production profile
  change.

## 2026-11-02 - Claude Code: offline server work (results/offline_server_20261101, results/id_model_20261102/FINDINGS.md)

* Reading ceiling of the 1 Nov close recordings on trse-server (no time limit, 32,316 spine reads, 0 wrong GTINs): barcodes
  decode at 126 px for Nagomi, Sapphire, Accuforce, Ryurei, Conqueror; never for NC Emerge, Agent; Scoreflex has no GTIN.
* Product model (EfficientNet-B0) trained only on Leo's Drive photos (labels from file names, machine-made, not reviewed):
  97-98% on other photos of 22 products; our shelf (sealed) 100% at 60/115 px, 88-99% at 126 px; 0 wrong at p >= 0.7;
  unknown sibling products get confident wrong names (Agent -> NC Emerge). 58 ms for 12 spines on the laptop.
* No live program, config or inventory change. Server folder ~/Downloads/claude_offline_20261101 only. `pytest tests` run.
* Open: owner decides the model's role, the label review, and the photo set for item 4.

## 2026-11-01 - Claude Code: live session at the owner's new calibration (results/live_20261030, FINDINGS.md)

* Owner re-calibrated live (kal_20261101 PASS: 20 boxes, spine 53.6 px, sharpness 997). Claude ran three headless batches
  from that position, charger on 52/52, TEST profiles in the session folder, production configs unchanged: A baseline 12/20
  verified (median 2.54 s), C one OCR worker 12/20 (2.33 s, OCR call 718 vs 717 ms: no difference), B barcode ON 4/12, 0
  barcodes read.
* Single-shot slot count on live frame 0: 28/28 right (all 20 boxes detected on frame 0 in 52/52 takes); shelf order
  order_today.csv read by Claude from the calibration photo (team to check). Position proposal with sections:
  posisi_today_2sections.csv / _3sections.csv (data/rak/posisi.csv untouched).
* The same 8 boxes never verify (K08 K09 K11 K12 K14 K19 K20 K21): text read many times, no REF / date / barcode as a
  second source at 53.6 px. Next: camera at about 0.38 x (2 sections, spine about 140 px) and rerun B and A on one section.
* B K07 first take: 18.5 s photo/video writer stall on frame 0 (one-off, unexplained).
* Section run (results/live_20261101_seksi2, owner ran UJI_SEKSI2.bat): section 1 boxes were taken OFF the shelf, camera at
  the same distance (12 in view, spine 58.8 px, calibration WARN bottom 2.4 %), so resolution was not tested. A 4/10 green,
  B barcode ON 4/10 green, 0 barcodes. New greens: K09 Ryurei (1.89 s) and K21. Slot count with 12 in view: 8/8
  (analyze_12inview.py). Still no second source: K08 K11 K12 K14 K19 K20. The real test needs the camera about 2x closer.
* Deck for the mentor (5 slides, Claude Slides): https://claude.ai/artifact/WErUhZNcZK3zcTMfLWDTGX
* Owner reruns 01-11: 20:36 (12 in view, 59.7 px) A 4/10, B 3/10, no barcode. 20:58 camera close (126.4 px, top/bottom
  and left cut, WARN): text A 0/10 (product names out of frame), barcode B 5/10 green ON A DECODED BARCODE (K09, K13, K14
  Sapphire, K18, K21; first live barcodes), median 7.8 s, best 1.85 s; OCR calls 1.6-2.0 s at that size. Slot count 48/48 over
  all 9 batches (112 requests, charger 112/112). Never green so far: K08 NC Emerge, K11/K12 Conqueror, K19 Scoreflex, K20 Agent.
* Geometry: a box is ~15x its spine, so a landscape 1080 frame holds a whole box only up to ~58 px. Reference frame for the
  close camera: results/live_20261101_seksi2/make_reference.py -> reference/section2_target_card.json (+ _view.jpg), built
  from the real full-shelf frame (NOT a measurement), ~110 px with the size/REF/date/barcode band centred; UJI_SEKSI2.bat now
  opens the picture and passes --ref. Next mount test: camera in portrait.
* Owner run 21:35 on the reference frame (114.6 px, label band centred, sharpness 3065, square, WARN top/bottom cut only):
  text A 3/10 green (K13 K14 K18 on printed GTIN text + REF/name, 5.1-9.6 s); barcode B 4/7 green (K09 K13 K14 K18, 3.4-8.1 s),
  K12 PROCESS_FAILED (exit 124, 180 s timeout), B stopped by Ctrl+C before K19-K21. Slot 7/7. OCR call median 1.7 s at this
  size (0.72 s at 54 px), so greens take 5-10 s. Conqueror K12: owner-verified GTIN text read 6-7x but name cut -> 1 source.

## 2026-10-30 - Claude Code: meeting 29-10 vision items 1-2, shelf sections and barcode vs distance (offline done; live open)

* Sections (results/sections_20261030/summary.md): src/box_sections.py (FOV geometry, plan_sections, assign_sections,
  slot_in_view), scripts/rak_seksi.py (plan / fov / card / assign; assign writes a copy only), optional `seksi` column
  in data/rak/posisi.csv; src/box_demo.py counts the slot in the section at request time among the boxes still there
  (section_slot) and sends section / slot / section_boxes to the robot. src/box_lock.py place match moved into
  place_candidates (same behaviour). Single-shot test on the logged 29-10 Task 3 detections: map from live_batch, frame 0
  of the 20 counted takes: slot from the row end 11/11 right, frame-place map 2/11 (camera 0.9 pitch aside, 32 % closer);
  frame 0 ready 0.31 s vs live first right choice median 0.99 s. data/rak/posisi.csv (example) is NOT the shelf order of
  29-10: proposal posisi_task3_observed.csv (14 machine-verified columns, team to check). Not wired into the live lock.
* Barcode vs distance (results/barcode_distance_20261030/summary.md): real webcam frames today (spine 64-74 px) 1 code in
  1200 readings (25 ms median); shrunk phone photos, same 59 spines: 63 px 42 %, 140 px 75 % (optimistic). Live test
  prepared: UJI_BARCODE_JARAK.bat / uji_jarak.py (TEST profile copy per run, barcode ON). 651 passed.
* Open: shelf width, camera distance, measured FOV, real positions (with Danny), dividers between sections, the live
  barcode runs at ~0.45 x and ~0.30 x today's distance, then the section into the live lock after a live batch.

* Calibration menu (30 Oct): results/sections_20261030/KALIBRASI_RAK.bat (framing check, card, FOV measurement, plan, assign);
  `rak_seksi.py fov --save` keeps the measured FOV in results/sections_20261030/fov_measured.json and `plan` then uses it.
* Vision timing, meeting point 3 (results/timing_20261030/summary.md): from the 29-10 Task 3 logs, 12 verified takes, median 2.19 s:
  frame 0 at 0.33 s (frame 319 ms, about 3/s), right box read from 1.02 s (single-shot slot count: 0.31 s), OCR calls median 753 ms,
  second consistent reading +0.52 s. Text-only floor with the current two-reading rule is about 1.3 s; about 0.6 s needs the barcode
  route or a much faster OCR. Nothing re-run, no config changed.
* Timing, OCR idle (results/timing_20261030/ocr_idle.log): whole-spine read 265 ms idle, 341 ms with the detector running, but 753 ms
  live: the live program's own load (2 workers x 2 threads on 4 cores, capture, render, recording) is most of the slowdown; 4 threads
  is slower than 2. Workers/threads A/B still open.
* Owner's own run 30 Oct (results/sections_20261030): measured FOV 76.0 deg (25 cm = 960 px at 32 cm; data sheet 82.1, one
  measurement), framing card Webcam_kalibrasi.json PASS: 20 boxes, spine 57.4 px (narrowest 45.4), margins left 21 % / right 12 %,
  spine width trend -14 % left to right; 2 sections -> about 135 px, 3 sections -> about 203 px. Shelf width / distance for `plan`
  and the position copy (menu 5) not run yet.

## 2026-10-23 - Owner decision: barcode stays OFF for the Sled Bags (recorded by Claude Code)

* Model/runtime upgrade tests 28 Oct (`results/model_upgrade_20261028`, charger on, newer packages only in its `site/` folder, main venv untouched, no config changed):
  detector FP32 OpenVINO 2026.4.0 vs 2026.4.1: same speed (56 ms iGPU) and identical boxes; NNCF INT8 full: 43 ms but outline IoU vs FP32 only 0.84; INT8 with the OBB head (model.23) kept FP32:
  44 ms iGPU / 80 ms CPU (FP32 56 / 176), all 3,025 boxes matched, mean IoU 0.982. OCR on 229 saved spine crops: RapidOCR 3.10.0 = 3.9.2; OpenVINO backend 190-198 ms vs onnxruntime 316-327 ms
  per crop with identical reads (113 REF right, 1 wrong). End-to-end replay, 33 webcam requests each: baseline 11/11 green median 1.38 s; OpenVINO OCR 11/11 median 0.98 s; OpenVINO OCR + INT8-head-FP32
  and newer packages 11/11 median 1.18 s, all within 1.97 s; 0 false green in all three (one run each, replay frames 0.2 s apart). The old note in src/box_ocr.py (OpenVINO OCR slower, 9-10 Oct) did not
  reproduce. NOT adopted: needs a live batch and the owner's OK. Other OCR engines on the server (same crops): docTR CRNN 105, docTR PARSeq (pretrained) 88 with 5 wrong, EasyOCR 4 with 27 wrong: none better.
  Tesseract 12 right / 37 wrong. Server training of YOLO26n/s/m and YOLO11s-OBB (same data and recipe, 60 epochs, single seed; test = 544 frames of the 18-Oct day, never trained on, labels =
  pose templates, not owner-reviewed), mAP50-95 at 960: YOLO26n 0.909, YOLO11s 0.918, YOLO26s 0.924, model A 0.927, YOLO26m 0.933 (mAP50 0.995 for all, saturated). Model B 0.991 is NOT comparable
  (it trained on 18 Oct). YOLO26m is 124 ms vs 49 ms on the laptop iGPU, YOLO26n 24 ms: no architecture clearly beats YOLO26s here. Results in ~/Downloads/exp_arch_compare_20261028 (server, idle).
  LIVE webcam comparison 28-29 Oct (owner calibrated WARN, AC, 2 rounds x 3 combinations x 11 present boxes, every run recalibrated WARN;
  results/model_upgrade_20261028/live_20261028_235516, summary live_compare.py): green 19/22, 18/22, 19/22; within 2 s 10, 8, 7; median 1.99 / 2.17 /
  2.28 s for baseline / OpenVINO OCR / OpenVINO OCR + INT8 head-FP32 + newer packages; 0 green with a field that disagrees with the box. Detector
  73-78 -> 72 -> 60 ms per frame (INT8 consistently faster); OCR per reading 261-334, 262-328, 282-354 ms: the replay speed-up of OpenVINO OCR does not
  hold live on the 2-core i3 (2 OCR workers x 2 threads + detector saturate the CPU). Run-to-run spread (baseline 6 vs 4 within 2 s) is larger than the
  differences: no upgrade proven better live; not adopted. K07 green 1/6, K16 4/6, K21 3/6 (Accuforce REF reads) remain the limiting cases.
  The isolated site had opencv-python-headless (no window functions: crash at the end of each case); moved to site_moved_out. Two runs that overlapped
  on the camera after a stop that did not end the runner loop are in `_invalid_overlap`, the crashed run in `_failed_r1_3_headless_cv2` (excluded).
  DRIVE PHOTOS 29 Oct (results/drive_photos_20261029/summary.md): all 67 JPEGs of the owner's product folder (39 + 28 Duplicates), production
  config, every box read once: 1,577 boxes, 77 two-source (74 iVascular, 3 Terumo), all on the photo's own product, 0 on non-catalog photos;
  Claude's visual spot check 24/24 sizes right (not owner review). Other catalog products only one source (no REF rule, barcode off). Name
  matcher takes "NC Xperience" as Xperience Pro (65 boxes) and "Conqueror II/Epoch" as Conqueror NC Pro (45): name only, never green; stricter
  matching needs the owner's OK. Elutax3 close-up: 0 boxes. Deck "Weekly Report 29 Oct" (Claude Slides, 5 slides, 3 videos) built from these.
  TASKS 1-3 UPDATE 29 Oct (results/tasks_v2_20261029/summary.md): owner verified 16 B. Braun / CHROMA GTINs (drafted by Claude
  from OCR'd GTIN text + REF, verified=0 until the owner's --review). Photos, model B: Task 1 Drive photo PICK 2.75 x 30
  (GTIN text + REF), confusion 6/1/0/56; WhatsApp 1/6/0/42, no box. Task 2 Drive photo PICK 2.75 x 33, 18/8/0/676 (was
  11/15/0/676); WhatsApp not scored (outlines merge). Task 3 live webcam 20-box shelf (62.5 px, WARN): 12/20 green, 0 wrong,
  0/21 absent green; barcode-ON A/B on the 8 misses: 0 decoded, 0 green. Calibration: live CAMERA ANGLE guidance
  (src/box_calib.py guidance(), scripts/kalibrasi_kamera.py draw_guidance(), --ref draws the target shelf), 6 tests,
  638 passed. Deck "Vision Tasks 1-3 Update" (8 slides, 4 videos). Open: close-up stage for barcode brands, size-text
  parse on the task labels, 8 CHROMA GTINs not enrolled, owner review of live crops.
  Second pass, same day: evidence-panel fix (display only, src/box_crops.py): readable() picks the 90/270 turn with
  read_as_is (OCR 180-degree classifier off; with it on, upside-down labels won), barcode_like() shows a located block
  only with >= 8 bars and <= 5.5 spine widths; box_target_evidence passes panel_reader() to panel(); 3 tests, 641 passed.
  Replay of the 20 live recordings with the fix (task3/replay_panelfix_20261029_181337): 14/20 green, 0 on a wrong box;
  the counted result stays live 12/20. Deck now 9 slides: new box x request matrix slide (deck_matrix.py), replay videos,
  camera slide from the two real calibration frames (camera_placement.py). Left: Scoreflex "3.0 mm" still passes as bars.
  BARCODE BARS ONLY 30 Oct (results/barcode_crops_20261029/summary.md): owner asked for the barcode alone, no REF, in
  the verification panel. src/box_crops.py find_barcode (cv2.barcode outline or locate_barcode block, deskewed, trimmed
  to the bars by trim_to_bars: rows repeating one profile, columns inked top to bottom; >= 16 bars; grown at most twice),
  barcode_only; pick_crops and the evidence panel use it (barcode_with_text removed); thin strips drawn taller in the
  panel. Display / aiming only. Outlined: spine sheet 9/21 (9 of 12 with a 1-D code), GTIN evidence 23/29, task photos
  65/86, Drive photos 824/1577; replay of the 20 live recordings 14/20 green, 0 wrong, crops on 8 boxes; videos
  videos/task3_*_barcode.mp4. 644 passed.
  ACCUFORCE PHOTOS 29 Oct (results/accuforce_photos_20261029/summary.md): the 2 Accuforce Drive photos, 70 scored boxes (68 Accuforce), truth =
  printed labels read by Claude (ground_truth.csv, not owner review), every box asked for all 30 sizes and re-read per request (2,100 pairs),
  barcode decoding on (test only): TP 43, FN 25, FP 0, TN 2,032. Barcode 0/68 decoded (~0.5 px per bar). REF from a label-band crop:
  57/68 right, 0 wrong (experiment, not production). Only 3 of 30 Accuforce GTINs verified in the catalog. Deck "Accuforce Photo Test" (5 slides).
* New `docs/ARCHITECTURE_ROADMAP.md` (27 Oct, proposal only, nothing built or tested): target "evidence-ledger" architecture and options per layer
  (close-up second stage, constrained recognizers, calibrated sequential fusion, shelf-level assignment, masks / model-based pose, quantization, sealed test protocol),
  each with the measured problem, cost, risk, evidence needed and priority; arXiv titles checked. The Sled Bag rule of 24 Oct and AGENTS.md rules are kept.
* Live check of the Sled Bag decision, webcam, 24 Oct (`results/live_webcam_sled_20261024`, charger on, gate ON: calibration WARN, sharpness 597, bottom -2.2 % clipped): 11 of 11 present green
  (Sled Bags K01 1.89, K05 1.50, K17 3.78, K03 6.22 s "text + printed date"; K10 green 1.99 s then lost), 4 of 11 within 2 s; 22 live negatives 0 false green (4 Sled Bags with another date one source).
  One batch only; D455 was not connected, so no live D455 check of the rule yet.
* OWNER DECISION 24 Oct (supersedes the "Sled Bags end at TEXT READ" consequence of the barcode-OFF decision): Permanent Sled Bag requests WITH a date may go green on name + the printed date equal to the
  requested date (two sources: `W_DATE`, atom `pd`, `printed_date_agrees` in `src/box_verifier.py`; AGENTS.md rule 1 notes the exception). Unchanged: the strict date gate (`REQUIRED_EXPIRY`, `_date_gate`),
  a request without a date (one source), a wrong date, every sized product. 4 new tests, 632 pass. Replay (`results/weekly_20261023/confusion_sled`, 33 requests per camera): webcam 11 of 11 present
  green (4 Sled Bags "text + printed date" 1.38 / 1.78 / 1.78 / 2.99 s, 7 sized as before), 0 false green of 22 absent (4 Sled Bags with another date: one source); D455 8 of 11 green (4 Sled Bags 9.7 / 6.7 / 1.6 / 2.1 s,
  4 sized; 3 Accuforce one source), 0 false green. RISK to watch: a misread digit can make the date of ANOTHER box equal the requested one (03-10 / 03-12); the date gate needs consistent reads, and the
  negatives with 03-11 / 03-25 / 04-01 / 2030-01-01 stayed one source in both cameras, but only 4 such cases were tested. Live check of the Sled Bags still to do. Slides 4 and 7 of the weekly deck still say "Sled Bags TEXT READ".
* Owner review of the replay batch `logo_ab/pos_on_3/webcam/positives` (owner_review_positives.csv, 24 Oct): all 11 ACCEPT (correct box, outline, sources OK; date OK only for the 4 Sled Bags, N/A otherwise).
  Notes turned into display-only panel fixes (no matching/PICK rule touched): (1) "mm" under the size numerals was cut: `numeral_crop` widens the crop downwards; (2) K06 showed date fragments, K15 a duplicate
  numeral: `pick_number_tiles` shows one crop for the verified diameter and one for the length; (3) Sled Bags: the slot shows the printed date that was read, turned upright (`upright_date`: both turns read with
  the OCR classifier off, `SizeTextReader.read_as_is`; the old slot showed the name crop upside down); sized boxes get an "expiry date" block only when a COMPLETE date was read; (4) Accuforce: "barcode, located (not decoded)" block with
  the REF text and dates beside it, only when the bar-pattern score is >= 0.3 (K07 0.39, K21 0.44 shown; K16 0.14 and K04 0.10 were logo/text and are not shown; the real K16 barcode is too blurred to locate);
  (5) the dark TERUMO logo is no longer the "size label" crop of Accuforce panels (`bright_label_crops`). Replays `results/weekly_20261023/crops_review_fix` (11) and `crops_review_fix2` (5): panels checked by eye.
  628 tests pass. OPEN, needs the owner: the note "barcode buat hijau hanya untuk permanent sled bag ... hanya tanggal" may mean Sled Bags may go green on name + date alone (one source). That would relax the two-source rule and is NOT done.
* Fix: videos in `REVIEW.html` did not play in the browser: the programs write OpenCV mp4v (MPEG-4 part 2), which browsers cannot decode. `scripts/box_target_review.py` now makes an H.264
  copy (`view_browser.mp4`, yuv420p, faststart; imageio-ffmpeg, original kept, falls back to the original if ffmpeg is missing) and links it; new test. Existing pages (the 6 live webcam batches,
  weekly live_d455, live_d455_2, live_webcam_c, confusion_final, confusion/realsense) were patched with `results/weekly_20261023/fix_review_videos.py`. Other older review pages still link mp4v.
* Repeat measurement after both REF fixes, 5 live webcam batches (charger on, gate ON, sharpness 482-526; `live_webcam_20261023_211305/batch_after_fix, batch_final, batch_rep4, batch_rep5`
  and the recorded hands-off run `live_webcam_20261023_221521`): sized boxes green in 33 of 35 requests (K04, K06, K07, K10, K15, K21 5 of 5; K16 3 of 5: its REF is intermittent,
  in the recorded run it was never read, only TEXT READ), 9 of 35 within 2 s. Median green seconds: K15 1.72, K06 1.57, K10 2.08, K21 2.55, K04 2.77, K16 3.11, K07 5.41; single values
  range widely (K06 1.50-7.42, K10 2.00-6.47, K21 2.14-6.16): NO general 1-2 s claim for the webcam live. 4 Sled Bags TEXT READ in all 5 (barcode OFF). Negatives: 0 false green of 22, twice
  (`negatives`, `negatives_final`; the 5-batch and negative runs are not a held-out accuracy test: slots/labels are unreviewed proposals).
* `TEST_LIVE_CALIBRATED.bat <camera> auto` = hands-off recorded run (no key presses; calibration measured without a window). Recorded end to end:
  `results/live_webcam_20261023_221521/00_layar_penuh.mp4` (6.2 min; the desktop of the owner is visible in it, so the video stays local). From an assistant shell call it as `.\TEST_LIVE_CALIBRATED.bat`
  (cmd does not search the current folder here).
* Live webcam, owner's calibrated session `results/live_webcam_20261023_211305` (calibration PASS: sharpness 569, 11 boxes, 66.9 px; the .bat then failed because the runner
  accepts only the master inventory as read-only reference: `--inventory` removed from `TEST_LIVE_CALIBRATED.bat`). Batch with the gate ON (sharpness 499): 6 of 7 sized green; K16 stayed
  at TEXT READ because the REF was read `RM2T20` (7 read as T). Fixes in `src/box_ref.py`: `T` -> 7 in the digit slots of the Terumo rules only (`_DT`), and `6` added to
  `_TERUMO_AMBIGUOUS` (5 read as 6, K07 `DC-RM2612HHW` in 4 of 13 reads: supports 2.5 x 12, never a code). 622 tests pass. Final batch `batch_final` (sharpness 490): 7 of 7 sized green,
  K15 1.34, K06 1.57, K10 2.07, K21 2.14, K07 2.69 (was 7.38), K04 3.26, K16 3.58 s (2 of 7 within 2 s), 4 Sled Bags TEXT READ; `negatives_final`: 0 false green of 22 (18 nothing, 4 one source).
  Not live-verified separately: the two REF fixes were judged on one batch each; owner review PENDING; nothing committed.
* New `TEST_LIVE_CALIBRATED.bat` (ASCII, CRLF; `webcam` or `realsense`): charger check, screen recording from the first line to the end
  (`scripts/rekam_layar.py`, 7 s test OK: 1280 x 720, 55 frames), visible camera calibration (`kalibrasi_kamera.py --min-boxes 11`), then the live
  batch with `--calibrate-first` (gate stays on) all in `results\live_<camera>_<time>\`. The .bat itself was not run end to end yet.
* Live webcam (C930e) test of 23 Oct, charger on: calibration FAILED twice on sharpness (266 and 268, limit 300; box bottoms clipped, `live_webcam`, `live_webcam_b`), so the
  batch `results/weekly_20261023/live_webcam_c` ran WITHOUT `--calibrate-first` (a deliberate, disclosed skip of the framing gate). Result: 7 of 7 sized boxes green (K15 2.09,
  K21 2.79, K06 2.90, K16 3.04, K04 4.74, K07 4.84, K10 5.86 s: slower than the replay, 5 of 7 over 2 s), 4 Sled Bags text read only. 22 live negatives
  (`live_webcam_c_negatives`, `live_negatives_cam.py`): 0 false green, 18 nothing, 4 Sled Bag wrong date one source. Owner review still PENDING.
* Owner decision of 23 Oct: the Sled Bag barcode / DataMatrix stays OFF (`verify.decode_barcodes: false` in the eleven-box profiles). Consequence, by the
  existing two-source rule: Sled Bag name + printed date is one source, so the four dated Sled Bags end at TEXT READ (blue) and are never green;
  this is intended, not a fault. Nothing in the rules changes; the slide question "barcode ON or OFF" is closed as OFF.

## 2026-10-23 - Claude Code: second live D455 batch, 22 live negatives, depth sweep repeated (completed)

* D455 replugged (USB 3.2); C930e still not connected, so no live webcam test. Charger on before/after every trial.
* Live positives, shelf closer than the first batch (Accuforce spines about 60 px, whole boxes, calibration WARN): 4 green again,
  K04 1.46 s, K06 1.48 s, K10 1.92 s, K15 2.80 s (first batch K06 1.03, K15 1.12, K10 2.00, K04 2.42); 7 blue (4 Sled Bags, 3 Accuforce, REF
  unread). `results/weekly_20261023/live_d455_2`.
* **Live negatives: 22 requests for boxes not on the shelf, 0 false green** (18 nothing, 4 Sled Bag wrong date one source), one fresh process
  per request on the real camera, 60 frames, 4 s pause between camera openings (`live_negatives.py`, `live_d455_2_negatives`). Live matrix =
  replay matrix: present 4 / 7 / 0, absent 0 / 4 / 18. Wrong-slot check not repeated (the assistant slots belong to the old framing).
* Depth sweep repeated in one continuous camera session (no dropout): no exposure / gain / emitter / preset setting gives dense depth; best is
  manual 500 us gain 16, median 11 % of a box valid in one frame, 25 % in any of 10 (auto 4 % / 7 %). Environment / device limit; not enabled.
  `grasp_handoff/depth_exposure2.py`.
* REF on the new live framing (spine crop 51 px short side): 14 preprocessing variants read **0 of 60** Accuforce crops, as at 47 px (0 of 90) and
  on the close snapshot; the webcam (C930e) reads it in 69-81 % at about 67 px. Sensor quality, not distance or preprocessing.
* Deck: cover and slides 4 and 7 now say 0 false green in 66 requests (44 replay + 22 live).

## 2026-10-23 - Claude Code: point-cloud hand-off for Leon's GraspGen-X (completed; needs Leon's confirmation)

* Question: in what form do the box coordinates go to GraspGen-X? Answer from the NVIDIA GraspGen / GraspGen-X pages: **not a bounding box**; the
  input is a segmented partial object point cloud (or a scene cloud with per-object labels) plus a gripper name / config; output ranked grasp poses.
* `src/box_grasp.py`: `object_point_cloud` (depth inside the rotated box, shrunk 95 %, 8 cm band around the median depth, up to 2048 points, no
  duplicates, none below 100 valid points), `scene_point_cloud` (stride 4, labels 0 background / 1 target / 2.. neighbours), `save_pointcloud_npz`.
  `write_grasp` writes `grasp_<track>_<time>.npz` beside `grasp.jsonl` on every PICK with valid depth; the JSON line gets `pointcloud`.
* `docs/GRASP_OUTPUT.md`: field table + a "Hand-off to GraspGen-X" section (arrays, units, frame, loading snippet, what stays on Leon's side).
* Tests: +5 in `tests/test_box_grasp.py` (plane, depth band, fewer points, glare / no depth, labels, npz contents). Not validated on the arm.
* Real example `results/weekly_20261023/grasp_handoff/example_grasp_object_pc.npz` (D455, aligned depth, one box chosen by position, NOT a PICK):
  297 points, camera xyz 0.96 m. Depth finding: only about 5 % of spine pixels have depth on the D455 at 0.9 m with every preset
  (Custom / Default / High Density / Medium), merging 90 frames adds nothing, hole filling only interpolates; so the cloud is sparse and
  `depth_valid` is low. Closer camera / Gemini 305 (4-100 cm) / less ambient IR needed before GraspGen-X can be fed reliably.
* Depth exposure sweep (`grasp_handoff/depth_exposure_sweep.txt`): manual exposure 500 us lifts the single-frame valid share of a box 6 % -> 9 %
  (any of 10 frames 12 % -> 33 %), still sparse; the D455 then disconnected from USB (and the C930e is not connected either), so nothing more could be
  run. Live timelines (weekly_20261023/live_d455): K04 2.06 s because the integer diameter "3" is accepted only next to "mm" and was unread in the
  first reading (the rule is deliberately strict; not relaxed). Needs: replug both cameras, close the blinds, repeat the sweep.
* Open for Leon: frame / units / pose format of the GraspGen API (the README does not state them), gripper choice, hand-eye calibration, whether
  he wants the scene cloud, transport (file vs ROS 2 topic vs the ZMQ client).

## 2026-10-23 - Claude Code: skip the dark TERUMO logo crop for Terumo requests (completed; live D455 test running)

* Finding: the detector returns the dark TERUMO logo block as a second size_label of every Accuforce box; gather() read it in every
  orientation. Webcam crops separate cleanly: logo 180 x 55 px, 47-54 mean gray, 5-7% bright pixels; real label 380 x 58 px, 95-100, 35-40%.
* Fix (`bright_label_crops` in `src/box_evidence.py`, switch `verify.skip_dark_label_crops`, on in the four webcam profiles, off for RealSense):
  for Terumo requests drop a crop that is mostly dark ONLY when another crop is clearly bright, never all of them (a dark D455 exposure keeps every
  crop). Pixel selection only.
* Webcam A/B, 3 interleaved runs per arm (charger on): OCR calls per Accuforce reading median 5 -> 4 (mean 5.2 -> 3.8), OCR time 1060 -> 980 ms;
  median green K21 2.59 -> 2.28 s, K07 1.95 -> 1.83 s, K16 1.92 -> 1.89 s, iVascular unchanged; REF share unchanged (15/18 each);
  0 false green of 22 absent requests, decisions identical. Evidence `results/weekly_20261023/logo_ab`.
* Tests: +4 in `tests/test_label_band.py`; full suite **612 passed**. Inventory SHA256 unchanged.
* Live: D455 now sits close to the shelf (the 11 cartons fill the frame, Accuforce spines about 73 px wide, ends of the boxes clipped, REF text
  visible in the snapshot `results/weekly_20261023/live/d455_snapshot_before_live.png`). The Logitech C930e is not connected (only the Integrated
  Camera), so the webcam profile cannot be live-tested. D455 live batch: `results/weekly_20261023/live_d455` (see its REPORT.md).
* **Live D455 result** (charger on before/after every trial, calibration PASS, 11 separate requests, 60 frames each, no negatives in the live run):
  4 green, 0 lost: K06 1.03 s, K15 1.12 s, K10 2.00 s (1.996), K04 2.42 s, all text + REF; K07 / K16 / K21 Accuforce TEXT READ only (REF not read);
  4 Sled Bags TEXT READ 4.0-6.2 s (barcode OFF). Owner decisions PENDING.
* Correction of an earlier remark: the close D455 snapshot (box 68-95 px wide, ends clipped, 13:20) was NOT the framing of the live run: the camera
  had been moved back (whole boxes, Accuforce spine about 47 px). REF experiment on the live frames: 14 preprocessing variants, **0 of 90** crops;
  on the close snapshot the iVascular REFs are read but none of the three Accuforce REFs (and a band variant misread an Angiolite REF 2.5 x 29 as
  2.5 x 22: a wrong REF to watch). So Accuforce REF on the D455 is an optical limit at both framings. Evidence: `ref_experiments/exp_live.json`,
  `snapshot_ref.py`, `live/`.

## 2026-10-23 - Claude Code: Terumo REF from the white label band, D455 Accuforce REF is a pixel limit (completed)

* Request: fix the two remaining problems of the weekly report (Accuforce REF, webcam boxes at or above 2 s).
* D455 Accuforce REF: 7 preprocessing variants (1.5x to 4x, unsharp, CLAHE, both orientations) on 45 real crops per camera: **0 of 45 on the D455**
  (box 50 px wide, REF line about 4 px high), so it is a pixel limit, not a read-order or parser fault. Needs a closer / tighter view (70 px or more
  per box) or another camera. Not changed.
* Webcam: 69 real Accuforce crops, correct REF read **44 of 69 (whole spine 1.5x)** vs **53 of 69 (white label band 1.5x)**, 0 wrong REF in both;
  larger upscales and a one-call band read are worse. New `label_band` + `gather_full_box(..., product=)` in `src/box_evidence.py` (pixel selection
  only, Terumo products, falls back to the whole spine when no product name is read), switch `verify.full_box_label_band` (default off; on in the
  four webcam profiles: webcam_eleven, all_targets, focus, focus_stable; off for RealSense).
* Webcam A/B, 3 interleaved runs per arm: REF in target readings 37/54 -> 44/54 (69% -> 81%); median green K07 2.31 -> 2.06 s, K16 1.91 -> 1.93 s,
  K21 2.82 -> 2.71 s (small, within run-to-run noise of about 1 s); iVascular boxes unchanged; 0 false green of 22 absent requests, decisions identical.
* Final full webcam batch with the shipped profiles (`results/weekly_20261023/confusion_final`, charger on): 7 green (K04 1.28, K06 1.38, K10 1.53,
  K15 1.62, K16 1.99, K07 2.02, K21 2.62 s), 4 Sled Bags blue, **0 false green of 22**, every green on the requested slot. The 2 s boxes are borderline.
* Cause of the remaining delay: one Accuforce reading costs about 6 OCR calls and 0.8-1.2 s (iVascular 1 call): the detector also returns the TERUMO
  logo block as a second size_label and it is read in every orientation. Next, not done: skip that crop. `readings.csv` now ends with `ocr_ms,ocr_calls`.
* Tests: `tests/test_label_band.py` (+5), tentative-outline tests, `test_webcam_apply` follows the new log columns; full suite **608 passed**.
  Evidence: `results/weekly_20261023/ref_experiments`, `band_ab`, `ab_configs`.

## 2026-10-23 - Claude Code: tentative outline for a box without evidence (display fix, completed)

* Problem found in the test photos: when no box has evidence for the request, `select_visible` falls back to the colour-lock box and
  `box_target_view` drew it blue like a candidate (D455 "accuforce 3.5 x 15" blue on the Angiolite; 8 of 22 absent requests ended blue).
* Fix, display only (`src/box_target_view.py`): new `supports_request` (latest reading supports the request, no contradiction, no printed
  date that differs twice, same rule as the candidate filter); a box that does not is drawn grey with status "SEARCHING #n - no evidence for
  the request yet (tentative box)". `visual.tentative_outline: false` restores the old blue. Logs gain `evidence_supported`
  (target_view.jsonl, outline_frames.jsonl). Reading, scheduling, state names and every verification gate are unchanged.
* Tests: 3 new (rules, colour, integration with a dated Sled Bag), full suite **602 passed**. The integration test resets the module global
  `src.box_verifier.REQUIRED_EXPIRY` that `run()` sets (a first version leaked it and broke 5 later tests).
* Same 66 requests replayed before / after (`results/weekly_20261023/confusion` vs `confusion_tentative`, `tentative_before_after.json`):
  decisions identical (webcam 7 green, D455 4 green, 0 false green, 11 of 11 greens on the requested slot). Blue frames on a wrong box:
  absent requests 484 -> 16 (webcam), 434 -> 12 (D455); requests on the shelf 52 -> 8 and 138 -> 7. Cost: blue on the right box appears a
  little later (187 -> 171 and 165 -> 140 frames); 2 D455 requests (no size evidence) now end grey instead of blue.
* Open: owner live check of the new colours; Accuforce REF on the D455 and the 2.4-3.1 s boxes are not changed by this fix.

## 2026-10-23 - Claude Code: weekly report deck (5 slides) and request-level confusion matrix (completed)

* New `scripts/confusion_shelf_requests.py`: per camera, 11 inventory requests on the recorded 11-box shelf (positives) plus 22
  requests that are not on it (12 other size of a shelf product, 4 Sled Bag wrong date, 6 products of other shelves). Fresh process per
  request, 45 processed frames, current code, laptop on the charger (AC at start and end). Output `results/weekly_20261023/confusion`.
* Result, both cameras: **0 false green of 22 absent requests** (4 blue = wrong-date Sled Bag, 18 no match). Webcam: 7 / 11 green
  (all 7 sized boxes, 5 within 2 s), 4 blue (Sled Bags). D455: 4 / 11 green (all within 2 s), 7 blue (4 Sled Bags + 3 Accuforce, REF unreadable).
  Every green outline has its requested box as the best IoU slot (11 of 11; slots are unreviewed assistant proposals, never used for inference).
* Deck "Weekly Report Vision 23 Oct" (Claude Slides, 5 slides: done, speed, confusion, problems, evidence): https://claude.ai/artifact/Ec2r1hi5G28MhBv2cBU3eX.
  Older decks untouched. Replays of recordings that overlap the training data; no live test; owner review of labels/identities PENDING.
* Deck revised the same day to the 15 Oct format (cover, demo video, test photos, confusion matrix with its calculation, problems): demo video
  `results/weekly_20261023/media/demo_model_test.mp4` (6 requests, both cameras, built from the programs own view.mp4; `tools/build_video.py`).
  Added checks: detector-level TP/FP/FN vs the 11 unreviewed slots (5,445 / 0 / 0 per camera, consistency only, `tools/detector_confusion.py`);
  where the unverified blue outline points (`tools/blue_slot.py`): 8 of 22 absent requests end blue on a same-product box (4 Accuforce size,
  4 Sled Bag date) on each camera, and D455 K21 is blue on the Angiolite (another product); never green. Proposed fix, not implemented:
  draw blue only when one source matches the requested size/date.

## 2026-10-23 - Codex: tight numeric retries, powered evidence and Google Slides (code/report completed; live acceptance open)

* Owner confirmed only D455 ready and requested a new Google Slides report with video. D455 SDK/device checks succeeded; AC1, battery100. Two bounded live calibration attempts found10/11 with left/top clipping and correctly stopped before detection. Raw photos/cards/CMD are retained in results/continuation_20261023. Owner is adjusting framing; no new live11-target deadline pass is claimed.
* src/box_spine_read.py now retries located uncertain Angiolite numerals (confidence0.75to existing threshold) using a tight native pixel crop plus white border, at most two per observation. Real retry confidence must still reach0.90; original conflicts remain; retries stay one text source. Merged digits retain the earlier two-column fallback. visual.size_token_retry:false disables only the tight fallback. A broader uncertain-column experiment slowed webcam K15 and remains archived under release_* with exact source snapshots; it was superseded.
* Interleaved webcam K15 OFF/ON/ON/OFF:2.484/2.067/1.892/2.581s. Two trials per setting are diagnostic, not a reliability guarantee. Actual final webcam crop2.5 increased from0.83975to0.90789 without filling a requested number. Final first green1.938101s. D455 K15 still2.088540s; D455 K10 1.655392s.
* scripts/validate_box_targets.py supports --no-window for live calibration and all sequential cases; failure/cancel guards remain. scripts/box_target_review.py shows actual size_retry_* input crops. CLI, native-pixel geometry, confidence, original conflicts and missing-independent-source tests updated. Full suite598passed in36.08s (pytest_token_release.txt; UTF8 copy TEST_RESULTS_20261023.txt).
* Final unchanged-profile powered replays: webcam7/11 VERIFIED,5/11<=2s; D4554/11 VERIFIED,3/11<=2s. Fresh process per target,45frames; all final AC endpoints1. Three wrong-size/swapped-size/date controls:0VERIFIED. All25final/control H264 videos decoded, photos/crops checked, review links validated. Initialization excluded; recordings differ in date/framing/resolution and are not a controlled optical comparison. Evidence: results/continuation_20261023/REVIEW.html, REPORT.md, SUMMARY.csv, final_webcam/REVIEW.html and final_realsense/REVIEW.html.
* Created15editable report slides, local PPTX/HTML companion and four actual replay videos. Automatic review first rejected a calibration-image upload for insufficient payload/destination consent; no workaround used. Owner subsequently explicitly approved the10-file13.2MB package, including calibration/detection photos and OCR crops. Native Google Slides import and nine proof-file uploads then succeeded. Four DRIVE video objects, native MIME, folder parent and15slides verified by readback; all native slide images visually inspected and structural issue checker0issues. Receipts/URLs: google_delivery_final.json. Native video resize via transform produced a bad thumbnail placement; recreating video objects at final fit bounds fixed it. Original imported PPTX retained; local PPTX layout repaired to match.
* Barcode remains OFF, two independent sources and requested-date gates unchanged. Four Sled Bags cannot verify from name/date alone. Master inventory SHA unchanged; owner review PENDING. No physical retrieval, new model training, commits, evidence deletion or permission changes. Shared Claude/Codex tree preserved. Open: full11-box live framing, repeatable<=2s, Accuforce REF detail, Sled second source and owner identity/edge validation.

## 2026-10-22 - Codex: stable model paths, powered replays and native numeric-column retry (completed)

* Owner supplied today's priority list, confirmed charger, then selected existing recordings. D455 SDK found0devices;
  Windows camera list contained only Integrated Camera. Bounded C930e calibration failed to open and correctly
  stopped detection; evidence retained. No new live acceptance, automatic owner decision, commit/upload or deletion.
* Five profiles migrated from results/max_B to models/box_y26_maxB_544x960_openvino_model. BIN hashes identical,
  XML graphs identical apart from friendly names, metadata differs only by export date. Existing models preserved.
* Focused D455 sized requests refresh colour hints every2frames for first15then every10. Date-only Sled requests
  and four webcam profiles retain their prior interval. Interleaved A1/B1/B2/A2 on K03/K10/K15 retained all12trials:
  K15early1.889/1.676vsbaseline4.546/2.249s; K10early2.029/1.986vs2.092/3.328s. K03not improved. Claude's queue
  cancellation/observed-support/date rules preserved. Appearance remains scheduling only.
* K15audit found merged2.529/12.529tokens as well as confidence issues. Native-column probe of the exact reader
  input gives2.5(0.98002)/29(0.99908), about61ms extra. src/box_spine_read.py now retries actual left/right pixels
  only for located merged Angiolite decimals; no string splitting, requested/REF numeric fill, confidence reduction
  or extra source/frame observations. Original conflicts retained. Tests cover wrong values, low confidence, no REF,
  disabled retry and source pixels. visual.size_column_retry:false retains the earlier read path.
* Final current-profile11case replays on AC1: webcam7VERIFIED(4<=2s),4TEXT_READ; D4554VERIFIED(3<=2s),5TEXT_READ,
  2not ready. Remaining greens>2s: WC K07=3.083587,K15=2.403591,K21=3.049161; RS K15=2.148954. No universal<=2s
  claim. All495WC/491RSprocessed frames count11, not identity/edge ground truth. Three final absent/swapped-size/date
  controls0VERIFIED. Barcode OFF per prior instruction; Sled name/date remain unverified. Missing fields stay unknown.
* Evidence results/powered_followup_20261022/REVIEW.html,REPORT/SUMMARY.csv, final per-camera owner review/export,
  25retimed H264 media checks,299valid links, actual native retry crops, model/provenance checks and5767file manifest.
  All61exploratory/final recorded trials retained with frozen phase source snapshots and power; versions not relabelled.
  Full **584passed in45.34s**, focused column73passed. InventorySHA unchanged; owner review stays PENDING.
* Corrected framing advice from native geometry:50.4pxmedian/692pxlongedge in800pxframe; scaling median to70px
  projects962pxheight and clips the spine. Same layout supports about54.7pxmedian with3%vertical margins. ROI does not
  create native pixels. Need layout/orientation/detail-view experiment; not a certified lens distance.
* One environment sample CPU91.2%, availableRAM1.00GB/Balanced plan; not a continuous trace or sole-cause proof.
  Read-only disk audit: result videos present at audit total3.62GB, final free20.18GB(decimal). No backup/deletion.
  OPEN: owner's live tests when ready, stable<=2s across targets, readable independent detail, exact outline/identity
  review and owner-approved storage/commit split. Guide updated; no inventory/source/date/safety relaxation.

## 2026-10-22 - Claude Code: validation of Codex's 21-22 Oct work, D455 read-order fix (completed)

* Owner asked to check Codex's results. Report: `results/codex_validation_20261022/README.md`. Codex's work valid:
  569 passed, inventory unchanged, gates unchanged in all configs, every green two sources, report matches logs.
* D455 delay was read order, not OCR: queued crops of other boxes ran before the target's second read, and
  `focused_order` dropped a target with an actual supporting reading when its colour hint was low (K10 0.66).
  Fixes (scheduling only): `OcrWorker.keep_only` + `visual.drop_stale_reads` (scripts/test_webcam_box.py);
  `focused_order` keeps an observed, not-contradicted box regardless of hint unless its printed date differed twice
  (src/box_visual_read.py). Three new tests; 572 passed.
* Owner D455 recording, 11 boxes x 9 batches: K04 4.57 -> 1.38, K06 5.10 -> 1.10, K10 5.18 -> 1.91,
  K15 3.73 -> 2.00 s (best final run; other final 1.13-2.69 s); Sled text read 4.3-5.3 -> 2.0-2.7 s except K03
  (slower, 6.1-6.3 s). All greens text + REF, 0 losses, same statuses; 7 negative replays 0 VERIFIED.
* Open for owner: barcode OFF profiles cannot verify Sled Bags; Accuforce REF unreadable on D455; early colour hint
  picks the wrong box; profiles load the model from results/; disk 91 % full; large uncommitted tree.

## 2026-10-22 - Codex: owner D455 eleven-carton review and sequential live proof (completed)

* Inspected owner085253 session: same D4551280x800 profile, calibration PASS11boxes, sharp447,
  no clipped ends; original raw photo hash matches card. Original Angiolite4x19 first live green
  4.615290s, text+REF, not <=2s. Original capture power not logged; missing/ambiguous detail fields retained.
* `scripts/validate_box_targets.py` now supports --live/--camera/--calibrate-first, infers the profile
  backend instead of hardcoded webcam, and uses profile request IDs for11separate fresh processes.
  Calibration failure/cancel stops launch; each bounded case saves raw/view videos/timestamps,
  photos, actual reader inputs/crops, CMD, text/green timing, count diagnostics and owner-PENDING review.
  Changed target/reset timer cannot pass deadline eligibility. Live resume/overwrite rejected.
* Fixed transparent focused header: font widths fit viewport; a single glyph mask and dilated halo
  avoid current OpenCV thickness-dependent glyph advances that made black/white text diverge.
  Native source/OCR geometry, model, independent-source/date/confidence/inventory rules unchanged.
* Two fresh11target D455replay batches retained. Final:4VERIFIED(K04,K06,K10,K15),5TEXT_READ,
  2not consistently ready(K16,K21), zero green<=2s; first greens4.574356/5.098546/5.178373/3.728333s.
  All power endpoints AC1. Every492final processed frame detects11, and all match11unreviewed
  assistant source-spine proposals at IoU>=.5; this is diagnostic, not owner-approved edge/identity GT.
  Two bounded absent-date/Angiolite-size controls produce zero VERIFIED. No new live capture by Codex.
* Evidence `results/eleven_owner_20261022/REVIEW.html`, `batch_final/REVIEW.html`, REPORT/SUMMARY.csv,
  both batch CMD/results, original source/card links,13timed H264 review videos, photos/crops,
  spatial/media checks, source snapshots and manifest. Owner review/export stays PENDING.
  A summary-only reset guard followed trials; all inference/model/source hashes unchanged and
  re-summarizing all11 gives identical statuses/times; exact wrapper diff/both versions retained.
* Full handover suite **569passed in33.87s**; earlier568/567 suites and initial missing-basetemp
  parent setup errors retained/not treated as pipeline failure. Actual prepare-only CLI checks for
  both live camera workflows succeed without opening cameras. Guide has both runnable commands.
  OPEN: owner's sequential live run/edge review, clearer second-source print and <=2s acquisition.
  No inventory edits, physical retrieval, new training/classes, commits or uploads.

## 2026-10-22 - Codex: transparent focused header and calibration-first camera launch (completed)

* Owner confirms all11outlines/readselectedtarget,requests transparent top and calibration before detection
  for both cameras. Focused renderer now82%source/18%dark overlay with outlined text,retaining native viewport
  and source/OCRpixels. No extraopaque90pxbar; `visual.transparent_header:false` retains previous header.
* `scripts/run_target.py --calibrate-first` launches same isolated config/model/ROI/expectedcount calibration
  before fresh detection. PASS/WARNcontinues;FAIL/cancel/nonzero/missing/invalidcard stops. WARN remains image
  advice,notidentityspeedapproval. Auto sessionname and calibration/outputs avoid oldv3overwriteerrors;
  `cmd_calibration.txt` andsession.jsonretain result. Recorded--source rejects livecalibration before output.
* New `config/box_pipeline_config_webcam_eleven.yaml` adds the same11requestmenu/showall/count/barcodeOFF as
  RSeleven profile,retaining webcammodel/settings. Both updatedcommands/guidance in `docs/REALSENSE_ELEVEN.md`.
  Rawgeometry/identity/source/date/confidence/model rules unchanged; masterinventoryunchanged,no commits/uploads.
* UIproof `results/transparent_calibration_20261022/REVIEW.html`,REPORT.md: native historical before/afterPNG
  forWC11/RSsingle,sourcehashes/blending/viewportschecked. Two bounded20frame actual UIreplays with annotated/
  browservideos,pairedphotos/OCRinputs/CMD; no new live calibration or timingcertificate. Workflow tests check
  bothcameras/configROIcount/evidencerouting/successordering/cancelfailure/missingcard/replayguard.
* Focused75pass; finalfull **561passed in35.32s**. Retained firstfull3failures from old90pxoutline-testoffset;
  testnowcompares identical nativeviewport/headerbackgrounds to retain inside-carton ink/sourcegeometry assertion.
  OwnerPENDING. OPEN: user's live camera positioning/calibration and actual11carton detection/latencyvalidation.

## 2026-10-22 - Codex: faster RealSense OCR and eleven-carton target view (completed; live D455shelf validation open)

* Owner requests further RealSense optimization and11boxversion,barcode/QRomitted. Small native date-token
  region retry in `src/box_target_evidence.py` reduces fresh RS011727recorded textread baseline2.702227s to
  **1.873389/1.963103/1.621588s** in3poweredprocesses. Token geometry only selects pixels; actual OCR supplies
  date at unchanged confidence; both orientations remain one frame/source. Whole-spine fallback retained.
  No VERIFIEDclaim for Sledname/datealone; `visual.date_region_retry:false` retains baseline acquisition.
* `scripts/run_target.py --show-all --expected11` and new
  `config/box_pipeline_config_realsense_eleven.yaml`: D4551280x800@30,existingY26,barcodeOFF,all visible detections
  drawn neutrally,selectedtargetrefined/read,observed/expectedcount never caps predictions. Focused view exports
  `shelf_detections.jsonl`. Eleven dated/sized reference requests numbered from inventorycopy forCMDselection;
  menu requests never assign trackidentity. Default choice targets one box for speed; optional layout question
  had no response,assumption stated. Counts/context are not verified identities or owner-accepted boundaries.
* New eleven-target replay uses existing **webcam-origin1920x1080**shelfvideo,not actualD455shelf footage.
  Separate replay config explicitly preserves source camera.11/11trials45frameseach:7VERIFIEDatend,text+REF,
  zero laterlosses;4SledTEXTREADonly. FirstgreensK04=1.339119,K06=1.349824,K10=1.994209;other4greens2.188-3.598s.
  Sledtextread1.339/1.476/2.909/3.073s. Wrongdate2029-03-11/wrongsizeAngio4x24controls zeroVERIFIED.
  Seventeen total fresh trials retained with source/runtime/model/catalogue hashes and power; no all-box<=2sclaim.
* All13shelf/controlcases11detections45/45each; separate one-to-oneIoU>=.5diagnostic matches all11previous
  assistant-proposed source spines in585/585frames. References remainunreviewed and never enter inference.
  Media checks decode17timedH264videos/689casePNGs. `results/realsense_eleven_20261022/REVIEW.html`,REPORT.md,
  `owner_review/REVIEW.html`(11separatechoices/CSVJSON),allCMD/photos/readerinputs/crops/timings/spatialdiagnostics,
  source snapshots andmanifest. Full **552passed in32.51s**; no threshold/model/classes/inventorychanges.
* Guide `docs/REALSENSE_ELEVEN.md` plus single-camera link: detection/calibrationCMD,menu,reset and limits.
  OwnerPENDING,no physicalretrieval/commits/uploads. OPEN: actualD455fullshelfcalibration/recording,live timings,
  remaining>2sboxes andowner edge/identityreview. Full-field completion remains separate from text/VERIFIED.

## 2026-10-22 - Codex: explicit focused OCR/REF mode without barcode/QR decoding (completed)

* Owner asks to ignore barcode/QR. `scripts/run_target.py --no-barcode` sets session-only
  `verify.decode_barcodes:false` for either camera and records it in metadata/CMD; original profiles untouched.
  `src/box_evidence.py`, `src/box_spine_read.py`, `src/box_target_evidence.py` skip decoders on fast/full paths.
  Export skips barcode location/candidate crops; `src/box_crops.py` hides disabled barcode tile. OCR/REF/GTINtext,
  actual crops/video/photos/CMD retained; no source/date/confidence/identity/outline/model thresholds changed.
* Focused display logs TEXT_READY and shows TEXT READ for repeated correct-date text without an independent
  identity source. Sledname/datealone remains blue/unverified. Printed size+REFstillverifies(test). When no code
  date exists and no confident text date is found, try actual180degreeOCRinput immediately; both orientations
  remain one frame/read/source and actualinputs/tokens are exported. Existing periodic full/detail reader retained.
* Eight recorded fresh-process trials retained(initial/final45frameseach). Final disabled mode textready:
  webcam1.097761s,RS2.611693s(initialRS4.021598s); neither greens. Wrong requested2029-03-11nevertextready/green.
  DefaultcodeONcontrol green1.151795s,barcode+text; initialdefaultcontrolnotverified,retained. SourceRS011727video
  predates horizontal20cmphoto; no new live20cm/25cm or universal<=2sclaim. Source/phase hashes retained.
* Focused82pass; full **547passed in46.20s**. Tests check disabled decoders across fast/full paths, source profile
  isolation, unchanged independent-source rules, no locator/crops, real orientation retry with no read inflation.
  Proof `results/no_barcode_20261022/REVIEW.html`,REPORT.md: all outcomes,actual photos/reader crops/CMD,timedH264
  videos,source snapshots/hashes,media/manifest checks. Updated single-camera guide and directCMD option.
* Masterinventoryunchanged,no commits/uploads/retrieval. OwnerPENDING. OPEN: live OCRtiming on currenthorizontal
  view; RSrecordedtextstill>2s; SledcannotbeVERIFIEDfromname/datealoneunderexistingindependentsourcerule.

## 2026-10-22 - Codex: owner 20cm RealSense calibration review (completed diagnostic; code still unreadable)

* New `realsense_20cm_20261022_v1`02:05:34original1280x800photo hash matches card. One horizontal carton,
  width68.8px,globalsharp958,shift0.87px,scenechange5.5%WARN. Name/date OCR0.99983/0.99990(native regions),
  productionspine0.99972/0.99988; observeddate2029-03-24. Globalsharp755to958 does not prove improved codefocus.
* Thirteen bounded fullphoto/label/code1x2x3x4x/productionspine probes all zero validGS1. NativeDataMatrix
  remains unresolved,smaller than prior16cmphoto. No VERIFIED/<=2sclaim from this still or borrowed code.
* Evidence `results/realsense_20cm_review_20261022/REVIEW.html`,REPORT.md,originalhash/OCR/decodeJSON,CMD,
  native/4xnearestcrops,normalproductionwarp,manifest. Prior16cmevidence unchanged. Directmedia/hash/outcome
  assertions; production/model/options/tests unchanged,prior539passapplicable. No inventorychanges/commits/uploads.
  OPEN:25cmcomparison with nativecodeevaluation,clear second source,and fresh actual green timing; ownerPENDING.

## 2026-10-22 - Codex: RealSense horizontal detail-focus audit (completed diagnostic; physical distance sweep open)

* New owner `realsense_detail_20261022_v3` original1280x800photo/hash matches01:26:37card. Horizontal carton
  improves label size; nameOCR0.96023(nativepatch)/0.98493(productionspine),printed2029-03-24at0.99996.
  Ten bounded decode probes(fullphoto/label/code1x2x3x/productionspine) all zero validGS1; no VERIFIED claim.
  Native code remains blurred. Global central-half sharpness755 does not certify the local code; shift0.55px,
  moving7.4%WARN cannot identify a unique optical/exposure cause from one still. Card's second detection is
  a background bottle-label region,not another real carton. Native crops/4xnearest diagnostic zooms retained.
* Read-only connected D455RGBoptions: no focus control,USB3.2,AE/AWB1,exposure156,gain64,sharpness50 at probe
  time,not photo metadata. No stream opened or settings changed. SDK sandbox Windowsknownfolderlookupfailed;
  outer-context read-only probe succeeded. Manufacturer D400 datasheet3.6.3/table3-19supports fixed RGB focus.
  Do not confuse depthMinZ with RGBfocusdistance or promise an unmeasured minimum/workingdistance.
* Evidence `results/realsense_focus_20261022/REVIEW.html`,REPORT.md,sourcehash/nativeOCR/decode outcomes,
  source crops and device-option transcripts. Assertions check ten failures/no focuscontrol; original/input
  and masterinventory hashes retained. Production/tests/model unchanged; prior suite539pass remains applicable.
  Guide adds stepwise retreat/light/nativecode comparison. Owner subsequently reports lens-label distance16cm
  for this photo(user estimate,not SDKdepthmeasurement). Proposed20/25/30cmcomparisons are experiments,not
  a certified RGBfocusrange; increasing distance also reduces codepixels,so evaluate actual decode.
  OPEN: measured physical distance sweep,new sharper same-box code capture and fresh green<=2s live trial.
  No identity/source/date relaxation,inventory changes,commits or uploads; owner decisionsPENDING.

## 2026-10-22 - Codex: Sled Bag identity acquisition below two seconds in recorded webcam trials (completed; live/RS limits open)

* Owner requests faster green verification with current outline fixes. `src/box_target_evidence.py` now reads
  the complete spine once for NO_SIZE requests (currently Sled Bag) instead of several size-label orientations
  plus tiled spine OCR. Actual name/date tokens and decoded original-spine code feed unchanged verifier gates.
  Every fourth attempt/post-verification detail search uses the full reader; unreadable names fall back.
  Sized products and all confidence/date/source/tracking/outline/model rules remain unchanged.
* Three fresh-process powered webcam replays first rendered green in **1.306422/1.058592/1.135472 seconds**,
  barcode+text, correct Sled2029-03-24, no later loss in45processed frames each. Old acquisition baseline on
  identical recording NOT VERIFIED during its45frames; retained, not omitted. Earlier successful runs2.46-2.48s.
  Wrong-date2029-03-11control zero green. Latest owner RS010340recording selected at0.758s but remained
  CHECKING without readable independent code. Never report that selection time as green verification.
* Six new tests: one-pass observed independent sources, single-source candidate, observed name/code conflict,
  periodic full fallback, post-verification full detail search and low-confidence date rejection. Focused45pass;
  full **539passed in36.51s**. `visual.fast_no_size_spine:false` reproduces prior acquisition path.
* Evidence `results/target_speed_20261022/REVIEW.html`,REPORT.md: all6trials, actual green photos, original
  camera photos, retimed H264 videos, OCR/code crops/tokens, CMD/state/render timing, power and input/runtime/model
  hashes, source snapshots and media checks. Owner PENDING, master inventory hash unchanged; no commits/uploads.
  Updated `docs/SINGLE_BOX_CAMERAS.md` CMD/restart guidance. OPEN: owner's live timing/outline validation,
  sharp same-carton RS code view; no universal<=2s, complete-detail or physical retrieval certification.

## 2026-10-22 - Codex: tighter visible carton boundaries (completed display fix; identity/timing limits retained)

* Owner requests no top/bottom outline overhang. `src/box_target_view.py` now refines and stabilizes selected
  blue CHECKING targets as well as verified ones. Previously D455 pending targets kept the raw detector polygon.
  Source geometry/OCR/identity rules unchanged; pending-target integration test checks continued reading,
  unchanged raw pixels/polygon/history and no identity upgrade while the display corrects.
* `src/box_outline.py`: allow supported inward end correction with bounded70%area floor; former95%floor rejected
  valid shortening. Three rotated regressions fail before/pass after. Side/end continuity,neighbour,frame and
  maximum-expansion guards retained. New fixed-pixel inset keeps the2pxAAstroke3sourcepixels inside estimated
  boundaries,also used by calibration display; raw calibration metrics preserved. Known-boundary180angle probe:
  3pxinset zero leaking angles;2.5px leaked at49. Camera outline references remain unreviewed,not ground truth.
* Same-frame before/after24samples per webcam/RSsource: target found24/24each. Proof full-target crops and3x
  top/bottom patches in `results/outline_edges_20261022/REVIEW.html`. D455before uses previous raw pending
  geometry; webcambefore previous helper. No camera-code training/model bytes changed.
* Four fresh recorded replays plus three follow-ups retain all outcomes. Initial marginal-code webcam updated
  run NOT VERIFIED; separate repeat green2.460241s,barcode+text. Clear-code positive green2.525996s,barcode;
  clear wrong-date2029-03-11zero green. Both RSupdated/wrong-date runs remain unverified because independent
  code absent. Webcamwrong-datealsozero green. Do not hide initial failure or claim consistent/<=2sacquisition.
* Initial100framegeometry runs: webcam97held frames,RS88held frames after acquisition; held means display
  position only. Motion/occlusion/loss/neighbour safety tests still pass. Focused58pass; full **533passed in33.82s**.
  AC sampled connected. All input/runtime/model/catalogue hashes checked; inventories copied,master unchanged.
* Evidence root includes same-frame comparisons,top/bottom zooms,actual-output videos/photos/reader crops,CMD,
  regression and full-suite logs,all replay outcomes,source snapshots/hashes. Guide updated. Owner validation
  PENDING; no retrieval authorization,source/date/confidence relaxation,commits or uploads. OPEN: owner checks
  actual carton boundaries; no perfect/universal boundary claim for unclear/occluded/clipped ends; same-box
  readable independent codes and <=2sidentity remain separate unfinished requirements. Restart running apps.

## 2026-10-22 - Codex: webcam/RealSense single-carton audit and workflow fixes (completed; RealSense code readability open)

* Owner sessions webcam233250 and RealSense234524 end normally. Webcam first displayed green2.477984s,
  barcode+text; RealSense no green. Actual recorded delivery20.059/29.964FPS. Do not mistake camera FPS for
  detector/display speed or green latency. Webcam calibration photo is a different dated carton from its test
  recording; observations remain tied to each original input, never transferred between them.
* Calibration incorrectly required3boxes during a single-carton test. `src/box_calib.py` and
  `scripts/kalibrasi_kamera.py` now accept explicit `--min-boxes 1`, default3preserved, all other image checks
  unchanged. Shared validated `--roi x1,y1,x2,y2` in calibration and `scripts/run_target.py`, saved in provenance
  and forwarded to verified child. Region selects original-coordinate detection centres; no pixel enlargement or
  identity observations. Tests preserve raw pixels/default checks, validate regions and check command forwarding.
* Same-pixel detector diagnostic,16sampled D455 frames: v4target-region hits12/16,30outside-region detections;
  existingY26candidate16/16,zerooutside. Webcam v4outside33vsY26zero. Regions are assistant proposals,not owner
  accepted boundary labels or unseen-scene ground truth. Separate profile
  `config/box_pipeline_config_realsense_single.yaml` uses existingY26weights; generalRSprofile retained.
  Offline original-photo screening with single count: webcamPASS,RSWARN(scenechange5.6%). No new calibration
  capture or full-outline precision approval claimed. No training/class/model-byte changes.
* Four fresh-state AC replays (copied inventories,input/model/catalogue/runtime hashes checked): webcam
  green2.484198s,barcode+text; RSv4 and RSY26no green; wrong-dateRSY26control2029-03-11zero green.
  Native-code crop probe288RSframes produces0validGS1. Connected SDK read-only probe:D455,USB3.2,max
  advertisedcolour1280x800. Agent sandbox SDK context failed Windows known-folder lookup; authorized outer-context
  read-only probe/live test worked. This is not an error in the owner's original normal-exit CMD.
* New bounded liveRSY26test60processed frames,236actual frames/7.847s,29.947FPS,normalexit,one selected track;
  product and consistent printed date2029-03-24read,REF/GTIN/barcode absent,correctlyCHECKING. No retrieval authorized.
  Full suite **525passed in34.15s**,focused29pass. Power at reportAC1/battery88%,not a continuous power trace.
* Evidence `results/dual_camera_fix_20261021/REVIEW.html` and `REPORT.md`: comparison images,5retimedH264videos,
  170decodedcasePNGs,original-camera photos,actual reader crops,CMD,state/timing/SDK/source checks,snapshots/hashes.
  Updated CMD guide `docs/SINGLE_BOX_CAMERAS.md`,linked from camera/calibration docs. Owner decisionsPENDING,
  masterinventoryunchanged,no source/date/confidence relaxation,commits or uploads. OPEN: larger/sharper same-box
  D455name/date/code view,owner boundary validation,and new powered two-source <=2s test. Webcam also still>2s.

## 2026-10-21 - Codex: new Sled detail v1 and decoded-date scheduling fix (verified replay; source/timing acceptance open)

* New owner calibration22:52:46 `sled_detail_20261021_v1`: WARN,1920x1080,median box width169px,sharpness791,
  still0.74px,roll0.1deg. Original hash matches card. Four distinct native DataMatrix codes now decode GTIN08714729896845:
  left1 expiry2029-03-12/LOT39546541; left2 2029-03-10/39525412; left3 2029-03-24/39500350; left4 2029-04-26/39718940.
  Separate printed-date OCR agrees4/4,confidence>0.9999,unchanged0.90threshold. Production-warp crops also decode4/4.
  Ends and upper product names are clipped: not a full-box outline acceptance photo. Old reference data never injected.
* New actual close-view camera recording:201frames/10.035s,MJPG1920x1080,19.930FPS,no recorder drops. Battery72to71%,
  AC=0. Baseline four fresh-process replays: K01/K05 machine green2.457/2.290s; K03/K17 not acquired. Source snapshots
  retained under `results/sled_detail_verify_20261021_v1/batch`.
* Narrow fix `src/box_visual_read.py`: focused date scheduling used only OCR date history, so a supported wrong-date
  barcode sibling could monopolize reads. Include actual decoded barcode expiry in each recent reading's scheduling
  dates; still require two observations before deprioritizing. No tracker observation injection or verifier/date/source
  threshold changes. Semantic regression fails before,passes after;16focused tests pass. Full suite **521passed in32.41s**.
* Same recording after fix, fresh state per target: all4 machine green,zero later losses. First rendered green:
  K01 2.248171s,K03 2.877435s,K05 2.152932s,K17 2.926072s. All on battery/all>2s; no1-2s or powered live claim.
  Wrong absent date2029-03-11 after fix zero green over74processed frames. Machine source is **barcode only** under
  pre-existing GS1 score2 policy; separate date OCR diagnostic is not injected. Strict two independent product-source
  and physical retrieval acceptance remains incomplete because product-name text is clipped. No PICK authorization.
* Evidence report `results/sled_detail_verify_20261021_v1/REPORT.md`; current owner review
  `batch_scheduler_fixed/REVIEW.html`,code/date crops,actual reader inputs,original calibration and new video,CMD,
  retimed H264 videos,state/timing checks,source snapshots/hashes. Owner choices PENDING,inventory unchanged,no commits/uploads.
  OPEN: same-carton complete product name plus independent code (one box horizontally can use wider frame),full ends
  for outline validation,and new powered live latency. No model training or catalogue changes needed for this fix.

## 2026-10-21 - Codex: Sled Bag continuation (diagnostic complete; closer label acquisition required)

* Fresh bounded original-camera sample `results/sled_barcode_ac_20261021/continue_222246`: 61 actual frames over
  about 3 s, MJPG1920x1080, measured20.060FPS, zero recorder drops. Capture and four replay power samples AC=1,
  battery100%; later final evidence check AC=0/battery99%. No continuous power trace. Owner confirms their preview
  also shows eleven boxes: the source views agree, but this is still not a closer label acquisition.
* Four fresh-process dated Sled Bag replays K01/K03/K05/K17 completed, zero VERIFIED (17/21/22/21 processed frames).
  Short-take final exports contain product text, expiry unknown, no REF/GTIN. Do not transfer date observations from
  earlier longer recordings to this take. Bounded original-pixel DataMatrix diagnostic: 63 images (61 video frames
  plus first/last lossless photos),1512 decoder calls,zero valid GS1 observations. No catalogue/reference borrowing.
* Preserved four browser H264 videos retimed to processing timestamps,40 decoded case PNGs,actual OCR/code crops,
  CMD logs,unique owner-review batch id,source snapshots/hashes,original view and 4x diagnostic display. All owner
  decisions PENDING. Review `continue_222246/batch/REVIEW.html`; report `continue_222246/REPORT.md`.
* Full suite **518 passed in33.57s** with fresh workspace --basetemp; one cache-write warning. Initial default-temp
  run had71 fixture setup errors due to Windows access denied outside workspace, retained separately; no production
  code change to bypass tests. Inventory SHA256 unchanged. No model/gate/source/date changes,commits or uploads.
  OPEN: physically bring one same-carton label closer (start2029-03-24); name/date/DataMatrix sharp together,
  whole carton length not required. Then new two-source/date validation and fresh 1-2s latency. No Sled timing pass.

## 2026-10-21 - Codex: ready close-up attempt and DirectShow codec correction (completed fix; close-up still unresolved)

* Owner confirms close-up ready. New bounded capture `results/sled_barcode_ac_20261021/closeup_210417` saved
  227 frames, no decoded codes, AC=1/98%; viewed last original still shows eleven-carton shelf. Investigate actual
  video device identity before asking for another adjustment. DirectShow identifies the external device as Logitech
  Webcam C930e; named-device capture still shows eleven boxes. Runtime camera reports YUY2 despite requested MJPG,
  measured5.007FPS. Reapplying FOURCC after size/FPS in an isolated probe produces MJPG at measured20.131FPS.
  Narrow fix: reapply requested FOURCC after size/FPS for DirectShow in `src/box_camera.py`. Regression fails before
  and passes after. Camera tests14passed; full suite **518 passed in40.46s**. RealSense/MSMF path unchanged.
* Normal `open_camera` verification after the fix: MJPG, 1920x1080, **19.897 measured FPS**, 100 frames read/written,
  zero queue drops, AC=1/battery100%. New short recording still shows all11 cartons. New-format positive replay
  Angiolite4x19 first green **2.369s** (source2.081), text+REF, no later loss over32frames; absent4x24 zero VERIFIED
  over34frames. Do not claim the camera-FPS improvement itself achieves 1–2s VERIFIED or transfer the prior1.706s.
* Owner confirms "Ya, Logitech C930e ini". A 120s interactive preview with new codec received no Enter, so zero
  recording frames; this is explicitly not a close-up acceptance test. Avoid further blind repeated captures.
* Evidence `results/sled_barcode_ac_20261021/camera_audit/REPORT.md`: original/named/latest source photos, new
  camera-throughput recording, timestamp logs, before/after codec properties, driver modes, positive/negative CMD,
  state checks, source snapshots and hashes. `docs/TARGET_CAMERAS.md` updated. No source/date/confidence/inventory
  or model changes, commits or uploads. OPEN: a genuinely closer original-camera label view, then four-date
  two-source validation and new live latency. A selected outline/panel crop alone does not enlarge camera detail.

## 2026-10-21 - Codex: Sled Bag second-source recovery and AC recheck (diagnostics complete; actual close-up pending)

* Owner requests improving four dated Sled Bags and checking charging. Windows initially AC=1, charging flag 8,
  54%; later sampled 81% on AC. Six fresh-process AC replays of the same calibrated recording: four Sled Bags
  K01/K03/K05/K17 still NOT VERIFIED; K10 Angiolite4x19 **1.706 s** (both clock bounds <=2), K15 2.5x29 **3.437 s**.
  Both positives text+REF, no later losses. Battery baseline was 4.410/13.728 s. These are recorded rendered-frame
  times excluding startup, not live monitor/universal timing. Charger does not supply a missing barcode source.
* Original-pixel DataMatrix diagnosis bypasses perspective resampling: three lossless photos + all127 video frames,
  **130 images, 34,980 bounded decode calls**, local candidate crops and non-generative scaling/binarization:
  **zero valid GS1 observations**. No catalogue-derived values. No extra retries enabled in production without
  demonstrated recovery. Older clearer reference image decodes GTIN08714729896845 / expiry2029-03-24 / LOT39500350;
  this is a separate decoder control and never supplies evidence for a current webcam box or another date.
* Owner replies "Bisa, saya atur sekarang" to closer-view request. A subsequent bounded interactive camera capture
  saved **227 raw frames / ~45s, 5.014FPS, no drops, zero code observations, AC=1 throughout samples**. Viewed last
  original photo still shows all11 boxes at shelf distance: not a valid close-up acceptance test. Readiness question
  pending; do not treat the offer to adjust as proof that adjustment is complete or repeatedly capture blindly.
* Evidence `results/sled_barcode_ac_20261021/REPORT.md`, `ac_batch/REVIEW.html` (six AC cases with CMD, original/
  retimed H264 videos, photos and actual OCR crops), probe/native crops, reference decoder control, power records,
  attempted-close-up raw video/timing/first+last photos, checks and manifest. Six videos /352 case PNGs decode;
  static review links and pinned input hashes checked. Every owner decision PENDING. Full suite **517 passed in45.57s**.
* No production/model/threshold/inventory/catalogue changes, commits or uploads. Master inventory unchanged at
  SHA256 `01253e7d08a3f967a4dbd4465e31070ca6ac7fc1cf125f2de586a36f94edc3a3`.
  OPEN: actual closer same-box name/date/DataMatrix view and two-source verification, then each of four dates.

## 2026-10-21 - Codex: eleven-box detection after calibration v2 (completed; owner/live AC acceptance pending)

* Owner requests testing the eleven boxes now in calibration. New live webcam recording with the unchanged
  all_targets config: **127 actual frames / ~25 s, 1920x1080, measured 5.016 FPS** (20 requested), on battery.
  Initial/final detected shelf position differs from v2 by **0.2 px**, median widths 66.8/67.0 px. Raw frame/timing
  logs preserved. Device identity is still not proved by index; no synthetic/repeated stills used as live evidence.
* Fresh process/tracker per inventory request, 11/11 finished, **7 VERIFIED at end, zero later losses**: K04, K06,
  K07, K10, K15, K16, K21, all text+REF. **4 not VERIFIED**: K01/K03/K05/K17, each Sled Bag's correct printed date
  read, but no independent REF/barcode. No field/inventory borrowing or confidence/source/date relaxation.
  All trials on AC=0: recorded first greens 3.060–13.728 s are diagnostic, cannot certify the 1–2 s goal. Full
  field completion remains false. Three 100-frame absent-size/wrong-date controls: **zero false VERIFIED**.
* Readability bottleneck beyond battery: K15's initial actual `2.5` token confidence **0.83975 < 0.90**; REF and
  length readable, diameter text rejected until a later observation. Do not imply charger alone solves the delay.
  Sampled hard GS1 read of 33 actual spatial crops (first/middle/last frames): zero codes, diagnostic only.
* Evidence: `results/calibrated_eleven_20261021/REPORT.md`, `batch/REVIEW.html` (11 owner cards/export), new raw
  recording/retimed H.264, per-case CMD/photos/actual OCR crops, three negative videos, framing measurements,
  nullable fields, source snapshots/hashes, `checks.json`, `LATENCY_DIAGNOSIS.md`, source provenance and manifest.
  The raw frames are new, not trained on; physical scene/products previously seen, not an unseen-scene accuracy test.
  Existing runner has a generic overlap note in inputs.json; SOURCE_PROVENANCE.json records the actual situation.
* All 11 videos and **669 case images** decode; retimed capture/controls decode; static review links pass. Spatial
  comparisons show no proposal warning, but the assistant map is unreviewed and never enters inference. All owner
  decisions PENDING. **517 passed in 33.03 s**. Inventory SHA256 unchanged
  `01253e7d08a3f967a4dbd4465e31070ca6ac7fc1cf125f2de586a36f94edc3a3`. No production code changes, commits or uploads.
* OPEN: owner validates full edges/identities; four dated Sled boxes need closer readable independent codes; improve
  small-label focus/lighting, particularly Angiolite 2.5, and repeat live timing on AC. No universal/all-field 2 s claim.

## 2026-10-21 - Codex: transparent live calibration panel (completed)

* Owner requests transparency for the live calibration status panel. `scripts/kalibrasi_kamera.py` now overlays
  the live panel with 18% dark background / 82% source image, with outlined text. Live viewport retains the camera
  dimensions. Saved calibration photos retain their separate header; raw pixels/measurement/identity gates unchanged.
* Offline preview and pixel checks: `results/calibration_panel_20261021/transparent_preview.png`,
  `preview_checks.json`. Source frame unchanged, full-frame dimensions retained, background blending checked.
  Full suite **517 passed in 42.00 s** (`pytest_cmd.txt`). No new live camera session, commits or uploads.
  An already-running calibration process must be closed and restarted to load the updated drawing code.

## 2026-10-21 - Codex: calibration framing and lower-outline audit (completed; fresh live calibration pending)

* Owner reports uneven lower outlines and a large apparent framing difference. Reproduced a display-only bug:
  padded-ROI false end outside the image rejected the whole polygon, cancelling a valid opposite-end correction.
  `src/box_outline.py` now validates each proposed end independently. Two orientation regressions fail before and
  pass after the fix. Existing neighbour, occlusion, blank/texture, motion and clipping guards remain.
* Calibration previously used a full-resolution unbounded preview, overlaid its header on carton tops, and drew raw
  polygons. `src/box_preview.py` now shares complete-image fitting with focused view (`box_target_view.py` fit call
  only); calibration puts its header above the image and draws blue supported-edge display polygons. Raw detector
  geometry still supplies measurements/OCR. Different detail layouts can still make on-screen object size differ.
* `src/box_calib.py` warns on top/bottom margins <3% and withholds scale when populations or frame sizes differ.
  `scripts/kalibrasi_kamera.py` saves raw PNG/hash, detector/display polygons, config/model settings and configured
  camera plus actual resolution. Same-position checks warn when prior camera provenance is missing or settings
  differ; index is explicitly not physical-device identity. Driver resolution mismatches warn; existing evidence
  cannot be overwritten. Central-image sharpness is explicitly not per-label detail/readability certification.
* Existing 17:36 calibration: 11 cartons, median width 46.6 px; later original 17:45 camera photo: 11, 57.3 px
  at the same 1920x1080. Raw framing therefore changed as well (~23% pixel width), not just display size. The old
  card omitted provenance/raw pixels: no definitive camera-switch, physical-distance or driver-FOV explanation.
  Former PASS lacked explicit vertical-margin checks. New offline screening warns on the live photo's upper edge.
* `results/calibration_outline_20261021/REVIEW.html`: original/before/after images, 4x bottom pixel comparison,
  preserved source hashes, CMD, photo/crop and retimed H.264 replay videos. Three sequential 56-frame replays:
  Angiolite 2.5x29 first rendered green **1.821 s**, 4x19 **1.403 s**, both text+REF, no later losses; absent 4x24
  zero VERIFIED. Startup excluded, rendered-frame/replay timing, not new live or all-box certification. Full field
  completion false. AC=1 sampled during the first replay; no continuous power trace. Originals/media/links checked.
* Final suite **517 passed in 30.97 s**. Inventory SHA256 unchanged
  `01253e7d08a3f967a4dbd4465e31070ca6ac7fc1cf125f2de586a36f94edc3a3`. No live camera opened, commits or uploads.
  Guide: `docs/CALIBRATION_FRAMING.md`. OPEN: owner boundary approval (no new ground truth), new live calibration
  with full upper/lower visibility, physical-device/lens/robot calibration, and broader live/held-out box verification.

## 2026-10-21 - Codex: unresolved-box continuation, stable Essential Pro and separate photo evidence

* Owner requests continuing the unverified/later-lost cases under the original requirements. Narrow numeric lexer
  fix in `src/box_verifier.py`: invalid LOT/date slash fragments `20/0L92` and `20/0192` no longer supply a length.
  Literal slash sizes (`3/24`, `3/200`), genuine competing lengths and original raw OCR text are preserved. No
  confidence/source/date threshold reduction. `tests/test_size_code_fragments.py` covers no invented second source.
  Preserved Claude's Terumo REF correction. No inventory/catalogue verification changes, commits or uploads.
* A first partial follow-up found the numeric spelling and stopped via the source-hash guard after K09 when the
  correction was applied. Retained `results/all_boxes_followup_20261021` as explicitly incomplete diagnostic evidence.
  Separate corrected Essential Pro 160-frame replay: first green **1.296 s**, **zero losses**, AC=1.
* Final corrected batch `results/all_boxes_corrected_20261021`: **20/20 on AC=1**, fresh process/tracker, 80 frames
  each. **7/20 VERIFIED at end, 0 losses; 4 first-green frames <=2 s in both wall and capture bounds; 3 over 2 s;
  13 never VERIFIED.** K04 **1.249 s**, K06 **0.987 s**, K10 **1.929 s**, K15 **0.968 s**. Accuforce K07/K16/K21
  **3.180/3.546/3.509 s**. K04's later loss is fixed; K21 recovers with the Terumo rule. Do not claim all-box <=2 s.
* Nine absent-size/wrong-date video controls: **0 false VERIFIED**; two original Angiolite regression clips also
  match. All main green events have actual text + REF; no retrieval commands. Runtime/config/model/media and now
  GTIN catalogue hashes checked before/after trials; frozen source snapshots retained. Source-at-green and latest
  observed sources are explicitly separate in the review/action CSV.
* Further diagnosis: 20 evenly spaced frames across the full recording, 20 actual detector crops each: **400 crops,
  0 decoded GS1, 0 direct raw barcode decodes**. This is sampled, not exhaustive. Existing reference-photo decoder:
  **5/13** expected codes decoded. Contrast variants did not recover the Nagomi name from the sampled saved inputs;
  the existing fast region layout did not fit the 3 Accuforce crops and was not enabled for them.
* Tested every available relevant reference photo separately with the real detector/reader/verifier, isolated outputs
  and inventory copies: **7/10 positive photo requests matched** (K05, K08, K09, K12, K14, K17, K20); K11/K13/K18 did
  not match. Three photo negatives (Sled Bag same GTIN but wrong dates; Agent wrong size): **0 MATCH**. The legacy
  photo tool's PICK label is an offline photo decision, not a robot command. Never merge these photo observations
  into the current webcam fields/status/timing; main 13 unverified cases remain unverified there.
* Evidence: `REVIEW.html`, `PHOTO_REVIEW.html`, `REPORT.md`, `NEEDS_CLOSER_VIEW.md`, `validation_actions.csv`, raw CMD,
  original/retimed/browser videos, photos/crops, nullable fields, gate checks and `MANIFEST.json` in the corrected
  batch folder. Every owner decision stays PENDING. All review links/snapshots checked; media decoded; DOM review/
  export simulation passed. Full suite **507 passed in 30.60 s**. Guide: `docs/ALL_BOXES_REVIEW.md`.
* Master inventory SHA256 unchanged: `01253e7d08a3f967a4dbd4465e31070ca6ac7fc1cf125f2de586a36f94edc3a3`.
* OPEN: owner reviews physical targets and full outlines, including the unreviewed K12 slot warning. Thirteen webcam
  cases need sharper co-located identity/code evidence; the two other Sled dates need their actual dated boxes, not
  the existing March-24/March-12 photo. Scoreflex has no matching verified GTIN reference and needs the owner's
  physical-code check before catalogue acceptance. Three Accuforce sizes still need validated faster acquisition;
  forcing the existing iVascular band layout did not fit. Complete all-field reading, fresh live/held-out tests and
  RealSense remain open. Existing recordings/reference data overlap training; no universal accuracy/latency claim.

## 2026-10-21 - Claude Code: validation of Codex's final all-boxes batch, Terumo REF fix (completed)

* Owner asked to check Codex's latest results. Report: `results/codex_validation_20261021/README.md`.
* `results/all_boxes_final_20261020` matches its logs (6 / 20 VERIFIED at least once, every green text + REF, inventory
  unchanged). All verified boxes ran on battery: readings to first MATCH equal the charger rerun, so the slower seconds
  are power, not the all_targets profile. CSV column `sources` = last observed, not sources at green (K06 "REF").
* K21 Accuforce 3.5 x 15 never verified: OCR read the REF "26 RM3515HHW" without "DC-". Fixed in `src/box_ref.py`:
  a Terumo code without its prefix counts only with the full suffix (HHW / ASM). In 5,100 recorded readings every such
  read is the real box size; re-parse of Codex's final K21 texts gains REF on 4 readings, no wrong-size REF anywhere.
* K04 lost green at 20 s because one reading took length 20 from "20/0L92" (date / LOT fragment): correct release, kept.
* Rerun K07 / K16 / K21 verified with 0 losses; 9 negative replays (mixed Accuforce sizes, absent Ryurei, Codex's
  4 controls): 0 VERIFIED. Tests: 490 passed.

## 2026-10-20 - Codex: 20 shelf-box evidence packages ready for owner validation

* Tested all 20 inventory requests separately from the existing full-shelf recording, fresh process/tracker per box,
  80 processed frames per trial. Each dated Sled Bag stays separate and must supply its actual requested printed date.
  Two-source acquisition/date gates, inventory and detector classes are preserved; no retrieval command or commits.
* New `scripts/validate_box_targets.py` sequential runner, runtime snapshots and input/model/source hash checks before
  and after each trial. Shared-tree drift stops with a written reason; completed and partial evidence are retained.
  New `scripts/box_target_review.py` and `scripts/inspect_box_target_evidence.py` provide a local 20-card owner review,
  full retimed H.264 videos, original videos/timing traces, CMD, final/first-green photos, actual OCR crops, nullable
  observed fields, and separate CSV/JSON owner decisions. Every decision remains PENDING; no inventory writes.
* Candidate `config/box_pipeline_config_all_targets.yaml` / `FOCUS_ALL_BOXES.bat`: printed-region reads for Angiolite,
  Essential Pro and Xperience Pro; actual high-confidence printed mm/unit geometry excludes unpaired date digits;
  two consistent other dates can lower a sibling's read priority without changing matching. Raw and selected tokens
  are saved. Other families retain the full reader, and the precise B544 detector is unchanged.
* Preserved the baseline `results/all_boxes_review_20261020` and intermediate `results/all_boxes_validation_20261020`.
  Claude's later hold correction arrived after all intermediate trials/controls; its original source was reconstructed
  to the exact initially pinned SHA and preserved, with a version note. Concurrent validation workloads also affected
  intermediate timing. Do not merge batches or select only the fastest case to claim an all-box deadline.
* Final current-version batch includes Claude's split-decimal and hold fixes, with runtime snapshots unchanged:
  `results/all_boxes_final_20261020/REVIEW.html`, `REPORT.md`, `validation_summary.json`, `validation_actions.csv` and
  `MANIFEST.json`. **20/20 completed; 6 VERIFIED at least once; 5 still VERIFIED at end; K04 subsequently CHECKING;
  14 never VERIFIED.** Windows switched to battery during K03; the owner explicitly requested continuing detection
  proof. Only K01 was AC-eligible at both ends and it never verified. Main-batch times cannot certify the 1-2 s goal.
* Four absent-size/wrong-date controls: **0 false VERIFIED**. After AC returned, two original Angiolite regression
  clips reached first green in **1.512 / 1.305 s**, actual capture timestamps **1.186 / 1.209 s**, zero later losses.
  These are separate 40-frame regression takes, not the full-shelf 20-case result or unseen/live acceptance.
* Validation: **478 passed in 30.50 s**; 20 original/retimed/browser videos and all photos/crop PNGs decoded; all review
  links and runtime snapshots checked. Owner review/export passed a DOM simulation (not actual owner approval).
  Launcher prepare-only/ASCII/CRLF smoke passed. Master inventory SHA256 remains
  `01253e7d08a3f967a4dbd4465e31070ca6ac7fc1cf125f2de586a36f94edc3a3`.
* OPEN: owner reviews every physical target/full boundary and sources, exports Accept/Reject/Need closer image.
  K04 has contradictory OCR length; K13/K21 remain intermittent in this pose; missing independent sources need
  readable REF/barcode/size views. The assistant-proposed map/spines (especially the K12 candidate warning) remain
  unreviewed references and never enter inference or inventory. All supplied recordings overlap training; all-field
  completion, held-out/live timing for every family and RealSense testing remain open. `docs/ALL_BOXES_REVIEW.md`.

## 2026-10-20 (evening) - Claude Code: validation of Codex's latency / all-boxes results, two fixes (completed)

* Owner asked to check Codex's results and fix what is needed. Report: `results/codex_validation_20261020/README.md`.
* Codex's delivery valid in structure: suite passed, inventory unchanged, REF alone cannot turn green. The 11 boxes not
  verified match the second-source audit (physical limit). Three anomalies investigated:
  * K10 Angiolite 4 x 19 (7.9 s): `_merge_split_decimals` turned "4" "19" into diameter 4.19. Fixed in
    `src/box_verifier.py` (merge only .00 / .25 / .50 / .75). First MATCH read #20 -> #3; with both fixes 1.79 s.
  * K21 Accuforce 3.5 x 15 green -> checking 3x: the hold in `src/box_target_view.py` (Codex's file) was released when
    detail reads pushed REF out of the combined window. New `keeps_verified`: released only by evidence against it,
    a stale / lost / new-epoch track or a required date no longer held. Rerun: 0 losses on all 8 verifiable boxes.
  * K13 / K18 Nagomi: name and REF read only now and then from this pose - OCR limit, not fixed.
* Negative replays (absent 4 x 24, Accuforce 3 x 15, Angiolite 4 x 29): 0 VERIFIED. Tests: 476 passed.
* For Codex: `src/box_target_view.py` changed in two places (`keeps_verified` + the release condition); the
  all-boxes batch can be rerun as before (`scripts/validate_box_targets.py`).

## 2026-10-20 - Codex: VERIFIED latency continuation (recorded checks complete; fresh live test pending)

* Owner requests 1-2 s with the stable outline. Preserved model B at **544 x 960**, original webcam/RealSense profiles,
  Claude's parallel-read implementation, two-source/date gates and inventory. No training, staging or commits.
* Stable profile enables a joint OCR pass over adjacent actual name/REF and size regions. A real partial REF may
  return early during acquisition; it supplies only that source, never request-derived product/size values. Repeated
  REF alone cannot turn green. After initial verification, detail reads disable that partial exit to maintain full
  fresh observations in the unchanged rolling evidence gate. An intermediate batch's three later CHECKING transitions
  were found and corrected; the full longer final batch has zero later losses, with genuine conflicts still gated.
* Edge refinement is lazy during acquisition/reacquisition; the supported hold follows actual pixel motion. Pending
  blue outlines use current detections. Bounded background workers freeze crop-export snapshots and encode video;
  request generations prevent old exports appearing after a repeated request/O reset. Video's real clock continues
  across request-timer resets. Annotated video is 1280 px wide; original photos/raw camera and reader crops retain size.
* Final **17 sequential AC=1 replays**, fresh observations per take, 40 processed frames or clip EOF: all **16 positives
  verified with text + REF and first green frames ready within 2 s**. 4x19 green **1.456-1.839 s** (8/8); 2.5x29
  **1.185-1.884 s** (8/8). Absent 4x24: zero false VERIFIED. No later verification loss in the positive takes.
  Startup excluded; no-window rendered-frame timing is distinct from monitor presentation. First export notification
  is **1.442-2.241 s** overall: green does not imply all files or all eight observed fields complete within 2 s.
* 902-frame cached-detection display regression preserves both targets, median approximate-reference IoU 0.930/0.917,
  p95 step 0 px, 99.45% stationary transitions, only 3 refinement callbacks per target. This isolates display changes;
  neighbours/motion/loss have unit coverage. References are assistant proposals pending owner review and recordings
  overlap training. A 448x800 export was diagnostic only; it is not selected or enabled.
* Evidence: `results/latency_stable_20261020/REPORT.md`, `LATENCY_EVIDENCE_20261020.mp4`, `final544.json`, per-take
  CMD/videos/photos/reader crops/nullable fields, `frame_latency.jsonl`, annotated video timing CSVs, source hashes
  and manifests. Retimed montage uses actual frame-ready times, not the MP4 header FPS.
* Full suite **460 passed in 29.26 s**; launcher prepare-only/ASCII/CRLF/profile smoke passed. All 17 videos and photos/
  crop PNGs decoded; retimed montage 120 frames. Master inventory SHA256 unchanged:
  `01253e7d08a3f967a4dbd4465e31070ca6ac7fc1cf125f2de586a36f94edc3a3`. Claude's verifier/pipeline files unchanged.
* OPEN: owner live test using `.\FOCUS_WEBCAM_STABLE.bat` with charger, fresh camera placement/unseen data, complete
  per-field barcode/GTIN/LOT/expiry/brand verification, other products and RealSense live timing. These recording
  checks establish the measured batch result, not a universal <=2 s deadline. Guide: `docs/STABLE_WEBCAM.md`.

## 2026-10-20 - Claude Code: continues Codex's outline-stability / recording-training topic (completed; owner live test pending)

* Owner (20-10): the 1-2 s target is met for some boxes only (4 x 19 still 2.4-2.8 s); box outlines still wobble a
  little; wants them perfectly still and precise, trained on as many recordings as possible, any waiting time accepted,
  then the owner tests other boxes. Owner explicitly approves server use (own folder `exp_outline_max_20261020`).
* Claim: training data from ALL webcam / D455 recordings (static-scene temporal-consensus labels, verified per box),
  long server training, held-out evaluation (jitter + tightness on every box), and the <= 2 s latency of 4 x 19.
  Codex's `src/box_outline_track.py` (display hold) and `scripts/eval_outline_stability.py` stay Codex's; I only read them.
  Codex's 16-frame training package (`results/outline_stability_20261020/training_bundle`) is superseded, not deleted.
* Progress (20-10 afternoon):
  * Recordings -> labels: `scripts/static_segments.py` (static-pose segments), `scripts/auto_label_static.py` (7-model
    consensus per pose + top / bottom ends read by Claude on zoomed views; the other poses by feature-homography
    transfer), `scripts/build_static_dataset.py` (2,242 frames, 148,527 labels from 9 poses of 17 / 18 / 20 Oct + the
    D455 clip; a frame is kept only if the shelf is unchanged). All labels are model / Claude proposals, owner check pending.
  * Server `~/Downloads/exp_outline_max_20261020`: queue `A` (no 18-Oct recordings = honest test on the unseen day) then
    `B` (everything), YOLO26s-OBB final as base, 100 epochs, imgsz 1280, +196 reviewed photos x2. About 3.3 h each.
    `scripts/eval_static_models.py` measures IoU / end error / wobble (temporal std of the corners) on held-out poses;
    baseline before training (18 Oct): wobble median 1.0-1.8 px (p90 3-6 px), IoU >= 0.90 for only 15-64% of boxes.
  * Latency: the locked target may now have one OCR read per worker in flight (`visual.parallel_target_reads`, default
    on; `TrackState.inflight`, `tests/test_target_parallel_reads.py`). Same rules and readings, run side by side.
    Replay of the 16 raw takes of 20-10 (`results/outline_max_20261020/parallel_reads/`): 4 x 19 median 2.19 -> 1.31 s,
    within 2 s 3 of 8 -> 6 of 8; 2.5 x 29 median 1.59 -> 0.72 s, 5 -> 6 of 8. The two 4 x 19 takes that stay > 2 s are
    limited by OCR quality (diameter / REF not read in the raw 5 fps frames). A shelf position map made the first lock
    correct but did not change the time in the one pair tested.
  * Training done (A 14:21, B 17:51). Held-out day (model A, 18 Oct): IoU >= 0.90 32-57% -> 60-79%, end error 10-15 -> 4-6 px,
    raw wobble 0.9-1.7 -> 0.4-1.0 px. Model B (all recordings): IoU >= 0.90 on 95-100%, 0 false boxes on every pose incl. D455.
    Replay of the 16 raw takes: B verifies 16 / 16 with text + REF, 4 x 19 all within 2 s (max 1.79 s), 2.5 x 29 all <= 0.81 s
    (those takes were part of the training frames: not an independent timing test). Webcam profile now uses
    `models/box_y26_maxB_544x960_openvino_model` (go back: commented line in config/box_pipeline_config_focus.yaml).
    Evidence: `results/outline_max_20261020/README.md`. Tests: 444 passed.

## 2026-10-20 - Codex: stable target outline and recorded-model test package (completed local work)

* Owner requests a precise stationary target outline, extended recording/training and evidence before testing other
  products. Claim display tracking, motion-aware outline stabilization, recorded A/B evaluation and an isolated
  training candidate. Preserve original model/data and mixed edits; no commits. Do not train and evaluate on adjacent
  frames from the same clip as if they were independent. Automatic labels remain explicitly unreviewed.
* Keep detector/OCR geometry and two-source/date verification independent from display stabilization. A static
  outline must release on real motion, target loss, occlusion, request/track/epoch changes. Training is evaluated
  against the current model before activation; no claim of perfect unseen performance.
* Continuation check: Claude's newer 2,242-frame / 100-epoch A/B experiment supersedes the 16-frame/60-epoch package;
  do not start an additional GPU training job. A is complete and B is still running (~91/100 at inspection).
  Continue Codex-owned tracking validation, persistent candidate/evidence packaging and independent replay checks
  under `results/outline_continuation_20261020/`; retain Claude's source files and experiment inputs.
* Broader A/B training both finished 100 epochs, exit 0. Preserved both completed checkpoints and A exports locally;
  exported B to fixed OpenVINO [1,3,544,960]. B checkpoint SHA256 matches server:
  `4e3fe5bd3872c1b4567f008330a4f31e75c4cc4eab0eb2777b82bdfa68fe5c4a`. Split audit independently confirms A excludes
  all 544 18-Oct recording frames; B includes them. 2,242 recording frames / 148,527 proposal labels, 196 base photos
  repeated twice. Keep owner-review-pending provenance; B's recording fit is not held-out generalisation.
* `OutlineTracker` holds an initial consensus using direct anchor-to-current optical flow, follows real movement,
  and resets on loss/uncertainty/request/track/epoch changes. Current detector observations guard association when
  an optional display-edge refinement jumps to print. Current raw detector crops still feed OCR; display holding
  changes no identity support, threshold, date policy or physical selection state. Per-frame raw/display polygons
  and mode saved in `outline_frames.jsonl`. Added movement, occlusion, sibling-jump and refinement-jump tests.
* Same 902-frame recording, both targets found in all frames: B stable median reference IoU **0.930 / 0.917** for
  4x19 / 2.5x29; previous model's per-frame refined median **0.848 / 0.846**. Median and p95 inter-frame displacement
  **0 px** for both, **99.45%** exactly stationary transitions. Reference is Codex visual estimate +/-3 px, owner
  review pending; recording contributes to training. Initial acquisition / measured motion still allow updates.
* Sequential A/B functional replay: **14 runs**, each model verifies all 6 positive takes using text + REF; absent
  4x24 control remains unverified for both. All runs AC=0: battery wall/source times are logged, excluded from the
  1-2 s acceptance comparison. One B take reads printed 2.5 as 5 and correctly waits for consistency; no thresholds
  reduced to recover speed. Owner explicitly says continue bounding-box checks first. No new live-camera claim.
* Selected B as a separate user-test candidate for its improved outline fit and valid identity controls. New
  `FOCUS_WEBCAM_STABLE.bat`, `config/box_pipeline_config_focus_stable.yaml`, `docs/STABLE_WEBCAM.md`; runner now
  supports `--config` and rejects cross-camera profiles before creating a session. Original profiles unchanged;
  RealSense still uses its existing profile. Training on all brands does not certify other brands' verification speed.
* Evidence: `results/outline_continuation_20261020/REPORT.md`, full-length `BOX_STABILITY_20261020.mp4`, comparison
  photos, per-take videos/CMD/photos/crops, training recipes/results, split/export/selection/artifact/implementation
  manifests. Full suite **444 passed in 41.68 s**, `pytest_full.log`. Stable launcher prepare/menu-exit smoke both
  passed, ASCII/CRLF. Master inventory SHA256 unchanged. No staging/commits; mixed Claude work preserved.
* OPEN: owner live test and review of proposal outlines, AC-powered timing of the new B model, complete per-field
  verification, fresh camera poses/other product requests, and RealSense live validation. No universal perfection
  or <=2 s guarantee from the recording checks.

## 2026-10-20 - Codex: common webcam/RealSense CMD workflow (local work completed; deadline still open)

* Owner requests one comparable CMD workflow for ordinary webcam and RealSense, same recorded/crop outputs, and
  1-2 s VERIFIED acquisition. Claim launcher/profile integration and focused evidence/scheduling improvements,
  isolated replay/live validation and docs. Preserve mixed changes; no commits or inventory updates.
* Keep independent-source/date gates unchanged. Measure actual VERIFIED latency; do not promise an unsupported
  universal deadline. Webcam-specific model must not silently replace the RealSense model.
* Added `scripts/run_target.py`, `TEST_TARGET.bat`, and camera-specific FOCUS wrappers. One menu/direct CLI provides
  preflight, live/replay, actual CMD transcripts, raw/annotated recordings, paired photos, numeric/label crops and
  nullable observed fields. Each take has its own session config and inventory copy. Webcam uses explicit #1 DSHOW
  1920x1080 and its existing YOLO26 fine-tune; RealSense retains SDK capture and v4 OpenVINO. No stress menu in this flow.
* Focused Angiolite reading tries narrow actual product/REF and size bands, then detected-label geometry and the
  existing full reader. Geometry groups actual numerals/units and excludes tiny date fragments; values/confidence
  are never filled from the request. Prioritize a supported track; recognition warmup is discarded before timing.
  Pending crop export waits for verification/the deadline. UI/JSON explicitly report within/over target and cached
  subsequent requests. Independent-source/date gates, full reader fallback and physical retrieval policy unchanged.
* Final stable-code sequential live webcam batch: 4x19 **2.496 / 2.759 s**, 2.5x29 **1.408 / 1.726 s**, text + REF.
  Corresponding first crop exports: 2.597 / 2.854 / 1.490 / 1.815 s. Absent 4x24 remained unverified in its 40-frame
  control. AC=1 before/after all runs. Startup excluded; fresh observations, not cached-track success. This small
  batch does not establish a universal <=2 s deadline; 4x19 still misses it. Earlier diagnostic geometry-first
  trials ranged 1.877-6.516 s; final code uses narrow bands first. Mixed-code/concurrent adapt diagnostics excluded.
* Owner explicitly deferred RealSense live testing. Existing D455 recording replay with its own profile: VERIFIED
  **4.708 wall seconds**, not a live-camera result. Do not claim either camera universally meets 1-2 s.
* Evidence/report: `results/speed_dual_20261020/REPORT.md`, `metrics.csv`, `accepted_results.json`, `manifest.json`,
  `artifact_checks.json`, per-take videos/CMD/photos/crops. All 11 resulting MP4 files decode, 48 photos readable;
  inventory SHA256 unchanged (`01253e7d08a3f967a4dbd4465e31070ca6ac7fc1cf125f2de586a36f94edc3a3`).
  Launcher menu/exit smoke passed for all 3 BATs (ASCII/CRLF). Full suite **433 passed in 32.44 s**, `pytest_full.log`.
  No staging/commits; mixed Claude files and original evidence preserved. Guide: `docs/TARGET_CAMERAS.md`.
* OPEN: consistent <=2 s for 4x19 and other layouts; RealSense live validation; complete independent per-field
  barcode/GTIN/LOT/expiry/brand verification. Both ends must be in frame for full boundary measurement; some current
  Angiolite tops remain clipped. Green means verified identity, not completion of all eight fields or pick authority.

## 2026-10-20 - Codex: model test recording and daily report (completed)

* Owner authorizes model testing and recording for today's report. Claim isolated session/preflight, live capture
  if the webcam shows the intended shelf, and a reviewable local report/evidence package. Preserve mixed work,
  inventory and historical evidence; no commits. Distinguish fresh live capture from replay and still-photo tests.
* Initial Windows power check AC=1. Keep two-source/date requirements; report missing fields and unmet latency.
* Owner confirmed the external webcam was connected and facing the shelf. Initial sandbox preflight could not read
  it; camera #0 outside sandbox was dark 640 x 480. After connection, a bounded explicit check found camera #1 /
  DSHOW at 1920 x 1080 showing the real shelf. An owned stalled automatic 4K-enumeration probe was stopped; no other
  application processes were touched. Fresh live captures used explicit camera #1 to avoid the stall.
* Two new 100-processed-frame live takes, raw/video/CMD/photos/crops: 4 x 19 identity VERIFIED **2.406 s**; 2.5 x 29
  **3.114 s**, text + REF. AC=1 at both start/end of both takes. One OCR worker due to limited RAM (initial free
  ~0.3-0.4 GB; live starts ~655/1221 MB). No universal 1-2 s claim. 2.5 x 29 returned to CHECKING at 16.663 s after
  single-source readings, then VERIFIED at 17.515 s. Full clips retain that transition; no stale event was logged.
  Some target ends were initially outside frame; do not describe these as pixel-perfect full box outlines.
* Fresh raw captures: 103 frames / 20.3529 real seconds, 107 / 21.134 s (actual timing CSV). Nominal MP4 FPS=20,
  annotated FPS=6; playback duration is not capture latency. Green is identity verification; GTIN/barcode, LOT,
  expiry, brand and some direct size-text fields remain incomplete. No physical retrieval/inventory mutation.
* Deliverables in `results/daily_report_20261020_083114/`: `report_package/REPORT_20261020.html`, three-page PDF,
  Markdown, 47.33-second H.264 `MODEL_TEST_REPORT_20261020.mp4`, metrics CSV/JSON, CMD logs, paired photos, raw/annotated
  live videos, actual crop inputs, validation and SHA-256 manifest. ZIP `MODEL_TEST_REPORT_20261020.zip` is 35.5 MB,
  62 files, CRC clean. Separate Drive still-photo results are clearly labelled; earlier new replay 4 x 19 5.81 s
  is diagnostic and is not used as a live timing result. Original source/model/inventory files not bundled.
* Validation: **415 passed in 33.22 s**, `pytest_full.log`. All 284 report-video frames, 103/107 raw frames and
  both 100-frame annotated clips decode; all live photo pairs readable; PDF header/3 pages/EOF checked. Master
  inventory hash unchanged (`01253e7d08a3f967a4dbd4465e31070ca6ac7fc1cf125f2de586a36f94edc3a3`). No staging/commits.
* OPEN: consistent 1-2 s acquisition, complete per-field verification, better framing/low-confidence numeric OCR,
  and robust automatic camera selection (global auto/MSMF profile deliberately not overwritten by today's index).

## 2026-10-20 - Codex: existing-media tests and public Drive contents (completed)

* Owner asks to test existing recordings/photos and check the two shared Drive folders and their contents.
* Claim read-only Drive listing/media audit and isolated replay/photo evidence/report. Preserve mixed work and
  inventory; no commits. No new live-camera or universal latency claims. Two-source/date gates unchanged.
* Both supplied folders re-accessed over read-only HTTPS (browser fetch failed, direct public download succeeded).
  Root product folder: 39 JPEGs (38 named-product photos + demo samples), Item List, Duplicates with 28 JPEGs.
  Weekly root: five team folders, Navigate_to_room.mp4 and a document. Listed immediate children of all five team
  folders; deeper AMR/LLM folders and Drive videos not processed. Root lists and Angiolite JPEG unchanged from 18 Oct.
* Read Item List and Weekly document, Verification HTML + 11-slide 30-Sep deck, 3-slide grasping deck. Two Vision PDFs
  downloaded/catalogued, not full-text extracted. Important distinction: Verification specifies per-field states,
  barcode/HRI cross-checks and confirmed dimensions/GTIN for a complete record. Current identity green/all_fields_read
  does not implement that entire contract. Item List explicitly allows mixed-product photos; filename is not box truth.
* New isolated 60-frame replays of owner's latest 18-Oct clips: Angiolite 2.5 x 29 VERIFIED 5.539 s; 4 x 19 3.286 s,
  both text + REF; absent 4 x 24 never VERIFIED. AC status 0 before/after every run: battery diagnostics only, not
  evidence for 1-2 s live acceptance. All produced playable annotated videos, CMD transcripts and paired photos.
* Newly downloaded actual Angiolite photo: 22 detected boxes, each read once with original full evidence policy;
  4 x 19 one two-source MATCH, 4 x 24 one MATCH + three candidates, 2.5 x 29 no MATCH. Single-photo identity
  decisions, not repeating a still to simulate temporal stability or live latency. Training overlap unknown.
* Evidence/report: `results/media_review_20261020/REPORT.md`, `DRIVE_CONTENTS.md`, JSON inventories/summaries,
  per-run CMD logs/videos/photos, per-box photo readings/crops/panels, `validation.json`. Core pipeline unchanged.
  **415 passed in 49.02 s** (`pytest_full.log`). Master inventory hash unchanged:
  `01253e7d08a3f967a4dbd4465e31070ca6ac7fc1cf125f2de586a36f94edc3a3`. No staging/commits.
* OPEN: complete per-field verification, readable barcode/HRI/LOT/expiry/brand, controlled charged live timing;
  still no general 1-2 s claim. Other Drive photos/videos were inventoried, not all tested or read.

## 2026-10-19 - Codex: recording, CMD transcript and session photos (completed)

* Owner requires video, written CMD evidence and photographs for each detection session.
* Claim focused launcher logging, paired automatic/manual photographs, tests and instructions. Keep existing raw/view
  videos, two-source verification and inventory isolation. Preserve mixed work; no commits.
* FOCUS_WEBCAM now runs the camera through `scripts/run_logged.py`: displayed stdout/stderr are also written to
  `cmd_<take>.txt` with command, UTC start/end and exit code. Child inherits stdin so in-terminal requests remain
  possible; launch/child failures propagate and the launcher points to the transcript rather than saying saved.
* `--evidence-photos` in focused modes enables original + annotated PNGs on state/evidence changes, manual S and
  final frame. `src/box_photo_evidence.py` freezes input frames, writes on one background thread with a bounded
  backlog, waits at close and surfaces write errors. Per-photo JSON/index records status, source and timing.
  Existing raw/video recordings and OCR crops retained; annotated writer open failure is now explicit.
* Validation: **415 passed in 29.03 s** (`results/session_evidence_20261019/pytest_full.log`). Includes stdout/stderr,
  inherited input, nonzero exit, queued photo pixel preservation, write failures and state/loss/photo integration.
  Real-model replay through transcript wrapper: exit 0, 45-frame playable annotated video, CHECKING/PENDING/
  VERIFIED/FINAL photo pairs all readable, complete CMD footer. Raw VideoRecorder copy test saved 20 frames and
  20 timing rows. `async_replay/validation.json` and artifacts in the same scratch folder. Not a new live-camera
  test or latency benchmark (the replay's VERIFIED event was 2.24 s; no new 1-2 s claim).
* Launcher startup/exit and ASCII/CRLF passed (`smoke/checks.json`). Inventory SHA-256 unchanged at
  `01253e7d08a3f967a4dbd4465e31070ca6ac7fc1cf125f2de586a36f94edc3a3`. No staging/commits. Guide updated.
* OPEN: live terminal/window S/Q smoke and full-field/consistent-latency work from the entry below. Automatic
  transcripts apply to new runs; missing older terminal output cannot be reconstructed.

## 2026-10-19 - Codex: focused VERIFIED view and observed crop evidence (local implementation completed)

* Owner requests actual two-source verification, green target outline and number/barcode/detail crops, with measured
  time to VERIFIED. Latest live visual-only locks were 2.142 s / 2.360 s, not verified results.
* Claim: focused view/reader, isolated evidence export, launcher, tests and documentation. Preserve mixed work,
  inventory and historical recordings; no commits. Keep two-source and requested printed-date gates unchanged.
* Evaluate latest recorded sessions; report unmet timing/detail requirements explicitly. No stress workflow.
* Added `--verify-target`, selected by FOCUS_WEBCAM / DEMO F. Green requires existing stable MATCH plus independent
  combined evidence and the requested date. Blue remains pending. Missing details continue reading after green;
  stale/lost/conflicting tracks lose verification. No SelectionSession, grasp, inventory writes or retrieval command.
* Angiolite tries the readable label orientation first and quick barcode decode; every fourth read uses the normal
  orientation/full-spine/hard-barcode fallback. Exact size still comes from observations, not appearance or inventory.
  Normal physical reader unchanged. OCR tokens now optionally preserve polygons for actual numeral crops.
* `src/box_target_evidence.py` exports same-track/epoch reader inputs, enlarged number crops, full size labels/spine,
  raw evidence, field provenance and JSON. REF-derived dimensions explicitly marked. Unknown fields stay null.
  Barcode-like letters are only candidate artifacts, never displayed as decoded barcode proof. Panel is below image.
* Latest owner session `focus_20261018_192726_400`: previous live locks were blue only. New AC-powered replays of those
  recordings: 2.5 x 29 4.837 / 1.722 s; 4 x 19 1.749 / 1.714 s; absent 4 x 24 never VERIFIED in 60 frames.
  Final numeral-panel checks: 2.5 x 29 1.698 s (crops ready 1.747 s), 4 x 19 1.730 s (crops ready 1.804 s).
  All positives use text + REF; all charged runs logged AC=1 at start/end, sequential processes. Timers exclude
  model startup, use first-frame wall time, not video timestamps. Initial battery diagnostics ~9.7-10 s are not a
  controlled comparison. Small replay sample, not live guarantees. Numeric enlargement did not cure weak 2.5 OCR;
  the 0.90 confidence gate was retained and unsuccessful enlargement is not shipped.
* Validation: **409 passed in 29.08 s**, `results/verified_20261019/pytest_final.log`. Same folder holds final_results,
  panel_final_results, summary JSON, videos, previews, crops and diagnostic scripts. Launcher cmd startup/exit and
  ASCII/CRLF passed (`smoke/checks.json`). Master inventory SHA-256 unchanged:
  `01253e7d08a3f967a4dbd4465e31070ca6ac7fc1cf125f2de586a36f94edc3a3`. No staging or commits.
* OPEN: consistent 1-2 s requirement (one AC run 4.837 s), live retest, complete field verification. Barcode/GTIN,
  LOT, brand and expiry are not all read; `all_fields_read` remains false. Some 4 mm text is only a supporting
  diameter hint under existing rules, so the structured dimension remains explicitly REF-derived. Need clearer
  close-up / visible barcode face. Do not equate green identity verification with completing all requested details.
  Instructions and full timing caveats: `docs/FOCUSED_WEBCAM.md`. Preserve mixed Claude/Codex ownership.

## 2026-10-18 - Codex: focused sibling-box speed and precision (local work completed)

* Owner requests review of latest webcam results and two Drive folders, no stress test in the current workflow,
  precise target outlines and 1-2 s target acquisition among same-product boxes with different details.
* Scope: visual-only target reader/scheduling and launcher, isolated replay diagnostics/tests and guidance. Review
  Claude's webcam fine-tune and current launcher edits first; preserve mixed changes, inventory and historical evidence.
  No commits. Physical PICK and printed-expiry rules remain unchanged. Timings must distinguish startup, first request,
  subsequent requests, and replay versus live. Claude-made reference/training labels remain pending owner review.
* Owner chose Angiolite and confirmed charger connected (Windows AC status also observed as 1). The supplied command
  was all-box detection only: it omitted --request / --lock-only. New `FOCUS_WEBCAM.bat` and
  `config/box_pipeline_config_focus.yaml` use the owner's existing webcam YOLO26 544 x 960 candidate, two single-thread
  OCR workers, and isolated session outputs/inventory copy. DEMO F opens it. Stress options removed from DEMO and
  TEST_WEBCAM menus; Claude's no-stress session S change retained. Historical scripts/results remain intact.
* New `src/box_visual_read.py`: tolerant colour-band reading priority, a two-sibling shortlist, exact evidence checks,
  early exit after a complete printed source, no barcode/extra-source-only work for visual mode, and re-evaluation of
  cached evidence on continuous tracks when requests change. Lost/stale tracks cannot reuse identity. Normal verified
  gather/read policy unchanged. Visual scheduling consumes completed OCR after detection to avoid an extra frame delay.
  Requested expiry ranks the correct dated sibling ahead of an otherwise equal candidate.
* Outline refinement now allows a supported outer side with the opposite detector side fixed, and an ends-only retry
  when neighbours block lateral correction. Work is deferred until target identity is established. Known 18-Oct
  Angiolite examples now reach the visible bottom beyond the colour seam; uncertain top flaps can still fall back.
  Display geometry is not used as OCR/identity/grasp evidence.
* Final 60-frame replays, one process at a time: 18-Oct Angiolite 2.5 x 29 **1.557/1.507 s**, 4 x 19 **1.593/1.841 s**;
  17-Oct 2.5 x 29 **1.947 s**, 4 x 19 **2.115 s**. Elapsed wall time starts at first frame after model initialization;
  these are not video timestamps or live-camera guarantees. Earlier same-model 18-Oct baseline: 28.27 s for 2.5 x 29.
  Absent 4 x 24 did not lock. All positive locks have repeated requested REF in the read logs, no PICK/grasp outputs.
* Accessed both owner-supplied public Drive folders read-only. Product folder's Angiolite photo: 22 detected cartons
  with REF sizes read; 4 x 19 supported one, 4 x 24 four, 2.5 x 29 none. Single-image support only; training overlap
  unknown, not held-out accuracy or PICK. Weekly/Vision contains reports; interactive HTML recaps June-August, not
  a new detection recording. Source copies/listings and annotated audit stay in ignored scratch.
* Validation: **397 passed in 29.35 s**, `results/codex_speed_20261018/pytest_full.log`; cmd.exe startup/exit smoke and
  ASCII/CRLF checks passed. `final_results.json`, `validation.json`, per-run videos/reading logs, `drive_audit/`, and
  `smoke/` in that folder contain evidence. Master inventory SHA-256 remains
  `01253e7d08a3f967a4dbd4465e31070ca6ac7fc1cf125f2de586a36f94edc3a3`. No staging/commits.
* Guide: `docs/FOCUSED_WEBCAM.md`. OPEN: live webcam pose/timing and loss/reacquisition test, owner inspection of edge
  quality, unreadable/occluded details and larger sets of identical designs. Latest-session trials met 1-2 s; older
  view has a 2.115 s case. No universal 2 s claim. 17-Oct frames contributed to Claude's fine-tune, so that clip is not
  held out. Global webcam/RealSense defaults and physical verifier remain unchanged; only the explicit focus profile
  selects this webcam-specific model.

## 2026-10-18 - Claude Code: tight box outlines on the webcam; stress test out of session S (completed)

* Owner: drop the stress test from the session, chase speed and accurate, tight outlines. `DEMO.bat` session S is now
  5 steps without the stress test (menu 6 / TEST_WEBCAM 7, 9 still run it; code untouched). CRLF/ASCII kept.
* New `scripts/bbox_precision_eval.py`: reference outlines (consensus + ends set by eye) and per-setting tightness
  (mean IoU, IoU >= 0.85 share, end error px). Owner's 18-10 webcam session: every model cut box ends (v4 live 45% tight,
  ends 13.7 px off); training labels are whole-spine, the webcam view / scale is the cause.
* Webcam fine-tune of YOLO26 final (server `~/Downloads/exp_webcam_ft_20261018`, 10 frames of the 17-10 session,
  Claude-made labels): on the unseen 18-10 session 85% tight at 736 x 1280, 0 false boxes and 66% tight at 544 x 960
  (~33% faster than v4 1280). D455 regression: 0.88 false boxes per frame at 544 x 960. Not deployed; details and
  models in `results/bbox_precision_20261018/README.md`. Next: more webcam poses, owner-checked labels.
* Tests: 383 passed. Laptop on battery: no speed claims.

## 2026-10-18 - Codex: webcam target-lock view and full-spine outline (local work completed)

* Owner requested reducing PICK-related delay, focusing on one locked target, inspecting terminal/session results and
  outlining the complete visible box. Review latest saved session first. Root owns webcam runner/launcher integration;
  independent geometry work is limited to a new outline module/tests; session audit is read-only.
* Keep visual lock distinct from verified PICK; preserve two-source and printed-expiry requirements for physical
  selection. Never infer hidden box boundaries or use display-only outline refinement as identity evidence.
* Preserve mixed uncommitted changes, inventory master and historical evidence. No commits.
* Added `--lock-only` via `src/box_target_view.py`: one display outline, CHECKING before repeated complete identity
  support, visual LOCKED afterwards with OCR paused. Detection/tracking continue; loss, stale tracking, conflicting
  pending readings or a new request resume reading. Dated requests need the matching date before pausing. This mode
  never instantiates SelectionSession, writes grasp commands, or changes inventory status.
* New display-only `src/box_outline.py` follows supported carton sides/ends beyond printed colour seams. An unresolved
  end retains detector corners; uncertain sides, image clipping and increased neighbour overlap fall back. Tracking,
  OCR and grasp retain detector geometry. Header sits above the image rather than covering box ends.
* DEMO menus 3/4/5, TEST_WEBCAM 4/8 and TASK_DEMO live use visual mode; DEMO V retains verified PICK, S/6 remain
  verification tests. Removed the unmeasured 1-2 s promise from TASK_DEMO. Guide: `docs/TARGET_VIEW.md`.
* Read-only audit of saved session `demo_20261017_193144_697/sesi_20261017_193153_220`: Conqueror text matched but no
  second source; first dated Sled Bag stress request timed out (not a full 20-box evaluation); inventory had no `pos`
  map. Saved terminal showed Ctrl+C during preflight followed by false READY. DEMO now rejects all nonzero exit codes,
  including the negative Windows interruption code. Original session/evidence untouched.
* Validation run 17 Oct, final review 18 Oct: **383 passed in 152.34 s**, log
  `results/codex_target_view_20261017/pytest_full.log`. This includes 29 new visual/outline tests. Real cmd.exe startup,
  exit-code branching (0/1/-1073741510), ASCII/CRLF checks passed in `smoke/checks.json` under the same scratch folder.
* Real-model Conqueror replay: 120 frames, 10 OCR reads, visual target #15 held, process exit 0. Evidence:
  `replay_checked/checks.json`, `target_view.jsonl`, `run.log`, `preview.jpg`, `target_vis.mp4`. No PICK/grasp outputs;
  inventory copy and master still SHA-256 `01253e7d08a3f967a4dbd4465e31070ca6ac7fc1cf125f2de586a36f94edc3a3`.
  Replay logs distinguish video time from elapsed wall time; model startup is excluded. This was a functional replay,
  with other validation work running, not an AC-powered live latency benchmark.
* OPEN: live webcam test on charger, current-pose map review, lock loss/reacquisition at the physical shelf, and edge
  quality across multiple boxes. No guarantee of 1-2 s or exact full outlines for ambiguous/occluded boxes. The active
  v4 model is unchanged; owner label review, YOLO26 deployment decision and physical grasp work remain separate.

## 2026-10-17 - Codex: external webcam as current demo camera (completed)

* Owner requested using a normal external USB webcam for now. Scope: DEMO.bat / TASK_DEMO.bat, camera-aware demo preflight and its
  tests, session/follow-up guidance. Use the existing webcam profile (v4 OpenVINO 736 x 1280, requested 1920 x 1080);
  preserve two-source PICK, inventory copies, isolated outputs and all pre-existing uncommitted edits.
* No commits. RealSense support stays available separately; current webcam grasp output is pixels only.
* DEMO defaults to the webcam profile; TASK_DEMO defaults to webcam even if D455 is connected. Preflight briefly
  checks the configured webcam frame/resolution and releases it; it does not import the RealSense SDK for webcam
  backends. Missing webcam is FAIL, lower-than-requested resolution is WARN. Explicit RealSense profile still works.
* DEMO menu 5 asks for a webcam recording instead of defaulting to historical D455 evidence. Session pytest uses a
  fresh temporary directory inside the session. Updated TEST_SESSION_GUIDE, REMAINING_WORK and CODEX_FOLLOWUP docs.
* Validation: **354 passed in 33.94 s**; log results/codex_followup_20261017/pytest_webcam_final.log. Real cmd.exe
  startup/exit and missing-video checks passed, confirming msmf / auto / 1920 x 1080, model input 736 x 1280 and isolated
  outputs; master inventory hash unchanged. Both changed launchers are ASCII/CRLF. Smoke logs: webcam_smoke/ under
  the same scratch folder. No physical webcam test or FPS measurement; owner still needs charger and shelf setup.

## 2026-10-17 - Codex: remaining-work fixes and YOLO26 candidate preparation (completed local work)

* Owner requested continuing unfinished work and fixing remaining issues. Scope: safe demo/session outputs and current
  config, review of target-lock / PICK / grasp integration, and preparation of the YOLO26 laptop candidate without
  switching the live model. File scopes are separated between workers; this entry and final validation are coordinated
  by Codex. Existing Claude and Codex edits remain uncommitted; no staging, commits or ownership reassignment.
* Preserve two-source PICK, required printed expiry, verified inventory state and historical evidence. Human label
  review, physical camera/arm validation and the scanner approach decision remain with the owner/team.
* Fixed DEMO.bat: current RealSense config copied into a fresh output folder per launch, isolated logs/screens/grasp,
  preflight uses that same config/inventory, inventory-derived request plan, missing replay/config/copy error handling.
  Changes also in scripts/sesi_config.py and scripts/demo_preflight.py; live v4 unchanged.
* Fixed grasp frame pairing: src/box_camera.py never substitutes another frame's depth; src/box_stream.py pins the
  delivered colour/depth/intrinsics through slow detection/OCR and reconnects. scripts/test_webcam_box.py consumes
  that pair and includes located/decoded barcode polygons in no-grip regions (location is not identity evidence).
* Fixed src/box_grasp.py metric dimensions/gaps to use both focal lengths; src/box_crops.py rectification at 45 degrees;
  src/box_lock.py falls back after partial-only readings and no longer calls expiry-pending two-source evidence "1 source".
  Tests added/extended; docs/GRASP_OUTPUT.md and docs/TARGET_LOCK.md updated. PICK/expiry verifier rules unchanged.
* New scripts/prepare_yolo_candidate.py: downloaded final YOLO26 weights match server SHA-256; exported fixed
  OpenVINO [1,3,544,960] and checked two task photos in isolated scratch. .pt photo profile: Braun PICK (text + REF),
  CHROMA candidate; fixed OpenVINO: neither PICK. Candidate not activated. Details: docs/CODEX_FOLLOWUP_20261017.md.
* Validation: full suite **350 passed** in 38.31 s with fresh workspace --basetemp and -p no:cacheprovider. Initial
  default-temp run had 301 passes / 28 fixture PermissionErrors from an inaccessible existing Windows temp folder.
  Full log: results/codex_followup_20261017/pytest_full_final.log. No physical camera/arm test or timing benchmark;
  laptop AC status was 0 and owner confirmed charger disconnected. No commits or staging.
  Launcher startup/exit and missing-replay guard also passed real cmd.exe smoke checks (logs in
  results/codex_followup_20261017/demo_smoke/); no camera was opened.
* OPEN: charger-powered laptop FPS/shelf A/B, owner review of Claude labels/outlines/audit places, original/closer CHROMA
  photo, new-brand full training after review, physical expiry/depth tests with the team, written scanner approach decision.

## 2026-10-17 - Claude Code: open items of 16-10 (second sources, size tables, fair YOLO comparison, shelf A/B) (completed)

* `src/box_ref.py` `VALID_SIZES`: Terumo Accuforce / Ryurei / Ultimaster Nagomi ordering tables (terumo-europe.com,
  read 17-10); a REF decoding to a size Terumo does not make counts as "not read" (like `_x100`). Shelf clip audit:
  wrong REF 7 -> 0, right REF unchanged; Accuforce 2.75 x 20 (K16) now PICKs (2 of 3 server replays; text + REF
  DC-RM2720 in the verify log). Tests in test_box_ref.py.
* `scripts/second_source_audit.py` -> `results/meeting_next/second_source_audit/` (README): the 11 boxes still without
  PICK carry only a DataMatrix / 1D barcode / tiny REF; forced whole-spine OCR and the barcode digits cut out and enlarged
  gave 0 REF and 0 GTIN. 9 of them are in the verified GTIN catalog: a scanner or closer view gives the 2nd source.
  The audit uses an inventory COPY with 9 box places set by Claude by eye (marked in the note column).
* YOLO comparison (`results/meeting_next/yolo_compare/`, server `exp_yolo_compare_20261016`): fair-start control
  YOLO11 from yaml + COCO weights, batch 4 = 0.679 mAP50-95 (YOLO11 DOTA 0.708, YOLO12 0.645, YOLO26 0.746). Far
  detection now matched per box (`far_eval.py`, 20 reference spines = consensus of the 12 fold models, checked by
  Claude, owner check pending: `gt_ref_preview.jpg`) at the laptop input 544 x 960: perfect frames v8 64%, v11 6%,
  v12 46%, v26 100%; the box COUNT hid a missed + false box (YOLO11 960).
* YOLO26s-OBB final trained like the 14-Oct YOLO11 final (server `exp_yolo26_final_20261017`). Shelf A/B on the server
  (`results/meeting_next/shelf_ab_20261017/`, three runs at the same time, server heavily loaded so times are 3-5x the
  laptop): v4 8 of 19, YOLO11 final 9/20, YOLO26 final 8/20 PICK, 0 wrong box in all; YOLO26 counted all 20 boxes.
  Not switched: needs an OpenVINO laptop run on the charger + the two new-brand photos, owner's decision.
* `src/box_detector.py` `fixed_input` (config `model.fixed_input`, default off): a .pt model keeps [h, w] with the full
  letterbox, like the fixed OpenVINO export (v4 on a test frame: 20 boxes OpenVINO, 20 fixed .pt, 17 square-960 .pt).
  Tests in test_box_detector_input.py.
* Task 2 (CHROMA): the WhatsApp photo is 1108 x 1477; no barcode on it decodes, the REF is ~6 px. Stays candidate;
  needs the original / a closer photo, and CHROMA GTINs are not in the verified catalog.
* Tests: 329 passed. Laptop was on battery today: no laptop timings were taken.
* OPEN: owner check of the Claude-made labels / reference outlines / audit places; scanner decision; YOLO26 laptop run.
* Short version for Codex (incl. the uncommitted mixed working tree on `codex/cvat-expiry-review-20261014`):
  `docs/CODEX_BRIEF_20261017.md`.

## 2026-10-16 - Claude Code: meeting actions (target lock, FPS, crops, confusion matrix, YOLO comparison) (completed)

* Target lock `src/box_lock.py` + `scripts/test_webcam_box.py` (default on with an inventory, `--no-lock` / config
  `selection.lock_target`): only the locked box is read, locked by its place in the shelf map (nearest detected box
  to the mapped spine centre after the median camera shift; works with missed detections), else slot, else look;
  PICK rule unchanged. "Not the target" needs 2 consistent readings; a box whose size text matches stays locked when
  only a REF / GTIN disagrees ("code doubt"). `docs/TARGET_LOCK.md`. Session starts searching at once
  (`SelectionSession.start_searching`, count in background).
* Shelf map `scripts/rak_inventaris.py peta` (menu P in TEST_REALSENSE / TEST_WEBCAM, asked in TASK_DEMO task 3):
  updates only slot + place (`pos`, new inventory field) + look of verified rows (identity / check status untouched,
  backup written). Found on the way: the old `order` column was the track creation order, not the slot.
* Lock A/B on the laptop (charger, 15-Oct D455 stress recording, same plan): lock 8/20 PICK, median 4.2 s, slowest
  10.0 s; no lock 8/20 (same boxes), median 9.5 s, slowest 66 s; box locked 0.1-0.3 s; 0 wrong box.
  `results/lock_test_20261016/README.md`. Limit left: small REF print at shelf distance (REF scale table in the doc).
* FPS badge top right; PICK crops panel (spine / barcode located or decoded / size label + structured output)
  `src/box_crops.py`, saved per PICK, barcode position into grasp.jsonl.
* `scripts/confusion_identity.py` -> results/meeting_next/confusion (out-of-fold 14 Oct: 0 wrong PICK of 1,276;
  live 15 Oct: 8/20 PICK, all 8 on the asked box, checked on the verify log).
* Server: `~/Downloads/exp_yolo_compare_20261016` (YOLOv8/11/12/26-s OBB, same 3 folds and recipe as 14 Oct; YOLO12 has
  no published OBB weights -> yaml + COCO weights) and `~/Downloads/exp_lock_20261016` (lock vs no-lock replay of the
  15-Oct stress recording, .pt on CUDA). Videos of results/ moved to `~/Downloads/video_archive_laptop_20261016`
  (SHA-256 checked, MANIFEST.sha256; `arsip_video_20261016/LANJUTKAN_ARSIP_VIDEO.bat` resumes).
* YOLO comparison done (`scripts/yolo_compare_table.py --dir results/meeting_next/yolo_compare`, server
  `results.json` + `far_detection.json`): mAP50-95 3-fold v8 0.700, v11 0.708, v12 0.645 (no OBB weights, batch 4),
  v26 **0.746**; laptop FPS 15.8 / 16.9 / 11.2 / 16.1; D455 shelf (20 boxes, imgsz 960) frames with exactly 20:
  2% (v8 adds duplicates) / 66% / 33% / **96%**. Far detection is reported as exact / fewer / more, never a mean
  count (extra boxes would hide missed ones). Not switched yet: YOLO26 first needs training on all data + shelf A/B.
* Tests: 314 passed.
* Fixed 16-10: the slot rule needed all 20 boxes detected (the server .pt model saw 17-18) and the look cannot tell
  siblings apart (3 Accuforce 0.97, 2 Angiolite 0.89-0.90) -> place rule above. The server lock A/B was stopped for this
  (not representative); the laptop A/B replaces it.
* OPEN: owner / mentor decision whether the arm may approach a box locked with 1 source, with the barcode scanner as the
  2nd source before the basket (rule unchanged until then). Product size tables from the makers' catalogues so
  impossible REF sizes count as "not read". Full 5-fold training with the two new brands.

## 2026-10-15 (afternoon) - Claude Code: mentor tasks 1-3, two new brands, safer REF reading (completed)

* Mentor's request: text in, one bounding box out (Task 1 "Braun, DCB, 2.75mm, 30mm", Task 2 "Chroma, 2.75 , 33" on the
  13-Oct WhatsApp photos; Task 3 = live shelf, our assumption). Final: Task 1 **PICK** (text + REF 5023243), Task 2
  candidate on the right box (REF ~6 px, unreadable), Task 3 PICK (webcam 6.8 s, D455 recording 11 s).
* `src/box_verifier.py` + the four configs' `catalog:`: products `chroma` (biosensors), `sequent please neo` (b braun),
  aliases incl. "braun dcb" (bare "dcb" deliberately not: Agent is a DCB too). Before this the OCR did not know CHROMA.
* `src/box_ref.py`: B. Braun REF table (50232 + length code + diameter code, official brochure 6050333 p.7) and CHROMA
  `BCR-<dd><ll>`, both in the new `CODED` list, matched only as a whole code (no digit glued before / after): real
  misreads "NEFE50232243" / "NE502324246" gave plausible wrong sizes without it. Tests in test_box_ref.py.
* `src/box_evidence.py`: narrow spines enlarged 1.5x before the whole-spine OCR (`FULL_BOX_UPSCALE`), factor chosen on
  the 32 non-target boxes of the two photos (REF 9/32 -> 13/32, 0 wrong). Applies live too: stress replay below.
* `scripts/test_webcam_box.py`: target-only view (`--view`, key v; photos redraw on v); blue candidate only when its
  evidence covers the requested size (ranked by combined_score). `scripts/demo_foto_target.py`: no in-process patching
  any more, `--show`, extra args passed through. New `TASK_DEMO.bat` (tasks 1-3, camera choice) and `TEST_WEBCAM.bat`;
  TEST_REALSENSE.bat / TASK_DEMO.bat now take `config\box_pipeline_config_realsense.yaml` (the evidence copy stays
  untouched; it lacked the new catalogue).
* Labels: 8 + 27 boxes traced on image edges (labeling by Claude; owner checks the previews in
  `results/task_20261015/training_data/preview`). Target boxes greyed out of the training images.
* Quick fine-tune on the server: `~/Downloads/exp_newbrands_20261015` (own folder; master labels, exports and runs only
  read): v4 + 196 photos (2 classes) + the 2 new photos x6, 40 epochs. Model `models/box_v4s_nb1015*` used for the task
  photos only; the live demo stays on v4 until the full 5-fold training + identity safety evaluation.
* Tests: 303 passed. Stress A/B on the 02:21 recording (only the OCR scale differs): 1.0x 7/20, 1.5x 8/20 PICK, 0 wrong. Open: full training, more Braun / CHROMA photos, expiry
  labels for the two photos (not drawn yet), DEMO.bat still uses the evidence config.

## 2026-10-15 - Codex: student explanation and Gemini context (completed)

* Reviewed architecture, active configuration, key source paths, training split and the 14 October evaluation report. Created Indonesian undergraduate teaching material, a self-contained Gemini prompt and comparison rubric, and review notes in workspace `project_brief_20261015/`, outside both repositories.
* Clarified weighted evidence versus statistical independence, current two-class demo versus the three-class candidate, burst splitting versus whole-session separation, and working-tree depth/grasp code versus physical validation. No pipeline, model, label or inventory changes; preserved other assistants' changes. No external messages or commits.
* Validation: current local full suite, 282 passed in 30.67s. Training/evaluation metrics in the material remain the documented 14 October snapshot; no new camera/robot experiment or server audit was run. Open: live date tests, fair model comparison, deployment-domain data and physical grasp validation.

## 2026-10-14 - Codex: CVAT audit, remaining expiry review and three-class training

* Checked the supplied 33-photo CVAT XML ZIP with rotated OBB geometry. The server already had this batch imported/converted; preserved its newer specs and added three missing visible product/logo panels.
* Reviewed the remaining 97 expiry photos individually; server/laptop snapshot now has 196/196 completed specs and 1,489 expiry labels. Corrected ten spine regions in five shelf photos and date ownership at Agent/Sled Bag boundaries. Backups retained. No inventory state changed.
* Readiness passed: 196 seeds, folds 66/65/65, zero new geometry problems/crashes (49 existing accepted border warnings). Synced 789 master files with SHA-256 checks; verified all 1,176 training-label copies against the frozen snapshot.
* Training completed: three 120-epoch folds plus final 200 epochs, batch 8, 70 minutes. Accuracy gate against v6 FAIL: box mAP50-95 0.706 -> 0.666; size_label 0.719 -> 0.697. Configurations also differ (v6: five 200-epoch folds). Do not replace the demo model.
* Out-of-fold identity safety evaluation PASS: 116/123 detected, zero wrong MATCH over 1,276 wrong-identity requests (87 same-product/different-size). Correct requests: 13 MATCH, 42 candidate, 61 confirmation. Fixed evaluator's three-class crash by ignoring expiry output in identity evaluation; regression test and full suite: 271 passed.
* Owner confirmed concurrent server label review by Claude late in this run. Stopped further master-label edits; training/evaluation inputs are frozen and checked. Final master hashes remain unchanged from our snapshot. No commits made.
* Evidence: docs/CVAT_EXPIRY_REVIEW_20261014.md; labeling/audit_local/cvat_20261014/ (relative to workspace); server audit/codex_20261014/. Candidate weights and final 33-photo label ZIP are available locally. Guide/checklists updated; launcher completion text corrected locally.
* Open: coordinate any further label revisions with Claude. Physical D455 shelf tests, date-specific Sled Bag requests 2/16/0, and new rack recordings still require the owner at the shelf. The identity evaluation does not validate date-specific live PICK.

## 2026-10-14 (night) - Claude Code (laptop): step-by-step guide for the remaining work

* `docs/id/PANDUAN_SISA_PEKERJAAN.md` (owner's working copy) and `docs/REMAINING_WORK.md`: task 0 install tools, task 1 CVAT
  correction of the 33 photos, task 2 date review + 3-class training, task 3 shelf tests (incl. Sled Bag date test 2 / 16 / 0).
* Found while writing it: every date tool numbers the boxes from `label_specs/`, so boxes corrected in CVAT
  (`labels_reviewed_obb/`) were invisible to them and `mulai_training_3kelas.sh` would stop ("cek kelas 2 manual"). New
  `labeling/tools/reviewed_to_spec.py` converts them back into the spec and re-proposes the dates; `review_tanggal.py` now
  skips box drafts, prints the sheet path (VS Code Remote-SSH) and counts all photos instead of a fixed 163. Tested on a copy of
  the project (CVAT-style correction -> import -> convert: geometry 0.0 px off, queue correct). CVAT runs on server port 8080.
* Open: owner runs `RUN_ON_SERVER.bat langkah9_tools_review` (package already uploaded; remote writes are the owner's).

## 2026-10-14 (evening) - Claude Code (laptop): audit, server comparison run, commit

* Folder move is DONE (the entry below is outdated on this point): `mackay_vision\code` and `\labeling` are real folders, the old
  paths are junctions. Both repos `git fsck` clean, 268 tests pass. Parent `README.md` updated.
* Server comparison run on the real manifest (`labeling\server_results\langkah7_manifest.txt`, 14 Oct 04:00) with
  `tools/compare_server.py`; report in `labeling\server_results\COMPARE_SERVER_LAPTOP.md`. Server 51 done / 112 auto, laptop
  76 / 87; 104 expiry specs differ in content (77 are `auto` on both sides, so the server changed them, probably
  `rapatkan_label_tanggal.py`); 26 are `auto` on the server but `selesai` on the laptop (the 11 Oct batch rule); 1 the other way.
  Date tools exist only on the server (`review_tanggal.py`, `rapatkan_label_tanggal.py`, `cek_tanggal_terlewat.py`,
  `bandingkan_model.py`, ...); `labels_final_obb/IMG_20260923_132329_751.txt` differs.
* SSH key installed by the owner (`ssh trse-server` works without a password). Server copy pulled read-only to
  `labeling\server_copy_20261014\`. Finding: the server is newer (12 Oct 02:31-02:56) and built on the laptop's 76: it fixed the
  hourglass-as-"8" bug, tightened the iVascular date labels and deliberately reopened 26 photos with missed dates. So the laptop
  took the server's expiry specs, `labels_final_obb` and date tools (laptop copy kept in
  `labeling\archive\laptop_before_server_merge_20261014\`); labels are now identical. Exception: `labeling_progress.csv` is newer
  on the LAPTOP (7 photos re-checked 8 Oct = `selesai`; the server still has `perlu dicek manual`, likely why v6 used 156 photos).
* 33 `New image` photos (28 Sep 16h) put in the label queue: copied to `raw/`, v4 drafts (`box_v4s.pt`, 1280, cpu) via
  `pred_to_spec.py` (note SEDANG DIKERJAKAN, out of training), expiry proposals (19 dates), batch
  `labeling\batches\baru_20260928_16h` with `REVIEW.md`. They are one-box close-ups (~40 boxes, not ~400); v4 drafts include the
  drink bottle and monitor as boxes. Seed set unchanged (51 photos), the 33 are pool "sedang dikerjakan".
* Fixes: `labeling/tools/auto_expiry.py` crashed on a photo with 0 boxes and on very thin tiles; `export_datasets.seed_state`
  let tool-reviewed labels into training without the expiry review (now same rule as specs; verified on simulated input).
  `code/src/box_expiry.py` got the server's hourglass fix (`82029-03-24` was dropped, so a dated Sled Bag request could not PICK);
  2 new tests, 270 pass. The live pipeline is not re-tested with the camera.
* Server sync DONE: the owner ran `labeling\RUN_ON_SERVER.bat langkah8_sync_laptop` (14 Oct 06:26): 4 server files backed up to
  `~/Downloads/cadangan_sebelum_sync_laptop_20261014.tgz`, 33 photos into `raw/` (201 files), 278 files extracted, batch rebuilt.
  Checked with a fresh read-only manifest: 640 of 644 files identical, expiry status 51 / 145 on both sides, the 33 photos
  sha1-identical. Remaining differences are docs only (server keeps 3 Indonesian guides at the root; the laptop root
  `PANDUAN_TRAINING_3KELAS.md` has a newer "Status 11-10" section). From now on edit labels on the server only.
* Push: branch `claude/sync-20261014` is on GitHub in both repos (PRs not opened). The old labelling remote
  `Saca2346/mackay-med-robot-vision-` never existed; the owner created `Saca2346/mackay-med-robot-vision-labeling` (private),
  now `origin` of `labeling\`, with `main` (first commit) and the branch pushed. History checked: code and docs only (72 files).
* Missing locally, not needed by the box pipeline: `data/test_assets/synthetic_shelf.mp4` (`scripts/generate_test_assets.py`),
  `data/book_db.sqlite`. The 3-class model and v5/v6 are only on the server.
* Commit: all work since 8 Oct committed on branch `claude/sync-20261014` in both repos (not pushed). The labelling repo got a
  whitelist `.gitignore` first (it had none; `git add -A` would have added the photos).

## 2026-10-14 (later) - Claude Code (laptop): folders, English, server comparison

* Owner decisions: one parent folder `Downloads\mackay_vision\` with `code\` + `labeling\`; English names with the old names kept as
  one-line wrappers; compare server and laptop label data before choosing a master.
* Folder move NOT done yet: the first attempt with PowerShell Move-Item half-moved the repo (62 files) because a program held `.git`;
  everything was moved back with robocopy and verified (31,967 files, `git fsck` clean, 268 tests pass). The move is now a script the
  owner runs with VS Code / Claude closed: `Downloads\MOVE_TO_MACKAY_VISION.bat` (cmd `move` = rename only, junctions keep old paths).
* English entry points: `TEST_REALSENSE.bat`, `TEST_LIVE_LOCAL.bat`, `TEST_ROBOT_LAPTOP.bat`, `TEST_CAMERA_TO_SERVER.bat`; labelling
  repo `RUN_ON_SERVER.bat` (outputs to `server_results\`). Old `UJI_*.bat` / `SERVER_JALANKAN.bat` forward to them (tested).
* Docs: English `README.md`, `docs/BOX_PIPELINE.md`, `CHECKLIST_DEMO.md`, `LIVE_TEST_LOCAL.md`, `LIVE_TEST_CHECKLIST.md`,
  `CAMERA_TEST_PRODUCT_LIST.md`; Indonesian originals in `docs/id/`, superseded docs in `docs/archive_id/` (references updated).
  Labelling repo: `docs/LABELING_TOOLS_GUIDE.md`, `docs/TRAINING_3_CLASSES.md`, new `README.md`; root clutter moved to `archive\`
  (list in `archive\MOVED_FILES_20261014.csv`) and `server_results\`.
* Server comparison: `server_scripts/langkah7_manifest.sh` (read-only) + `tools/compare_server.py`; tested on a simulated list
  (found exactly the 2 injected differences). Not run on the server yet.

## 2026-10-14 - Claude Code (laptop)

* Sled Bag by expiry: a request may contain a date (`permanent sled bag 2029-03-24`); PICK only after that printed date is read.
  Files: `src/box_verifier.py`, `src/box_inventory.py`, `src/box_demo.py`, `scripts/test_webcam_box.py`, `scripts/demo_request.py`.
  Tested: `tests/test_expiry_request.py` (8 tests) + full suite 268 passed. Not tested live with the camera yet.
* Box list in the cmd: one number per box (Sled Bags by date), 0 = any Sled Bag (`scripts/demo_daftar_kotak.py`).
* Recorded test session: `DEMO.bat` menu S (hardware check, tests, calibration, hardware test 1, 20-box stress test, random
  requests, report). New: `scripts/rekam_layar.py`, `scripts/sesi_config.py`, `scripts/ringkas_sesi.py`. Not run live yet.
* Open: server and laptop label data differ (server: expiry status 51 done / 112 auto; laptop: 76 done). Decide which is master
  before the next training (see `docs/REMOTE_SERVER_CLAUDE_CODEX.md`).
* Open: 13 rows + 4 pictures from Claude's replays (13 Oct 16:17-16:32) are in `results/bukti_laporan_20261008`; cleaned copy in
  `results/demo_20261012/replay_menu5_analisis/`, owner decides whether to apply it.
