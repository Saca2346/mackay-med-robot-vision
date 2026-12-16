# Handoff log (Claude Code, Codex, people)

Newest entry first. One entry per finished piece of work: date, who, what changed, how it was tested, what is open.
The log of the work before this branch (7 Oct - 14 Dec 2026) is `docs/HANDOFF.md` in the tag
`archive/aipc-rescue-20261213` (the branch of that name was deleted on 15 Dec; `git show archive/aipc-rescue-20261213:docs/HANDOFF.md`).

## 2026-12-16 (night) - Claude Code (desktop session): GTIN pairing + location mode run; 32 draft catalogue rows

* Run on the RTX 5060 Ti desktop (worktree `C:\mv_eval`, venv of `C:\mackay`, test data linked): `pair_gtin_size.py`
  on Leo's 67 photos: 110 barcodes, 89 GTINs, 80 not in the catalogue, 43 with one agreed size; method check 8 / 8.
  Same script on the 209 shelf stills (Task 3 + 3 webcam sets): 206 / 206 sizes equal the catalogue, no new GTIN.
  Two decoded GTINs fail the GS1 check digit (`05413206912411` on the Nagomi 3 x 24 box, `00763000722858`): misreads.
  `pair_gtin_size.py` now rejects a GTIN that fails the check digit (zxing-cpp does not check the (01) element): not
  paired, not drafted, listed in `rejected.csv`. Rerun on the same photos: Leo's 1 read rejected (`00763000722858`),
  shelf stills 9 reads rejected (`05413206912411`, 0 drafts left), every other GTIN and size unchanged. Tests:
  `tests/test_pair_gtin_size.py` (every catalogue GTIN passes, the two misreads fail, GS1 parse, split).
* Method check of `pair_gtin_size.py` only against catalogue rows with `verified=1` (it used every row: after the 32
  drafts were added it read 46 / 46, 38 of them against its own drafts). A GTIN that is a catalogue draft is drafted
  again, marked "already in data/gtin_catalog.csv as verified=0" with "same size" or "SIZE DIFFERS". Rerun on Leo's
  photos: method check 8 / 8, 79 drafts, the 32 catalogue drafts read again with the same size (0 differ). 497 passed.
* Owner (16 Dec): the 32 drafts of catalogue products with a read size added to `data/gtin_catalog.csv` with
  `verified=0` (agent 15, nc emerge 17; crops checked by Claude for agent 3.5 x 20 and nc emerge 3.5 x 15; all 32 follow
  the brand's GTIN numbering order). They do not count for MATCH until the owner verifies them (`box_verifier.py`).
  Not added: 6 GTINs of these products without a read size, 42 drafts of products outside the 14 names.
* `slot_mode.py` (81 requests + 21 absent): CURRENT 72 / 81, median 1.54 s, max 5.87 s; SLOT + one-box verify 74 / 81,
  median 1.81 s, max 4.10 s, absent answered in 0.08 s; LOCATION (no OCR) 81 / 81 but 60 / 60 wrong boxes when the box
  moved, where the one-box verify refused 60 / 60. 0 wrong boxes in CURRENT and SLOT.
* Tests: 491 passed. Not run: `RUN_FULL_EVAL.bat`, `catalog_report.py`.

## 2026-12-16 - Claude Code (laptop session): desktop evaluation kit, GTIN pairing, location mode (`eval/`, `RUN_DESKTOP.md`)

* Owner (16 Dec): test on every image, accuracy and time, on his GPU desktop (`C:\Users\User\Documents\Mackay_Vision`),
  from GitHub; draft GTIN rows for the products outside the catalogue.
* `eval/RUN_FULL_EVAL.bat`: the reader's own modes with `final_1208.py` FINAL_FLAGS: every box counted (`score` Tasks
  1-2, `task3`, `live` 3 webcam sets: `--stop-at-pick 0 --focus -1 --expand 0`), `drive` (Leo's 39 photos), timing
  (`time`, `task3` with the defaults). `results\` = a junction to `eval\data\results` (test data zip from the team
  Drive, hospital photos, ignored by Git). `aipc/tasks/task3_positions.json` (box -> centre x of the 29 Oct shelf
  stills, from the AI PC) added: `task3` scores with it.
* `eval/pair_gtin_size.py` + `eval/PAIR_GTIN_SIZE.bat`: GS1 barcodes decoded with zxing-cpp, each paired with the
  detected box that holds it, that box read with the reader's full read; `gtin_draft.csv` (verified=0) and
  `check_catalog.csv` (pairing vs the owner-verified catalogue). Laptop check (no model): 113 barcodes / 103 GTIN reads
  on Leo's 39 photos, 47 unique GTINs of products outside the catalogue; FDA GUDID knows 1 of 47 (Permanent Sled Bag),
  so the sizes must come from the photos or the hospital's master list. On the "Xience Skypoint" photo the barcode read
  is a Boston Scientific GTIN: the file name is not the product of every box.
* Tested: the barcode part of `pair_gtin_size.py` on the laptop (Synergy photo: 9 GTINs); `.bat` files ASCII + CRLF;
  `pytest tests -q` without the 3 files that load models: 476 passed on the laptop. NOT run: the eval and the pairing with the model (no model runs on the laptop): first run on
  the desktop.
* Open: the eval results; the owner's review of every draft GTIN row.
* Location mode (owner, 16 Dec): `eval/slot_mode.py` + `eval/RUN_SLOT_MODE.bat`. Per Task 3 / webcam-set request,
  same photo: CURRENT reader; SLOT = inventory lookup -> slot -> only that box read with the reader's own `full` and rules
  (text rule's shelf uniqueness from the look's skim), fallback to the current reader when not MATCH, "not on the shelf"
  from the inventory for absent products; LOCATION = the slot's box unread; MOVED = the slot points at the neighbour
  (the one-box verify must refuse it). Laptop check (no model): the slot lookup maps 20 / 20 Task 3 requests and
  40 / 40 webcam-set requests to exactly their box, 21 / 21 absent requests to no slot. Location is NOT evidence: the
  map in this data is right by construction; a picking rule that trusts it would need the owner's written decision
  (AGENTS.md rule 1). Not run with the model yet.
* Results per catalogue product / GTIN (owner, 16 Dec): `eval/catalog_report.py` (last step of `eval/RUN_ALL.bat`)
  reads the result files only (no model): per product of `PRODUCTS` and per row of `data/gtin_catalog.csv`, right /
  asked and wrong boxes (every-box runs), time to PICK (defaults), location mode, Leo's photos, barcode size check;
  tested sizes without a GTIN row listed. Checked on the laptop with the AI PC outputs of 10 Nov (`rd_zh`, `fqzg*`).

## 2026-12-15 (evening) - Claude Code (desktop session): license AGPL-3.0

* Owner (15 Dec): the public repository is under the GNU AGPL-3.0 (`LICENSE`, the FSF text): the detector is trained and
  run with Ultralytics YOLO (AGPL-3.0). README: License section with the third-party parts (PP-OCR models Apache-2.0);
  the HTTP API's `/health` gives `license` and `source` (AGPL section 13). Hospital data is not covered (not in Git).
* Tested on the Windows desktop (RTX 5060 Ti) after rebasing on ec9f89d / 93658ed: 491 passed; `check_kit.py` KIT
  READY with the new GPU OCR check (`OCR sessions 3, on the GPU 3; one read 17 ms`), so that check also passes on a
  Windows GPU.
* Owner (15 Dec): PR #5 (this branch) merged into `main`. `main` before the merge (384 files, the research tree) is the
  tag `archive/main-20261215`. `main` is now the default branch; README, kit/README and AGENTS.md clone `main` (no
  checkout of `claude/clean-model-20261214`, which stays for clones made before).

## 2026-12-15 (evening) - Claude Code (laptop session): kit check tests that the OCR really runs on the GPU

* ec9f89d: `kit/ocr_gpu_check.py`, run by `check_kit.py` with a GPU after the OCR models are in place: loads the OCR as
  the kit's OCR processes do (no torch), reads one drawn size text, checks every onnxruntime session is on
  `CUDAExecutionProvider`; else `WRONG  OCR not on the GPU` + the fix per OS, not KIT READY (the silent CPU fallback of
  12d53b0 no longer passes).
* Tested on Ubuntu 24.04 + RTX A5000 (a scratch clone, used only as a Linux test machine): KIT READY with `OCR sessions
  3, on the GPU 3; one read 10 ms`; `CUDA_VISIBLE_DEVICES=` -> exit 2 (`on the GPU 0`); `pytest tests -q` 491 passed;
  the 6 examples (at e85763a) all right. Not tested: the new check on a Windows GPU.

## 2026-12-15 (afternoon) - Claude Code: fully local kit, API for other programs, live view, no cuDNN error boxes

* Owner (15 Dec): the repository must run on any desktop on its own, without the AI PC (no SSH / remote), and be easy to
  integrate. Old branches deleted: `claude/live-webcam-calibration-20261023` and `claude/sync-20261014` (merged, nothing
  unique), `claude/aipc-rescue-20261213` (its code is identical here; kept as tag `archive/aipc-rescue-20261213`).
  Remaining: `main` (full history, base of PR #5) and this branch.
* Windows, torch cu130 + pip cuDNN 9 (12d53b0): the main process loaded the pip cuDNN beside torch's own and Windows
  showed 4 "entry point not found" boxes (`cudnn_engines_*`, `cudnn_heuristic`, `cudnn_adv`). `aipc_tasks.py` now
  preloads only the CUDA 12 DLLs when torch is already loaded on Windows; `ocr_worker._cudnn_sublibs` loads with
  `SetErrorMode(SEM_FAILCRITICALERRORS)`. Tested: no box and no "Failed to load" line; OCR still on the GPU (PICK 1.1-1.5 s).
* `models/ocr/` + `kit/ocr_models.py`: RapidOCR downloads its models from modelscope.cn, which this desktop could not
  reach (connection refused, also outside any sandbox): a fresh PC there could read no text. The same three ONNX files
  (SHA-256 as rapidocr 3.9.2 checks, Apache-2.0) are in the repository and copied into the package by `check_kit.py` and
  `vision_api.py`. Tested: the package's models deleted, `check_kit.py` restored them offline, KIT READY.
* `kit/vision_api.py`: `Vision()` loads once, `pick(path or numpy image, request, ...)` returns the `result.json`
  dictionary; `serve` = JSON over HTTP (`GET /health`, `POST /pick`), `kit/7_API_SERVER.bat`. `run.py` now calls the same
  code (no second copy of steps 1-6). Tested: the 6 examples through `run.py` (same boxes as before), `--depth` +
  `--intrinsics` + `--look same` (xyz, point cloud, look), the library (7 requests, one load of 7 s, PICK 0.8-1.5 s,
  a numpy image) and HTTP (path, base64, a bad call -> 400).
* `kit/live_view.py` + `kit/6_LIVE_VIEW.bat`: the read live briefly, the green PICK alone, then a slow replay (detect,
  skim, read, decide, grasp) beside CPU / GPU / RAM graphs; `--drive FOLDER` takes the request from the file name as
  `aipc_tasks.drive()`. Leo's 39 Drive photos: 7 PICK (all checked by eye), 7 catalogue products with no two-source box,
  25 photos of products outside the 14-product catalogue.
* CPU only (GPU hidden, `CUDA_VISIBLE_DEVICES=-1`): the 6 examples right, PICK 3.5-5.5 s. Not tested: a CPU-only
  install (`requirements.txt`), Linux and macOS with these changes.
* Fresh clone from GitHub (02b6e59) into another folder: 491 passed, model hashes as `check_kit.py`, examples right.
* Owner's decision (15 Dec, asked with the findings): the repository made **public as it is**, full history and model
  files included (replaces the 14 Dec rule in `AGENTS.md`). Told before: the history of `main`, the archive tag and
  PRs #1-#5 holds the lab server's address and SSH user name (not in this branch's files); PR refs keep old commits.

## 2026-12-15 - Claude Code: kit on a second Windows desktop (RTX 5060 Ti); GPU OCR on Windows; live monitor

* Desktop: Windows 11, RTX 5060 Ti 16 GB (driver CUDA 13.4), 32 GB RAM, Python 3.12.10; an older venv in `C:\mackay`.
* 74d465c: `check_kit.py` said KIT READY, then every run stopped at `torchvision::nms` on CUDA: torch 2.14.0+cu130 next
  to torchvision 0.29.2+cpu, pulled from PyPI by ultralytics. Setup (Windows and Linux) now installs
  `torchvision==0.29.0` with torch from the cu130 index; `check_kit.py` runs NMS on CUDA and fails with the fix command.
  Tested: the check passes on the fixed venv and fails (exit 1) after reinstalling the CPU torchvision.
* 12d53b0: the OCR ran on the CPU (no CUDA 12 DLLs; torch cu130 brings CUDA 13 only). `requirements_gpu*.txt` add
  `onnxruntime-gpu[cuda,cudnn]` on Windows only (about 1.6 GB). With cuDNN 9.29 from pip, `preload_dlls()` does not load
  `cudnn_engines_tensor_ir64_9.dll` and the OCR fell back to the CPU without an error: `ocr_worker.init` loads every
  cuDNN DLL of that folder (Windows, GPU, OCR processes only). The 6 examples: same decisions and scores, PICK
  3.2-5.2 -> 1.2-2.1 s; kit RAM 3 -> 10 GB, GPU memory about 0.6 -> 4 GB, loading about 5 -> 12-18 s.
* This entry: `kit/monitor_run.py` + `kit/5_MONITOR.bat`, the kit with CPU / RAM / GPU / GPU memory / power every 0.5 s,
  a summary per photo, a chart and a CSV. Used for the numbers above (`kit/output/live_20261215_*`).
* Not tested: Linux with these changes (no Linux machine here; the Windows-only parts are behind `sys_platform` /
  `os.name`); the CPU-only build on this desktop.
* Open: the main process prints 4 harmless `Failed to load ...cudnn_*.dll [WinError 127]` lines per run (its
  `preload_dlls()` runs after torch has loaded its own cuDNN); RAM about 10 GB with 6 OCR processes is a lot for a
  16 GB desktop (`--procs 4`: 7.5 GB).

## 2026-12-14 (night) - Claude Code: reader fixes from claude/aipc-rescue-20261213 (0a06b6b, 7a3cda9); kit setup check

* Same reader code as `claude/aipc-rescue-20261213` 7a3cda9: date order of the skim, rescue read 2.0x scale and 180-degree
  pass for boxes the skim ties to the request, diameters only in 0.25 mm steps. AI PC: 95 of 100, 0 wrong; Task 3 20 / 20,
  median 1.6 s; identity check 0 wrong (details: HANDOFF on that branch).
* `kit/gpu_ok.py` (36f62b5): the GPU build only for compute capability 7.5+ and 6 GB+. Windows setup from a fresh clone on
  the owner's laptop (MX350, Python 3.14): CPU build, newest compatible versions (the exact AI PC versions have no
  Python 3.14 wheels), KIT READY.

## 2026-12-14 - Claude Code: clean branch with the reader, the kit and the models only

* Owner (14 Dec): a GitHub repository with only the model program, runnable on the AI PC and on other desktops that meet
  the minimum specification; repository private with the model files in it; done on a new branch.
* Branch `claude/clean-model-20261214` from `f9deee5`: kept what the kit really loads (traced by running `kit/run.py`,
  `detect.py`, `check_kit.py` on a photo and a webcam still with `--look same`): 28 `src/` modules (+ `box_target_view`,
  `box_demo`, `box_preview` for their tests), 8 reader modules, 2 outline modules, `scripts/test_webcam_box.py`, the box
  configs, `data/gtin_catalog.csv`, `kit/`. Removed: laptop live / RealSense tools and menus, experiments and
  measurement scripts, notebooks, old docs, tests of removed tools. Added `kit/setup_linux.sh`,
  `kit/run_examples_linux.sh`, a new README with the measured minimum specification.
* Tests: 484 passed. Kit from this branch on the laptop CPU: Task 1 mentor photo PICK box 4; angiolite 4 x 29 on the K10
  still: no box verified (correct, not on the shelf).
* Open: the reader fixes under test on 14 Dec (date order, along 2.0x, 180-degree pass) are not in this branch.
