# Handoff log (Claude Code, Codex, people)

Newest entry first. One entry per finished piece of work: date, who, what changed, how it was tested, what is open.
The log of the work before this branch (7 Oct - 14 Dec 2026) is `docs/HANDOFF.md` on `claude/aipc-rescue-20261213`.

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
