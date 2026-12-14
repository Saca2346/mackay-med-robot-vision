# Handoff log (Claude Code, Codex, people)

Newest entry first. One entry per finished piece of work: date, who, what changed, how it was tested, what is open.
The log of the work before this branch (7 Oct - 14 Dec 2026) is `docs/HANDOFF.md` on `claude/aipc-rescue-20261213`.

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
