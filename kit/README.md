# Mackay vision kit: run the AI PC reader on your own PC

The kit runs the same reader as the lab AI PC (`aipc/tasks`, owner defaults of 14 Dec 2026) on a photo and a request,
and writes the PICK, its outline, the brand / detail / barcode crops and the grasp data for the arm. It replaces the
`Mackay_Vision_Complete` zip of 9 Dec: that one still read every box with 12 OCR processes (up to about 20 GB of GPU
memory). This one searches only for the requested box and uses 6 OCR processes (about 7-9 GB, see below).

## 1. Get the code and the example photos

```bat
cd C:\
git clone https://github.com/Saca2346/mackay-med-robot-vision.git mackay
cd mackay
git checkout claude/clean-model-20261214
```

The repository is private: you need to be added to it on GitHub (ask Saca). Use a short folder such as `C:\mackay`:
PyTorch installs files with very long names and Windows stops at 260 characters per path.

The model files come with the clone (`models/box_y26_maxB.pt`, `aipc/det/weights/refiner.pt`). The example photos are
hospital data and are **not** in Git: download `Mackay_Vision_team_files_20261214.zip` from the team's Drive folder and
unzip it **into** `C:\mackay` (only its `kit\example_photos\` part is needed now), so that these files exist:

```text
C:\mackay\kit\example_photos\*.jpg / *.png / requests.csv
```

On Linux: the same clone, then `kit/setup_linux.sh` (step 2) and `kit/run_examples_linux.sh` (step 3).

## 2. Set up (once)

Install Python 3.12 (as the AI PC) from python.org with "Add python.exe to PATH", then double-click
`kit\1_SETUP.bat`. It makes `kit\venv`, installs the AI PC's package versions (GPU versions when `nvidia-smi` finds an
NVIDIA card, about 4 GB on Windows with the CUDA 12 DLLs for the OCR; CPU versions otherwise) and runs `check_kit.py`.
The last line must be `KIT READY`.

## 3. Run

| What | Command |
| --- | --- |
| The 6 task photos | `kit\2_RUN_EXAMPLES.bat` (one folder per run in `kit\output\`) |
| Your photo | `kit\3_RUN.bat photo.jpg "angiolite 4 x 19"` (add `--webcam` for a shelf webcam still) |
| Boxes only (step 1) | `kit\4_DETECT_ONLY.bat photo.jpg` |
| With depth for the grasp | `kit\3_RUN.bat photo.jpg "request" --depth depth.npy --intrinsics fx,fy,cx,cy` |
| With a live resource monitor | `kit\5_MONITOR.bat` (the 6 photos, checked) or `kit\5_MONITOR.bat photo.jpg "request"`: CPU, RAM, GPU, GPU memory every 0.5 s, a summary per photo, `resources.png` + `samples.csv` in `kit\output\live_<time>\` |

Expected on the examples: Task 1 Drive photo PICK box 1, Task 1 mentor's photo PICK box 4, Task 2 Drive photo PICK box
17, Task 3 K04 / K10 PICK, `angiolite 4 x 29` on the K10 photo: no box verified (that box is not on the shelf).

Output per run (`kit\output\<photo>_<time>\`): `result.json` (decision, PICK box, times, every box with its outline and
reason), `preview.jpg`, `crops\` (brand, detail, barcode of the PICK), `grasp.jsonl` (+ a point cloud with `--depth`;
fields in `docs/GRASP_OUTPUT.md`).

## 4. GPU memory and speed

Measured on the AI PC (RTX A5000, 14 Dec, card otherwise idle), these defaults:

| | Task 3 shelf, 41 requests | Tasks 1-2 photos |
| --- | --- | --- |
| right PICK / wrong PICK | 18 / 20, 0 wrong, 0 PICK for the 21 absent products | all right (5 runs each) |
| PICK time median / max | 1.34 s / 3.77 s | 0.69-0.92 s / under 1.1 s |
| GPU memory, peak | 7.0 GB | 9.0 GB (large Drive photos) |

The kit itself, tested on the AI PC GPU from a fresh clone + fresh venv (14 Dec, the card shared with another job):
the 6 examples all right; per photo GPU 4.5-4.9 GB and RAM (unique) 8.1-8.3 GB with 6 OCR processes, 3.4-3.7 GB and
6.0-6.2 GB with `--procs 4`; PICK 1.8-3.1 s (6) / 2.4-3.7 s (4), "not on the shelf" 8.9 / 10.4 s; about 20 s per
run for loading the models. The kit has no look-ahead skim, so its PICK times are above the AI PC reader's.

Windows desktop (RTX 5060 Ti 16 GB, 32 GB RAM, 15 Dec, `kit\5_MONITOR.bat`): the 6 examples all right, PICK 1.2-2.1 s,
"not on the shelf" 5.6 s; kit RAM about 10 GB (7.5 GB with `--procs 4`), GPU memory about 4 GB (3 GB); 12-18 s per
run for loading. Before the CUDA 12 DLLs (12d53b0) the OCR ran on the CPU there: PICK 3.2-5.2 s, kit RAM 3 GB.

Most of the GPU memory is the OCR processes (about 1 GB each). On a smaller card use fewer:
`kit\3_RUN.bat photo.jpg "request" --procs 4`. Measured on Task 3: GPU 7.0 -> 5.2 GB, RAM 8.8 -> 6.9 GB, the same
decision on all 41 requests, PICK median 1.34 -> 1.68 s (max 3.8 -> 4.8 s).
Without an NVIDIA GPU the kit runs on the CPU: same decisions, slower (14 Dec, a laptop CPU from a fresh clone:
PICK in 9-14 s per example photo, about 30 s for "not on the shelf"). The barcode crop needs a sharp photo: on the
1920 x 1080 webcam stills of Task 3 it is `not found` (brand and detail crops are there).

## 5. What the reader does (owner defaults, 14 Dec 2026)

A PICK needs two independent sources (e.g. printed size text + REF), or the owner's text rule: product name + diameter +
length read in full (the name may come from a REF read on the box), the requested printed date read when the request
has one, and that product + size unique on the shelf. The reader only reads the boxes the first skim points at (+2
others), reads the rest when nothing is found, stops at the first PICK, and reads a box left with one source once more
("rescue read") before giving up. `--classic` runs the reader as before 13 Dec (two sources only, every box read).
Details: `docs/HANDOFF.md`, `aipc/tasks/final_1208.py`, `AGENTS.md`.
