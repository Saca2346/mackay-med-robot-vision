# Mackay vision kit: run the AI PC reader on your own PC

Everything runs on your own computer: no AI PC, SSH, remote server or internet connection is needed after setup (the
models, the text reader's included, are in the repository). The kit runs the same reader as the lab AI PC (`aipc/tasks`, owner defaults of 14 Dec 2026) on a photo and a request,
and writes the PICK, its outline, the brand / detail / barcode crops and the grasp data for the arm. It replaces the
`Mackay_Vision_Complete` zip of 9 Dec: that one still read every box with 12 OCR processes (up to about 20 GB of GPU
memory). This one searches only for the requested box and uses 6 OCR processes (about 7-9 GB, see below).

## 1. Get the code and the example photos

```bat
cd C:\
git clone https://github.com/Saca2346/mackay-med-robot-vision.git mackay
cd mackay
```

The repository is public: anyone can clone it, no GitHub account or invitation needed. The clone is on `main`, the
default branch; a clone made before 15 Dec on `claude/clean-model-20261214` moves over with `git checkout main` and
`git pull` (keep `kit\venv` and `kit\example_photos`: Git does not touch them). Use a short folder such as `C:\mackay`:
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
| Live view in a window | `kit\6_LIVE_VIEW.bat` (the 6 photos) or `kit\6_LIVE_VIEW.bat --drive FOLDER` (product photos `main__*.jpg`, the request found from the file name): the read live, then the green PICK alone, then a slow replay of each step (detect, skim, read, decide, grasp) beside CPU / GPU / RAM graphs; keys `n` next, space pause, `q` stop; `session.mp4` + PNGs in `kit\output\live_view_<time>\` |
| For other programs | `kit\7_API_SERVER.bat`: the models load once, then JSON over HTTP (section 6) |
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

## 6. Use it from other programs (integration)

`kit/run.py` loads the models for every photo (5-40 s). A program that asks many times (the robot, a GUI, a test bench)
keeps one reader loaded with `kit/vision_api.py`; `run.py` itself runs on the same code, so the result is the same JSON
as `result.json`.

Python (on Windows keep the calls under `if __name__ == "__main__":`: the OCR processes re-import the main script):

```python
import sys; sys.path.insert(0, r"C:\mackay\kit")
from vision_api import Vision

if __name__ == "__main__":
    v = Vision()                                     # device="auto" | "cuda" | "cpu", procs=0 (kit default)
    r = v.pick("shelf.jpg", "angiolite 4 x 19", webcam=True)        # a path or a BGR numpy image
    if r["decision"] == "PICK":
        print(r["pick"]["box"], r["pick"]["obb"], r["grasp"]["center_px"], r["grasp"]["angle_deg"])
    r = v.pick(frame, "chroma 2.75 x 33", depth=depth_m, intrinsics=[fx, fy, cx, cy], out="run1")  # + xyz, files
    v.close()
```

Any language, over HTTP (`kit\7_API_SERVER.bat`, or `kit/venv/bin/python kit/vision_api.py serve` on Linux):

| Call | Body / answer |
| --- | --- |
| `GET http://127.0.0.1:8765/health` | `{"ok": true, "device": "...", "ocr_processes": 6, "license": "AGPL-3.0", "source": "<repository URL>"}` |
| `POST http://127.0.0.1:8765/pick` | `{"image_path": "C:/photos/shelf.jpg"` or `"image_b64": "<jpg/png, base64>", "request": "angiolite 4 x 19", "webcam": false}`; optional `"depth_path"` (`.npy`, metres) + `"intrinsics": [fx, fy, cx, cy]`, `"out"` (folder for result.json, preview, crops) -> the `result.json` dictionary; 400 with `{"error": ...}` for a bad call |

```bat
curl -s -X POST http://127.0.0.1:8765/pick -H "Content-Type: application/json" -d "{\"image_path\": \"C:/mackay/kit/example_photos/task3_shelf_K10.png\", \"request\": \"angiolite 4 x 19\", \"webcam\": true}"
```

The server answers one request at a time (others wait) and listens on this computer only; `--host 0.0.0.0` opens it
to the local network (no login: a trusted network only), `--port` changes the port. Measured 15 Dec (RTX 5060 Ti):
models loaded once in 7 s, then 0.8-1.5 s per PICK; the 6 examples the same as with `run.py`.

Fields of the answer: `decision` (`PICK` / `no box verified`), `pick` (`box`, `bbox`, `obb` corners, `drawn_outline`,
`time_s`, `reason`, `crops`), `grasp` (`center_px`, `angle_deg`, spine size, `no_grip_px`, with depth `xyz_m`,
normal and point cloud; `docs/GRASP_OUTPUT.md`), `boxes` (every box with its decision), `time_s`, `device`.
