# Mackay vision: find and verify the requested medicine box

Vision module of the NSTC x Mackay medicine-box robot. A photo of a shelf and a request (`angiolite 4 x 19`,
`permanent sled bag 2029-03-24`) go in; out comes the one box to pick, verified, with its outline, the brand / detail /
barcode crops and the grasp data for the arm. If the requested box cannot be verified, nothing is picked.

The repository holds only what the model needs to run, on the lab AI PC or on any desktop that meets the minimum
specification below.

## What is in the repository

| Path | Content |
| --- | --- |
| `kit/` | how to run it: setup and run scripts (Windows `.bat`, Linux `.sh`), `run.py`, `detect.py`, requirements; `vision_api.py` (Python / HTTP API for other programs), `live_view.py` (window with the steps and resources) |
| `models/ocr/` | the text reader's three ONNX files (PP-OCRv6 small, Apache-2.0), so no PC downloads them |
| `models/box_y26_maxB.pt` | box detector, YOLO26s-OBB (oriented boxes; classes box / size_label / expiry_label), 10.5 M params, 21.6 MB |
| `aipc/det/weights/refiner.pt` | outline refiner (small CNN, 1.1 MB) |
| `aipc/tasks/` | the reader: detection, focused reading, rescue read, verification, PICK crops (`aipc_tasks.py`); defaults in `final_1208.py` |
| `aipc/det/` | outline refinement code |
| `src/` | shared pipeline code: OCR, REF / GTIN / date parsing, decision rules (`box_verifier.py`), grasp output |
| `config/`, `data/gtin_catalog.csv` | reader settings; the product catalogue (28 GTIN, owner-verified) |
| `tests/` | automated tests (`python -m pytest tests -q`) |
| `docs/GRASP_OUTPUT.md` | fields of `grasp.jsonl` for the arm team |

The text reader (PP-OCRv6 small via RapidOCR 3.9.2) is in `models/ocr/` and is installed from there (no download). After
setup the kit runs fully on the local computer: no AI PC, SSH, remote server or internet connection. The example photos
are hospital data and are **not** in Git: they come from the team Drive (`kit/README.md`).

## Minimum specification

Measured on 14 Dec 2026 with these defaults (one photo per run, model loading not included):

| | NVIDIA GPU (recommended) | CPU only |
| --- | --- | --- |
| OS | Windows 10 / 11 or Linux (tested: Ubuntu 24.04) | Windows 10 / 11 or Linux |
| Python | 3.12 | 3.12 |
| GPU | compute capability 7.5 or newer (RTX 20xx or newer); driver showing `CUDA Version` 13.0 or higher in `nvidia-smi`; **8 GB** memory with 6 OCR processes (measured 4.5-4.9 GB per photo), **6 GB** with `--procs 4` (3.4-3.7 GB) | none |
| RAM | 16 GB (measured 8.1-8.3 GB with 6 OCR processes, 6.0-6.2 GB with 4) | 16 GB |
| CPU | 8 cores or more | 8 cores or more |
| Disk | about 6 GB (Python packages with CUDA libraries) | about 2 GB |
| PICK time per photo | 1.8-3.1 s (RTX A5000, card shared); "not on the shelf" about 9 s | 9-14 s (laptop CPU); "not on the shelf" about 30 s |

Without a GPU, or with an older one, the kit runs on the CPU with the same decisions, only slower.

## Install and run

```text
git clone https://github.com/Saca2346/mackay-med-robot-vision.git mackay
cd mackay
```

The default branch `main` is the one to use (no account needed: the repository is public). A clone made earlier on
`claude/clean-model-20261214` moves over with `git checkout main` and `git pull`.

Use a short folder such as `C:\mackay` on Windows (PyTorch file names are long). Put the example photos from the team
Drive into `kit/example_photos/`. Then:

| | Windows | Linux |
| --- | --- | --- |
| setup (once) | `kit\1_SETUP.bat` | `kit/setup_linux.sh` |
| the 6 example photos | `kit\2_RUN_EXAMPLES.bat` | `kit/run_examples_linux.sh` |
| your photo | `kit\3_RUN.bat photo.jpg "angiolite 4 x 19"` | `kit/venv/bin/python kit/run.py photo.jpg "angiolite 4 x 19"` |
| live view (steps + resources) | `kit\6_LIVE_VIEW.bat` | `kit/venv/bin/python kit/live_view.py` |
| API for other programs | `kit\7_API_SERVER.bat` | `kit/venv/bin/python kit/vision_api.py serve` |

Integration: `from vision_api import Vision; v = Vision(); v.pick("shelf.jpg", "angiolite 4 x 19")` keeps the models
loaded between requests; the HTTP server takes `POST /pick` with JSON from any language. Both answer with the same JSON as
`result.json` (`kit/README.md`, section 6).

Options of `run.py`: `--webcam` (a shelf webcam still), `--procs 4` (less GPU memory), `--depth d.npy --intrinsics
fx,fy,cx,cy` (grasp point cloud), `--look same` (skim the shelf first, as the robot does on arrival), `--classic` (the
reader before 13 Dec). Output per run in `kit/output/<photo>_<time>/`: `result.json`, `preview.jpg`, `crops/`,
`grasp.jsonl`. Details: `kit/README.md`.

Full evaluation on a desktop GPU (accuracy and time on every scored image set) and pairing GTIN barcodes with the printed
size: `RUN_DESKTOP.md` (`eval/`; the test photos come from the team Drive, not from Git).

## How it decides

A PICK needs two independent sources read on the box (for example the printed size and the REF code, or the GTIN
text), or the owner's text rule: product name + diameter + length read in full (the name may come from a REF read on
the box) and that product + size unique on the shelf. A request with a date needs that printed date read. The reader
reads the boxes the skim points at first, stops at the first PICK, and reads a box left with one source once more
("rescue read") under strict one-value rules. The detector never names a product. Rules: `AGENTS.md`.

## Results (14 Dec 2026, lab AI PC, replays of real photos and webcam stills)

* 95 of 100 requested boxes picked, **0 wrong boxes** in 2,274 request x box pairs; every product not on the shelf
  answered "not on the shelf". Task 3 shelf: 20 of 20.
* Task 3 shelf (41 requests): PICK median 1.6 s, max 4.7-5.5 s, 12 of 20 under 2 s; Tasks 1-2 photos under 1.5 s.
* Rescue read checked against the true identity of 1,040 box reads: 0 wrong identities.
* Not reached yet: recall above 95 % and every PICK under 2 s (the boxes found only by the rescue read take 3-5.5 s).

Full history of the work (experiments, measurements, earlier tools for the webcam / RealSense tests on the laptop): the
tags `archive/main-20261215` (the research tree before the trimmed reader was merged into `main`) and
`archive/aipc-rescue-20261213`; all of it stays in the Git history of `main`.

## License

Copyright (C) 2026 Saca Setya Wardana and the contributors of this repository.

This program, including the trained model files in `models/` and `aipc/det/weights/`, is free software under the
**GNU Affero General Public License v3.0** (`LICENSE`): you may use, change and share it, provided that what you share,
or offer to others over a network (for example the HTTP API of `kit/vision_api.py`), is also under the AGPL-3.0 with its
source code available. It comes without any warranty. It is not a medical device.

The AGPL-3.0 follows from the box detector: it is trained and run with Ultralytics YOLO, which is AGPL-3.0
(<https://www.ultralytics.com/license>; Ultralytics sells an Enterprise License for closed use).

Third-party parts:

| Part | License | Where |
| --- | --- | --- |
| Ultralytics YOLO (detector framework) | AGPL-3.0 | installed by pip (`kit/requirements*.txt`) |
| PP-OCRv6 small + direction classifier (PaddleOCR, ONNX by RapidOCR) | Apache-2.0 | `models/ocr/` (unchanged; `models/ocr/README.md`) |
| RapidOCR, ONNX Runtime, OpenCV, Shapely | Apache-2.0 / MIT / Apache-2.0 / BSD-3-Clause | installed by pip |
| PyTorch, torchvision, NumPy | BSD-3-Clause | installed by pip |
| PyYAML / Pillow / zxing-cpp | MIT / MIT-CMU / Apache-2.0 | installed by pip |

Photos and other hospital data are not part of the repository and not covered by this license.
