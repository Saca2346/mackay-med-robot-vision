# Run everything on a Windows desktop with an NVIDIA GPU

Step-by-step for the folder `C:\Users\User\Documents\Mackay_Vision` (16 Dec 2026). It covers: set-up, the 6 example
photos, the full evaluation of every scored image set (accuracy + time), pairing each GTIN barcode with the size
printed on the same box, and the location mode (shelf slot + verify one box) against the current reader. Everything runs on this desktop: no AI PC, SSH or internet is needed after set-up.

Two zips come from the team Drive folder, because they hold hospital photos and must never go into Git:

| Zip | Unzip into | Holds |
| --- | --- | --- |
| `Mackay_Vision_team_files_20261214.zip` | `C:\Users\User\Documents\Mackay_Vision\` | `kit\example_photos\` (the 6 task photos) |
| `eval_data_20261216.zip` (463 MB) | `C:\Users\User\Documents\Mackay_Vision\eval\` | `eval\data\results\...`: Tasks 1-2 photos and truth, 41 Task 3 stills, 3 webcam sets, Leo's 67 Drive photos |

## 0. What the desktop needs

* Windows 10 / 11, NVIDIA GPU of the RTX 20xx generation or newer with 8 GB or more, a driver that shows
  `CUDA Version` 13.0 or higher in `nvidia-smi`, 16 GB RAM, about 10 GB free disk.
* Python 3.12 from python.org: tick "Add python.exe to PATH"; on the last page click "Disable path length limit".
* Git for Windows.

## 1. Allow long paths (once)

`C:\Users\User\Documents\Mackay_Vision` is longer than the `C:\mackay` the kit was tested in, and PyTorch installs
files with very long names. In a PowerShell opened as administrator:

```powershell
New-ItemProperty -Path HKLM:\SYSTEM\CurrentControlSet\Control\FileSystem -Name LongPathsEnabled -Value 1 -PropertyType DWORD -Force
git config --global core.longpaths true
```

## 2. Get the code (models included)

```bat
cd C:\Users\User\Documents
git clone -b claude/desktop-eval-20261216 https://github.com/Saca2346/mackay-med-robot-vision.git Mackay_Vision
cd Mackay_Vision
```

After this branch is merged into `main`, leave out `-b claude/desktop-eval-20261216`. If the folder already holds a
clone: `git fetch`, `git checkout claude/desktop-eval-20261216`, `git pull` (your `kit\venv`, `kit\example_photos` and
`eval\data` stay: Git ignores them).

## 3. Put the two zips in place

Unzip as in the table above. Check that these exist:

```text
C:\Users\User\Documents\Mackay_Vision\kit\example_photos\requests.csv
C:\Users\User\Documents\Mackay_Vision\eval\data\results\drive_photos_20261029\src_photos\main\BMS_Biosensors_Chroma.jpg
C:\Users\User\Documents\Mackay_Vision\eval\data\results\tasks_v2_20261029\task3\live_20261029_155853\inputs.json
```

## 4. Set up (once)

Double-click `kit\1_SETUP.bat`. It makes `kit\venv` (GPU build, about 6 GB of disk) and ends with `check_kit.py`. The last
line must be `KIT READY`, with the OCR on the GPU (`OCR sessions 3, on the GPU 3`).

## 5. Quick check: the 6 example photos

Double-click `kit\2_RUN_EXAMPLES.bat`. Expected: Task 1 Drive photo PICK box 1, Task 1 mentor's photo PICK box 4,
Task 2 Drive photo PICK box 17, Task 3 K04 and K10 PICK, `angiolite 4 x 29` no box verified. Outputs in `kit\output\`.

**One click for steps 6-8:** `eval\RUN_ALL.bat` runs the GTIN pairing (step 7), the location mode (step 8) and the
full evaluation (step 6, the long one) one after another without stopping, then writes the results per catalogue
product and per catalogue GTIN (`eval\catalog_report.md` / `.csv`, step 9), and logs everything to
`eval\run_all_log.txt`. Each test can also be started on its own as below.

## 6. Full evaluation: accuracy and time on every image set

Double-click `eval\RUN_FULL_EVAL.bat`. It links `results\` in the repository to `eval\data\results` (a junction, ignored
by Git) and runs the reader with the owner's defaults (`aipc/tasks/final_1208.py`):

| Step | What | Output folder (`aipc\tasks\out\`) |
| --- | --- | --- |
| A1 | Tasks 1-2 photos, every box asked for every size: confusion matrix | `eval1216_score` |
| A2 | Task 3 shelf, 41 requests (20 on the shelf, 21 absent), every box counted | `eval1216_t3all` |
| A3 | 3 webcam sets (20, 12, 10 close boxes), every box counted | `eval1216_live` |
| B | Leo's 39 Drive photos, one request per photo from its file name | `eval1216_drive` |
| C1 | Time to PICK, Tasks 1-2, normal defaults (stop at the first PICK), 5 runs each | `eval1216_time` |
| C2 | Time to PICK, Task 3, normal defaults | `eval1216_t3time` |

A and B read every box for every request and can take from tens of minutes to a few hours. Leave the desktop on and
plugged in; close other GPU programs.

## 7. Pair each GTIN barcode with the size on the same box

Double-click `eval\PAIR_GTIN_SIZE.bat`. For each of Leo's 67 photos it decodes every GS1 barcode (zxing-cpp), finds the
detected box that holds it, and reads that box with the reader's own full read (diameter + length, product name,
REF). Output in `eval\gtin_pair_out\` (ignored by Git):

* `gtin_draft.csv`: one row per GTIN that is not yet in `data\gtin_catalog.csv`, in the same columns, all
  `verified=0`; the size only when every sighting of that GTIN read the same size.
* `pairs.csv`: one row per barcode; `crops\`: each box with its barcode circled, for the owner's review.
* `check_catalog.csv`: for GTINs already in the catalogue, the read size against the catalogue size (how often the
  pairing is right).

No draft row is used until the owner has reviewed it against its crop. Products whose size is not printed next to a
visible barcode stay without a size: the full GTIN list of every size comes from the hospital's or the distributor's
master list, not from photos.

## 8. Location mode + verify one box, compared with the current reader

Double-click `eval\RUN_SLOT_MODE.bat`. For every Task 3 request (41) and webcam-set request (40), on the same photo:

| Mode | What it does |
| --- | --- |
| CURRENT | the reader as today: skim, focus, read, stop at the first PICK |
| SLOT | the request looked up in the shelf inventory -> its slot -> only the box at that slot is read, with the same rules (two sources or the text rule, date for a dated request). MATCH = PICK; else the current reader on the whole shelf (fallback). Not in the inventory: "not on the shelf" at once |
| LOCATION | the box at the slot, nothing read (an OCR-free location mode) |
| MOVED | a moved box simulated (the slot points at the neighbour): LOCATION picks the wrong box; the one-box verify must refuse it |

Output `eval\slot_out\summary.md` (right / wrong / time per mode and set) and `slot_mode.json` (every request).
The shelf map here is right by construction (same-day inventory and positions); on the robot it must be kept up to
date, and MOVED shows why a location alone is not enough to pick.

## 9. Results per catalogue product and GTIN

`kit\venv\Scripts\python.exe eval\catalog_report.py` (the last step of `RUN_ALL.bat`; it only reads result files,
no model). `eval\catalog_report.md`: for each of the 14 product names and each of the 28 catalogue GTINs, the right /
asked boxes and wrong boxes of the every-box runs, the median and max time to PICK with the defaults, the location
mode, Leo's photos, and the GTIN barcodes seen on Leo's photos (size read on the same box = catalogue size). Sizes that
were tested but have no GTIN row yet are listed at the end; products never asked show "not tested".

## 10. Send the results back

Zip `aipc\tasks\out\eval1216_*`, `eval\gtin_pair_out\`, `eval\slot_out\`, `eval\catalog_report.md` / `.csv` and
`eval\run_all_log.txt` and put them in the team Drive folder (not
in Git, not in a public place: the crops are hospital photos). Claude then builds the confusion matrices, the time per
set, the cross-check of Leo's photos against their barcodes and the location-mode comparison.

## 11. If something goes wrong

| Message | Fix |
| --- | --- |
| `WRONG no kit venv` | Run step 4 first. |
| `WRONG no test data` / `no photos` | `eval_data_20261216.zip` not unzipped into `eval\` (step 3). |
| Set-up stops with a path-too-long error | Step 1, then run `kit\1_SETUP.bat` again. Still failing: `mklink /J C:\mackay C:\Users\User\Documents\Mackay_Vision` and run every `.bat` from `C:\mackay`. |
| `KIT READY` missing, `WRONG OCR not on the GPU` | Follow the fix line `check_kit.py` prints (driver / CUDA 12 DLLs). |
| Lines `Failed to load ...cudnn_*.dll [WinError 127]` | Harmless (the main process; the OCR still runs on the GPU). |
| GPU out of memory | Close other GPU programs; the defaults use about 5-9 GB. |

Do not edit `data\gtin_catalog.csv` by hand without the owner's review, and do not commit `eval\data`,
`eval\gtin_pair_out`, `eval\slot_out` or `aipc\tasks\out` (Git ignores them).
