# Vision report, 14 Dec 2026: AI PC reader defaults, safety check, team kit

Saca (vision). Measured on the lab AI PC (RTX A5000) on real photos and webcam stills (replays, not live robot trials).

## 1. Summary

* **New defaults** (owner, 13-14 Dec): search only for the requested box, owner text rule, product name from a read
  REF, rescue read v2, stop at the first PICK, 6 OCR processes. Branch `claude/aipc-rescue-20261213`,
  `aipc/tasks/final_1208.py`.
* **Team kit**: runs from a clone of this repo (`kit/README.md`); model files and example photos come from the team
  Drive. The 9 Dec kit read every box with 12 OCR processes (about 20 GB of GPU); the new one peaks at 7-9 GB, or 5.2 GB
  with `--procs 4`.
* **Safety**: the rescue read of 13 Dec misread sizes on its own (section 4). Fixed in v2. **0 wrong PICK** in every
  full run.
* **Targets** (owner: recall > 95 %, every PICK < 2 s): **not met yet**. Recall 93 %. Median PICK 1.34 s on Task 3,
  but 6 of 18 PICKs take 2.3-3.8 s.

## 2. Accuracy (every scored set, 2,274 request x box pairs, every green box counted)

| Reader | Right PICK (recall) | Wrong PICK |
| --- | --- | --- |
| two independent sources only (8-9 Dec) | 70 / 100 | 0 |
| + owner text rule (10 Dec) | 82 / 100 | 0 |
| + rescue read v1 (13 Dec) | 86 / 100 | 0 |
| + product name from a read REF (13 Dec) | 89 / 100 | 0 |
| **+ rescue read v2 (14 Dec, default)** | **93 / 100** | **0** |

Sets: Task 3 shelf (41 requests, 20 on the shelf, 21 absent), Tasks 1-2 photos (Drive and mentor's photos), 3 recorded
webcam sets. Still missed:

* Task 3: K13 (thin name, length read as 30 and 33) and K19.
* Task 2 Drive photo: Chroma 3.5 x 36 (only the REF is read).
* Webcam sets: 1 box on the 20-box set and 3 boxes on the close 10-box set.

## 3. Speed and resources (GPU, card otherwise idle, 14 Dec)

| | Task 3 shelf (41 requests) | Tasks 1-2 photos (5 runs each) |
| --- | --- | --- |
| right / wrong | 18 / 20 right, 0 wrong, 0 PICK for the 21 absent products | box 1, 4, 17 every run |
| PICK time | median 1.34 s, max 3.77 s, 12 of 18 under 2 s | 0.69-0.92 s median, all under 1.1 s |
| "not on the shelf" answer | median 5.6 s (the whole shelf is read first) | - |
| GPU memory peak | 7.0 GB | 9.0 GB (large Drive photos) |
| RAM (unique) | 8.8 GB | 9.0 GB |

PICKs over 2 s on Task 3:

* K01 and K05 (dated Sled Bag requests): 2.8 s and 2.5 s.
* Boxes found only by the rescue read: K08 2.5 s, K09 2.3 s, K12 2.4 s, K18 3.8 s.

`--procs 4`: GPU 5.2 GB, RAM 6.9 GB, the same 41 decisions, median 1.68 s. Final code, card shared with another job:
Task 3 18 / 20, 0 wrong, median 1.45 s, max 3.9 s; Tasks 1-2 under 1.3 s; GPU 7.2 GB.

Team kit on the AI PC GPU, fresh clone + fresh venv (Linux; the `.bat` steps run as commands): KIT READY, the 6
example photos all right; per photo GPU 4.5-4.9 GB / RAM 8.1-8.3 GB (6 OCR processes), 3.4-3.7 GB / 6.0-6.2 GB (4). Without a GPU: the same decisions, 9-14 s
per photo on a laptop CPU.

## 4. Safety finding: the rescue read v1 misread sizes on its own

The rescue read (13 Dec) reads a box once more in short bands across the spine. A band also cuts text printed **along**
the spine into single glyphs or cut numbers, which can produce wrong sizes:

* "5.50 mm" became diameter 5;
* the date "2028" became length 8 or 20;
* "29" became 9.

Checked against each box's true identity, rescue evidence alone (no normal read, no shelf uniqueness), 1,040 box reads:

| Rescue read alone | v1 (13 Dec) | v2 (14 Dec, final) |
| --- | --- | --- |
| complete identity, right | 122 | 449 |
| complete identity, **wrong** | 22 | 0 |
| wrong sizes read | 177 | 0 |
| wrong box accepted for a real request | 7 | 0 |

The full reader never picked a wrong box with v1, because the box's normal read and the uniqueness check stopped every
case. But the rescue read alone was not safe.

v2 now takes sizes only from:

* wide tokens printed across the spine, never from one glyph and never from a token cut at the band's ends;
* the along tiles, when two of their four variants agree;
* a token spanning the whole band only when it holds a decimal number and nothing else read that size.

A band value and an agreeing along value that differ leave the size unread, and a length equal to 10 x the diameter
read (a dropped decimal point, "3.0" read as "30") is not used. Each rule comes from a real misread in this check
(`tests/test_rescue_rules.py`). Still read wrong by both versions: 10 cut REF codes (e.g. "DE-RS2250" on an Ultimaster
2.75 x 33); a REF alone never makes a PICK (it needs the printed size or a second source).

## 5. Why the targets are not met, and the next step

A look at the 7 boxes still missed (final code; review sheet with the crops in the team folder, not in Git):

* **readable by eye, a reader problem (4):** Scoreflex 3.0 x 15 (Task 3 and webcam box20: the diameter 3.0 is not
  read), Ultimaster Nagomi 2.75 x 33 (thin white name; its REF is visible but small and upside down), Chroma 3.5 x 36
  on the Task 2 Drive photo (large size printed across, upside down). Fixing them would give up to 97 %.
* **outside the camera frame (3, close webcam set):** the top of the box with the name (Conqueror NC Pro 3.5 x 15,
  4 x 8) or the requested date (NC Emerge 2028-01-03) is not in the photo. These need other framing or the arm
  camera's close view (A1-2 step 5).

5 of the 7 truth labels are Claude's reading of the photos and still need the owner's review. Relaxing the rules
would raise recall but risk wrong boxes, so they stay.

## 6. Where things are

* Run it: `kit/README.md`.
* Decisions and measurements: `docs/HANDOFF.md` (13-14 Dec entries).
* Rules: `AGENTS.md` (rule 1 lists the owner's exceptions).
* Rescue read: `aipc/tasks/rescue_read.py`; identity check: `aipc/tasks/rescue_eval4.py`.
* Timing runs: `aipc/tasks/timing6_1214.sh`.
* Raw results stay on the AI PC (`aipc_20261104/tasks/out/`), not in Git.
