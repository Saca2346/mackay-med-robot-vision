# Rules for AI coding assistants (Claude Code, Codex) in this repository

Project: vision module of the Mackay / NSTC medicine-box robot. A shelf photo goes in; the reader finds the medicine boxes
(YOLO26s-OBB), reads them (OCR, REF code, GTIN text, printed date) and tells the robot which box to pick.
`main` (the default branch since 15 Dec 2026) holds only the reader and the run kit; the research tree before that is the
tag `archive/main-20261215` and stays in the Git history.

## Safety rules (never change without the project owner's written decision)

1. **MATCH / PICK needs two independent sources** (e.g. size text + REF, or barcode). One source = candidate. Do not relax it.
   One owner exception (decided by the owner on 24 Oct, barcode OFF): a request for a box without a size (Permanent Sled Bag) WITH a date counts the
   product name + the printed date that equals the requested date as two sources (`printed_date_agrees`, `src/box_verifier.py`); the strict date gate still applies.
   A request without a date, a wrong date, or any sized product is unchanged.
   Second owner exception (written decision 10 Dec, made the AI PC reader's default 13 Dec): in `aipc/tasks` (`final_1208.py`
   FINAL_FLAGS, `--text-identity 1`) a sized box whose product name + diameter + length are read in full, with nothing
   contradicting and the requested printed date read when the request has one, is a PICK when that product + size is
   UNIQUE on the shelf (no other box shows it). Laptop `src/box_verifier.py` is unchanged (two sources). Owner's decision
   13 Dec: `--ref-name 1` is also a default there: the product name may come from a REF of the requested product and size
   read on the box (printed diameter + length read in full, no other product name, requested date read), same uniqueness.
   Owner's decision 14 Dec (option 1): `--rescue 2 --rescue-late 1` are defaults there (`aipc/tasks/rescue_read.py` v2:
   band sizes only from wide across tokens, never one glyph; along sizes only when the bands read none and two along
   variants agree). The rescue read only adds evidence to the same rules above; it never relaxes them.
2. A request for a dated box (`... 2029-03-24`) may only PICK after that printed date was read (`src/box_verifier.py`, `REQUIRED_EXPIRY`).
3. Never mark inventory rows verified or taken on the user's behalf; tests use a copy of `data/rak/inventaris.csv`.
4. Never create new detection classes or put product names in class / label files.
5. Test and replay runs write to `kit/output/` or a scratch folder (both ignored by Git), never into evidence folders.

## Repository hygiene

* Owner's decision 15 Dec 2026 (replaces the one of 14 Dec): the repository is **public**, with its full history, and
  holds the model files `models/box_y26_maxB.pt`, `aipc/det/weights/refiner.pt` and the text reader's `models/ocr/`, so
  that anyone can run it on their own desktop without an invitation. Everything committed is public: never commit
  photos, videos, inventory files or other hospital data, serial numbers, server addresses or user names, passwords or
  tokens (see `.gitignore`); they stay on the lab server and the team Drive.
* Code, comments, docs and screen texts are in English. Keep `.bat` files ASCII with CRLF line endings; inside `.bat` use
  labels and `goto` instead of `( ... )` blocks that read `%VAR%` set in the same block.
* Run `python -m pytest tests -q` (with the kit's venv) before handing work over; all tests must pass.
* Commit only when the owner asks; one branch per assistant (`claude/<topic>`, `codex/<topic>`), merged after review.

## Coordination between assistants

* Before starting, read `docs/HANDOFF.md` (who works on what, open questions). After finishing, add a short entry there:
  date, assistant, what changed, how it was tested, what is open.
* Do not edit the same files in parallel; claim a topic in `docs/HANDOFF.md` first.
* Results are claimed only with evidence (log, CSV, picture). Say what was not tested.

## Where things are

| Path | Content |
| --- | --- |
| `kit/` | run the reader on any desktop: setup / run scripts (Windows `.bat`, Linux `.sh`), `run.py`, requirements |
| `aipc/tasks/` | the reader (`aipc_tasks.py`), its defaults (`final_1208.py`), rescue read, OCR worker processes, PICK crops |
| `aipc/det/` | outline refinement (`refine_lib.py`, `tightlib.py`) and its weights |
| `src/` | shared pipeline: detector wrapper, OCR, REF / GTIN / date parsing, verifier (decision rules), grasp output |
| `scripts/test_webcam_box.py` | box / label grouping used by the reader (the laptop live tools are on `main`) |
| `models/` | the box detector `box_y26_maxB.pt` |
| `tests/` | automated tests (pytest) |
| `docs/HANDOFF.md` | coordination log of the repository |
