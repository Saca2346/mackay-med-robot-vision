# Time-based detection (deadline / anytime reader)

Code: `src/time_detect.py` (scheduling engine, no model inside), `scripts/time_detect.py` (service with the
detector and OCR), `tests/test_time_detect.py`. Added 2026-12-07, Claude Code. **Not yet run on the AI PC or with
real shelf photos** (no model, GPU or photos in the development container): see "What was tested".

## 1. Why the current AI PC reader is heavy even on a GPU

The GPU only speeds up the matrix work inside one model call. Most of the time and memory goes around the calls:

| Cause | Where | Effect |
| --- | --- | --- |
| 24 OCR worker processes (`--procs 24`), each with its own onnxruntime CUDA session | `aipc/tasks/aipc_tasks.py`, `ocr_worker.py` | 24 CUDA contexts + 24 cuDNN/cuBLAS workspaces + 24 memory arenas. That is what fills 20-24 GB of the RTX A5000, not the models (PP-OCRv6 small det + rec are a few MB each). |
| Arena growth `kNextPowerOfTwo` (RapidOCR default) | onnxruntime CUDA provider | each arena doubles to the next power of two after a large crop and never gives memory back. |
| `cudnn_conv_algo_search: EXHAUSTIVE` (RapidOCR default) | onnxruntime CUDA provider | every new input shape is benchmarked with all conv algorithms (extra workspace, slow first calls); OCR crops have a new shape almost every call. |
| Three detector instances (views `B:1280`, `B:544x960`, `DET_DRAW`) | `aipc_tasks.py` | three model copies, three passes per photo. |
| Every box read, also after the PICK (`read_all`, `as_completed`) | `aipc_tasks.py` | 20 boxes x full read even when the first box was the right one. |
| Up to 4 outline variants (+4 alternative-view outlines) per box, each size label in 3 rotations, plus spine tiles | `full()`, `ocr_inputs` | tens of OCR calls per box. |
| One skim OCR call per box | `quick_hits` / `skim_both` | 20 extra full OCR calls only to choose the order. |
| Text detection is ~89 % of one OCR call (det 273 + cls 5 + rec 29 ms, CPU bench of 3 Dec) | RapidOCR | most calls are small crops: the GPU is mostly waiting for launches and host-to-device copies, not computing. |
| Python thread pools (27 + 24 threads) + the GIL, blake2b hash of every crop for the cache | `aipc_tasks.py` | CPU-side overhead on every call. |
| Process spawn + model load + warm-up per run (24.8 s, ~32 s with models; earlier AI PC runs) | `request_once`, `spawn` pool | "open and close" cost paid again for each run. |

In short: the work is many tiny, serial OCR calls spread over 24 processes. More processes add memory (one CUDA
context each) but not speed, because each call is too small to fill the GPU.

## 2. How the time-based reader works

One request = one deadline (`--budget`, default 3 s). The models are loaded **once** (service), warmed up, and stay in
memory; requests only pay for detection and reading.

Per frame (`TimeBasedDetector.step`):

1. **Detect**: one detector pass at one view (time-multiplexed multiview: a second view can run on the next frame
   instead of three views on every frame).
2. **Track**: `SimpleTracker` gives the same number to the same box across frames (IoU + same-column rule). A doubted
   number (re-entered view, weak match) is dropped and starts as a new box, like `TrackState.mark_stale`.
3. **Skim, only new tracks, as a mosaic**: each new box's horizontal spine crop is resized to a strip 56 px high
   (max 640 px wide) and up to 14 strips are stacked on one page, so **one OCR call per page** instead of one per box.
   Tokens are mapped back to their strip by their centre. The skim gives (requested numbers seen, product name seen).
   Scheduling only, never evidence.
   **Skim per shelf view (`SkimCache`, service only)**: the skim text of a box is kept for `--skim-cache-s` seconds
   (120). The next request reuses it when the box is at the same place (axis-aligned IoU >= 0.6) and its spine looks the
   same (16x128 grey print, normalised cross-correlation >= 0.9); otherwise it is skimmed again. The picked box is
   dropped from the cache (the place is empty or holds another box next time). A `look` line skims the shelf before the
   first request, while the robot is still positioning. The cached text only changes the reading order: every
   decision still comes from a fresh `read_target_evidence` read in the current request.
4. **Read planner**: boxes the skim pointed at (name or a requested number) are read first, best score first (name,
   numbers, size label present, detector confidence). Boxes the skim did not point at are read only when no pointed
   box is left, at most `--top-k` (3) of them per request, once each. Each read is `read_target_evidence` on the
   first outline only (`attempt=3, identity_verified=True`, as the AI PC full read), no variants. A read is not started
   when the expected read time (EMA of finished reads) does not fit before the deadline.
5. **Decide**:
   * `match` on a box tracked for `--stable-frames` frames (1 on a photo) -> **PICK, and reading stops**.
   * `ignored` / `expired` -> that box is never read again for this request.
   * `needs_confirmation` / `candidate` -> read again after `--reread` s, at most `--max-reads` times. **Reads are never
     added up**: three single-source reads do not make a MATCH (AGENTS.md rule 1); only one read with two sources does.
   * deadline -> **HOLD** with the best candidate (pointed boxes first, then candidate > needs_confirmation), never a
     PICK; no candidate -> **TIMEOUT**.

Safety rules are untouched: MATCH still comes only from `read_target_evidence` / `src/box_verifier`, and a dated request
sets `box_verifier.REQUIRED_EXPIRY` before reading, so it can only PICK after the printed date was read.

## 3. Output format (JSON lines, schema v1)

Every line is one event. Keys in every event: `v` (1), `t` (ms since the request started), `ts` (UTC ISO time),
`frame`, `event`, `request`.

| event | extra keys |
| --- | --- |
| `ready` | `load_s`, `warmup_s`, `log` (service started, models in memory) |
| `start` | `budget_ms` |
| `track_new` | `track`, `obb` (4 corners, px), `center`, `angle_deg` (-90..90, 0 = spine horizontal), `conf`, `skim` [numbers, name] |
| `read` | box keys + `decision`, `reason`, `reads`, `read_ms` |
| `tick` | `boxes`, `tracks`, `new`, `skim_cached` (new tracks whose skim came from the cache), `stage_ms` {detect, skim, read}, `left_ms` |
| `look` | `frame` (-1), `boxes`, `skimmed`, `skim_cached`, `stage_ms` {detect, skim}, `cache` (entries); `request` is empty |
| `pick` | box keys + `decision` ("match"), `reason`, `reads`, `stage_ms`, `budget_ms` |
| `hold` | box keys + `decision`, `reason`, `reads`, `stage_ms`, `budget_ms`, `tracks` |
| `timeout` | `decision` ("none"), `reason`, `stage_ms`, `budget_ms`, `tracks` |
| `error` | `reason` (serve mode: one bad request does not stop the service) |

Example PICK line:

```json
{"v": 1, "t": 1180, "ts": "2026-12-07T08:15:02.411+00:00", "frame": 0, "event": "pick", "request": "angiolite 2.5 x 29",
 "track": 7, "conf": 0.912, "obb": [[412.0, 88.5], [455.2, 88.5], [455.2, 497.0], [412.0, 497.0]],
 "center": [433.6, 292.8], "angle_deg": 90.0, "decision": "match", "reason": "...", "reads": 1,
 "stage_ms": {"detect": 41, "skim": 210, "read": 690}, "budget_ms": 3000}
```

The file is `<out>/events.jsonl` (default `results/sesi_time/<time>/`; a path inside `results/bukti_*` is refused).
`start`, `pick`, `hold`, `timeout` and `ready` are also printed on stdout for a robot / ROS bridge (`--echo`: all).

## 4. GPU memory plan (AI PC)

* One process, one CUDA context. Two OCR engines (read + skim) in that process, each with
  `gpu_mem_limit = --gpu-mem-mb` (1024), `arena_extend_strategy = kSameAsRequested`, `cudnn_conv_algo_search = HEURISTIC`
  (`SizeTextReader(cuda_options=...)`; RapidOCR defaults are kept when the option is not given).
* One detector instance. Use the 544x960 view or 1280, not both every frame.
* **Estimate, not measured**: about 0.5 GB CUDA context + 2 x <= 1 GB OCR arenas + ~1 GB detector = **about 2-4 GB**,
  instead of 20-24 GB. Check with `nvidia-smi` during a run before claiming it.

**Measuring it** (`scripts/measure_resources.py`): starts the real service, sends looks and requests, and samples the
service process and its children every 0.5 s, per phase (load, idle, look, each request, idle_end). RAM: resident set
(+ private bytes on Windows); CPU: % of one core and of all cores; NVIDIA: `nvidia-smi` card memory minus the baseline
taken before start (the AI PC card is shared) and the service's own memory (Linux); Windows: "GPU Process Memory"
dedicated / shared and "GPU Engine" utilisation of the service through `typeperf` (also the Intel iGPU, whose memory is
shared system RAM). Output in `results/sesi_resources/<time>_<label>/`: `summary.md` (tables), `summary.json`,
`samples.csv`, `phases.json`, `env.json`, the service's `events.jsonl`. No host name, serial or GPU UUID is written.

```bat
REM AI PC (Linux, RTX A5000; keep PYTHONPATH=pylib for onnxruntime-gpu if that is how the service runs there)
python scripts/measure_resources.py --label aipc_cuda --photo shelf.jpg --look --request "angiolite 2.5 x 29" --request "accuforce 2.75 x 20" --repeat 3 -- --device 0 --ocr-cuda
python scripts/measure_resources.py --label aipc_cpu  --photo shelf.jpg --look --request "angiolite 2.5 x 29" --request "accuforce 2.75 x 20" --repeat 3 -- --device 0

REM laptop (Windows, Intel iGPU through OpenVINO, OCR on CPU)
venv\Scripts\python.exe scripts\measure_resources.py --label laptop_igpu --photo shelf.jpg --look --request "angiolite 2.5 x 29" --repeat 3 -- --device intel:gpu.0
```

Everything after `--` goes to `time_detect.py serve` unchanged; `--jobs file.jsonl` takes service lines plus
`{"idle": 10}` pauses. Tested here only on CPU without a detector file (real OCR and service loop, detector replaced by
dataset labels): RSS 230 MB idle after loading, 340 MB peak during a look, CPU about 85 % of 4 cores while reading,
under 5 % idle. GPU columns and the Windows counters have not run on real hardware yet.

## 5. Usage

```bat
REM photo, OCR on GPU, 3 s budget
venv\Scripts\python.exe scripts\time_detect.py photo --photo shelf.jpg --request "angiolite 2.5 x 29" --budget 3 --device 0 --ocr-cuda

REM service: models stay loaded, one JSON request per line
venv\Scripts\python.exe scripts\time_detect.py serve --device 0 --ocr-cuda --skim-cache-s 120 < requests.jsonl

REM live camera (RealSense via the config camera section, or a camera index / stream URL)
venv\Scripts\python.exe scripts\time_detect.py live --source 0 --request "nagomi 3/24" --budget 6 --stable-frames 2
```

Service lines: `{"request": "angiolite 2.5 x 29", "photo": "shelf.jpg"}` asks for a box;
`{"look": "shelf.jpg"}` (photo) or `{"look": true}` (one frame from `--source` / the camera) only detects and skims the
shelf into the cache, so send it when the robot stops in front of a shelf. `--skim-cache-s 0` (or `--no-skim`) turns
the cache off: every request skims again.

Main knobs: `--budget`, `--tick-read` (reading seconds per frame, live), `--top-k`, `--reread`, `--max-reads`,
`--no-skim` (confidence order only), `--strip-h` / `--per-page` (mosaic), `--gpu-mem-mb`.

## 6. What was tested and what was not

Tested here (Linux container, CPU only, no model files, no shelf photos):

* `tests/test_time_detect.py` (14 before the skim cache; 18 now): PICK reads only the skimmed box and stops; PICK waits for a stable track without a
  second read; a conflict drops the box; `needs_confirmation` re-reads after the delay and is never fused into a MATCH;
  deadline gives HOLD and no read is started that cannot finish; unpointed boxes limited to top-k and read once; skim
  once per track; JSON schema; skim score; mosaic token mapping; angle.
* Mosaic vs one call per crop, real RapidOCR (PP-OCRv6 small, CPU, 4 threads), 12 synthetic spines (putText): the same
  text for 12/12, 1300 ms -> 520 ms.
* Service smoke test with the real OCR and `read_target_evidence`, fake detector, synthetic 4-box frame: the skim pointed
  only at the requested box; its read was `candidate` (one source only) so there was **no PICK** (two-source rule
  holds), HOLD on that box after 2.5 s.

Not tested: the AI PC GPU (memory and times above are estimates), the YOLO detector inside the service, real shelf
photos / Tasks 1-3, live camera, accuracy against the current `read_all` reader. Next step: run Tasks 1-3 photos with
`photo` mode on the AI PC, compare TP / FP / time with the final reader, and read `nvidia-smi` during the run.
* Skim per shelf view (2026-12-07): `tests/test_time_detect.py` +4 (cache hit needs the same place and the same spine
  print; drop / newest view replaces; a second request reuses the shelf skim, skims only the changed place and decides
  the same; `look` fills the cache before the first request). Service path (`Service` + `do_look` + serve requests),
  real RapidOCR on CPU (4 threads), 15 requests on dataset photos with **label boxes instead of YOLO** (no model file
  here): the same 15/15 decisions as without the cache; time per request mean 4.1 s -> 2.8 s, median 2.4 s, 5/15 under
  2 s; one `look` costs about 2.0-2.2 s. Not tested: live RealSense (camera moves, light changes), the real detector,
  OCR on the AI PC GPU. Under 2 s for every request still needs GPU OCR or fewer OCR calls per read (the second changes
  the evidence code and needs the owner's decision).
