"""Time-based detection service (docs/TIME_BASED_DETECTION.md): load the detector and the OCR once, warm them up,
keep them in memory, and answer requests under a time budget. Output: JSON lines (one event per line).

  photo   one photo, one request:
          python scripts/time_detect.py photo --photo shelf.jpg --request "angiolite 2.5 x 29" --budget 3
  serve   many requests, models stay loaded; one JSON object per input line on stdin
          {"request": "angiolite 2.5 x 29", "photo": "shelf.jpg"}   (or "camera": true with --source)
          python scripts/time_detect.py serve --budget 3 < requests.jsonl
  live    camera / stream, one request, ends on PICK / HOLD / TIMEOUT:
          python scripts/time_detect.py live --source 0 --request "nagomi 3/24" --budget 6

Skim per shelf view (serve): the skim of every box is kept across requests (SkimCache, --skim-cache-s seconds), so a
request on a shelf already seen pays only for its reads. Send a look when the robot arrives at the shelf, before the
first request:  {"look": "shelf.jpg"}  or  {"look": true}  (one camera frame from --source). A box that moved or
changed is skimmed again; a picked box is forgotten. The skim orders the reads only; decisions come from fresh reads.

GPU (AI PC): --ocr-cuda puts the OCR on CUDA in THIS process (one CUDA context), with a memory cap per engine
(--gpu-mem-mb), arena growth as requested (not power of two) and heuristic cuDNN algorithm search.
Decisions: read_target_evidence (two independent sources in one read; dated requests need the printed date,
src/box_verifier.REQUIRED_EXPIRY). Logs go to --out (default results/sesi_time/<time>), never results/bukti_*."""
from __future__ import annotations

import argparse
import datetime as dt
import json
import pathlib
import sys
import threading
import time

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

import src.box_verifier as box_verifier  # noqa: E402  (module flag REQUIRED_EXPIRY)
from src.config import load_config, resolve  # noqa: E402
from src.time_detect import (Box, Budget, SkimCache, TimeBasedDetector, mosaic, run_photo,  # noqa: E402
                              split_tokens)


def out_folder(arg: str | None) -> pathlib.Path:
    folder = pathlib.Path(arg) if arg else resolve("results/sesi_time") / dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    if any(part.startswith("bukti_") for part in folder.resolve().parts):
        raise SystemExit("--out must not be an evidence folder (results/bukti_*): AGENTS.md rule 5")
    folder.mkdir(parents=True, exist_ok=True)
    return folder


class Lazy:
    """prepare_crops of one box, made only when the skim or a read asks for it (most boxes are never read)."""

    def __init__(self, frame, group, cfg):
        self.frame, self.group, self.cfg, self._crops = frame, group, cfg, None

    @property
    def crops(self):
        if self._crops is None:
            from src.box_evidence import prepare_crops
            self._crops = prepare_crops(self.frame, self.group, self.cfg)
        return self._crops

    def spine(self):
        return self.crops[1]


class Service:
    def __init__(self, args):
        t0 = time.perf_counter()
        self.cfg = cfg = load_config(resolve(args.config))
        model = cfg["model"]
        if args.imgsz:
            size = [int(v) for v in args.imgsz.split(",")]
            model["imgsz"] = size[0] if len(size) == 1 else size
        if args.device:
            model["device"] = args.device
        weights = resolve(args.weights or model["weights"])
        if not weights.exists():
            raise SystemExit(f"Model not found: {weights}")
        from src.box_catalog import Catalog
        from src.box_detector import BoxDetector
        from src.box_ocr import SizeTextReader
        self.det = BoxDetector(str(weights), model["task"], model["imgsz"], model["device"], model["conf"],
                               model["iou"], cfg["classes"], fixed_input=bool(model.get("fixed_input", False)))
        cuda = None
        if args.ocr_cuda:
            cuda = {"gpu_mem_limit": int(args.gpu_mem_mb) << 20, "arena_extend_strategy": "kSameAsRequested",
                    "cudnn_conv_algo_search": "HEURISTIC"}

        def reader():
            return SizeTextReader(cfg["ocr"]["engine"], cfg["ocr"]["retry_flip_below"],
                                  threads=int(args.ocr_threads), use_cuda=bool(args.ocr_cuda),
                                  backend=cfg["ocr"].get("backend", "onnxruntime"), cuda_options=cuda)
        # two engines in ONE process (one CUDA context): one reads the chosen box, the other skims new boxes
        self.reader, self.skimmer = reader(), reader()
        self.catalog = Catalog(resolve(cfg.get("verify", {}).get("catalog_csv", "data/gtin_catalog.csv")))
        self.skim_cache = make_skim_cache(args)
        self.load_s = time.perf_counter() - t0
        t1 = time.perf_counter()
        self.det.detect(np.zeros((720, 1280, 3), np.uint8))          # warm-up, discarded
        warm = np.full((64, 360, 3), 255, np.uint8)
        cv2.putText(warm, "Warmup 12345", (8, 42), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 0), 2)
        self.reader.read_once(warm)
        self.skimmer.read_once(mosaic([warm] * 4)[0][0])
        self.warm_s = time.perf_counter() - t1
        self.args = args

    def detect(self, frame):
        from scripts.test_webcam_box import WIDE_X, drop_wide
        from src.box_detector import group_labels
        dets, _ = self.det.detect(frame)
        groups, _ = group_labels(dets, self.cfg["grouping"]["min_label_overlap"])
        groups = drop_wide(groups, self.cfg["grouping"].get("max_width_x_median", WIDE_X))
        out = []
        for g in groups:
            lazy = Lazy(frame, g, self.cfg)
            out.append(Box(poly=np.asarray(g.box.poly, np.float32), conf=float(g.box.conf), payload=lazy,
                           spine=lazy.spine, has_label=bool(g.labels)))
        return out

    def skim(self, spines):
        pages, rects = mosaic(spines, strip_h=self.args.strip_h, max_w=640, per_page=self.args.per_page)
        tokens = [[(t.text, t.conf, t.poly) for t in self.skimmer.read_once(p).tokens] for p in pages]
        return split_tokens(tokens, rects)

    def read(self, lazy, req):
        from src.box_target_evidence import read_target_evidence
        ev, d, reason, *_ = read_target_evidence(*lazy.crops, self.reader, self.cfg, req, self.catalog, attempt=3,
                                                 identity_verified=True)
        return d, reason

    def engine(self, stable_frames):
        a = self.args
        return TimeBasedDetector(self.detect, self.read, None if a.no_skim else self.skim,
                                 budget=Budget(total_s=a.budget, tick_read_s=a.tick_read),
                                 top_k=a.top_k, stable_frames=stable_frames, reread_s=a.reread,
                                 max_reads=a.max_reads, skim_cache=getattr(self, "skim_cache", None))


def make_skim_cache(args):
    s = float(getattr(args, "skim_cache_s", 0) or 0)
    return SkimCache(max_age_s=s) if s > 0 and not getattr(args, "no_skim", False) else None


def parse(text, cfg):
    from src.box_order import parse_order
    items = parse_order(text, cfg.get("catalog"))
    if len(items) != 1 or items[0].qty != 1:
        raise ValueError("one box per request")
    return items[0].req


class Sink:
    def __init__(self, folder: pathlib.Path, echo: bool):
        self.path = folder / "events.jsonl"
        self.f = self.path.open("a", encoding="utf-8")
        self.echo = echo
        self.lock = threading.Lock()

    def write(self, events):
        with self.lock:
            for e in events:
                line = json.dumps(e, ensure_ascii=False)
                self.f.write(line + "\n")
                if self.echo or e["event"] in ("pick", "hold", "timeout", "start"):
                    print(line, flush=True)
            self.f.flush()


def do_photo(svc, sink, path, text):
    frame = cv2.imread(str(path))
    if frame is None:
        sink.write([{"v": 1, "event": "error", "request": text, "reason": f"cannot read photo {path}"}])
        return
    req = parse(text, svc.cfg)
    box_verifier.REQUIRED_EXPIRY = req.expiry
    eng = svc.engine(stable_frames=1)
    sink.write(run_photo(eng, frame, req, text))


def grab_frame(svc, source):
    """One frame from a camera / stream (look without a photo)."""
    src_arg = int(source) if str(source).isdigit() else source
    if isinstance(src_arg, int) or str(source).lower() == "realsense":
        from src.box_camera import open_camera
        cam, _, _ = open_camera(dict(svc.cfg.get("camera", {})), src_arg if isinstance(src_arg, int) else None)
    else:
        cam = cv2.VideoCapture(src_arg)
    if cam is None:
        return None
    try:
        frame = None
        for _ in range(5):                               # let exposure settle, keep the last good frame
            ok, f = cam.read()
            if ok and f is not None:
                frame = f
        return frame
    finally:
        for close in (getattr(cam, "release", None), getattr(cam, "close", None)):
            if close:
                close()
                break


def do_look(svc, sink, photo=None, source=None):
    """Robot at the shelf, no request yet: detect + skim every box into the shelf's SkimCache."""
    frame = cv2.imread(str(photo)) if photo else grab_frame(svc, source)
    if frame is None:
        sink.write([{"v": 1, "event": "error", "request": "", "reason": f"look: no frame ({photo or source})"}])
        return None
    e = svc.engine(stable_frames=1).look(frame)
    sink.write([e])
    return e


def do_live(svc, sink, source, text, folder):
    from src.box_camera import open_camera
    from src.box_stream import LatestFrame
    req = parse(text, svc.cfg)
    box_verifier.REQUIRED_EXPIRY = req.expiry
    src_arg = int(source) if str(source).isdigit() else source
    if isinstance(src_arg, int) or str(source).lower() == "realsense":
        cam, _, _ = open_camera(dict(svc.cfg.get("camera", {})), src_arg if isinstance(src_arg, int) else None)
    else:
        cam = cv2.VideoCapture(src_arg)
    stream = LatestFrame(cam)
    eng = svc.engine(stable_frames=svc.args.stable_frames)
    sink.write(eng.request(req, text))
    last = None
    try:
        while not eng.done:
            frame = stream.get(timeout=0.5)
            if frame is not None:
                last = frame
            if frame is None:
                if stream.ended:
                    sink.write(eng.finish())
                    break
                if eng.budget.expired():
                    sink.write(eng.finish())
                continue
            sink.write(eng.step(frame))
    finally:
        stream.stop()
        for close in (getattr(cam, "release", None), getattr(cam, "close", None)):
            if close:
                close()
                break
    if eng.result and svc.args.save_pick and eng.result["event"] == "pick" and last is not None:
        img = last.copy()
        cv2.polylines(img, [np.asarray(eng.result["obb"], np.int32)], True, (0, 255, 0), 3)
        cv2.imwrite(str(folder / f"pick_{dt.datetime.now():%H%M%S}.jpg"), img)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=("photo", "serve", "live"))
    ap.add_argument("--photo")
    ap.add_argument("--request")
    ap.add_argument("--source", default="0")
    ap.add_argument("--config", default="config/box_pipeline_config_webcam_eleven.yaml")
    ap.add_argument("--weights")
    ap.add_argument("--device", help="detector device, e.g. 0 / cuda:0 / cpu / intel:gpu.0")
    ap.add_argument("--imgsz", help="detector input, e.g. 1280 or 544,960")
    ap.add_argument("--budget", type=float, default=3.0, help="seconds per request (deadline)")
    ap.add_argument("--tick-read", type=float, default=0.6, help="reading seconds per frame (live)")
    ap.add_argument("--top-k", type=int, default=3, help="boxes read that the skim did not point at")
    ap.add_argument("--stable-frames", type=int, default=2, help="live: frames a MATCH box must stay tracked")
    ap.add_argument("--reread", type=float, default=0.4, help="seconds before a needs_confirmation box is read again")
    ap.add_argument("--max-reads", type=int, default=3)
    ap.add_argument("--no-skim", action="store_true", help="read in detector-confidence order, no skim OCR")
    ap.add_argument("--skim-cache-s", type=float, default=120.0,
                    help="serve: keep the shelf skim this many seconds across requests (0 = skim every request)")
    ap.add_argument("--strip-h", type=int, default=56)
    ap.add_argument("--per-page", type=int, default=14)
    ap.add_argument("--ocr-cuda", action="store_true", help="OCR on CUDA (onnxruntime-gpu)")
    ap.add_argument("--gpu-mem-mb", type=int, default=1024, help="CUDA memory cap per OCR engine (with --ocr-cuda)")
    ap.add_argument("--ocr-threads", type=int, default=4, help="CPU threads per OCR engine")
    ap.add_argument("--out", help="log folder (default results/sesi_time/<time>; never results/bukti_*)")
    ap.add_argument("--echo", action="store_true", help="print every event, not only start / pick / hold / timeout")
    ap.add_argument("--save-pick", action="store_true", help="live: save the PICK frame with its outline")
    args = ap.parse_args(argv)
    folder = out_folder(args.out)
    svc = Service(args)
    sink = Sink(folder, args.echo)
    sink.write([{"v": 1, "t": 0, "ts": dt.datetime.now(dt.timezone.utc).isoformat(), "frame": -1, "event": "ready",
                 "request": "", "load_s": round(svc.load_s, 2), "warmup_s": round(svc.warm_s, 2),
                 "log": str(sink.path)}])
    print(json.dumps({"event": "ready", "load_s": round(svc.load_s, 2), "warmup_s": round(svc.warm_s, 2),
                      "log": str(sink.path)}), flush=True)
    if args.mode == "photo":
        if not (args.photo and args.request):
            raise SystemExit("photo mode needs --photo and --request")
        do_photo(svc, sink, args.photo, args.request)
    elif args.mode == "live":
        if not args.request:
            raise SystemExit("live mode needs --request")
        do_live(svc, sink, args.source, args.request, folder)
    else:
        for line in sys.stdin:
            line = line.strip()
            if not line:
                continue
            try:
                job = json.loads(line)
                if job.get("look"):
                    do_look(svc, sink, job["look"] if isinstance(job["look"], str) else None,
                            job.get("source", args.source))
                elif job.get("photo"):
                    do_photo(svc, sink, job["photo"], job["request"])
                else:
                    do_live(svc, sink, job.get("source", args.source), job["request"], folder)
            except Exception as exc:  # noqa: BLE001 - one bad request must not stop the service
                sink.write([{"v": 1, "event": "error", "request": line[:200], "reason": f"{type(exc).__name__}: {exc}"}])


if __name__ == "__main__":
    main()
