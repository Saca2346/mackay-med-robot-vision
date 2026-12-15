"""The Mackay vision reader as a local API: the models load once, then any number of photos. No AI PC, server or
network needed: everything runs on this computer (GPU if usable, else CPU, same decisions).

Python (one Vision per process; on Windows keep the calls under `if __name__ == "__main__":`, the OCR processes
re-import the main script):

    import sys; sys.path.insert(0, r"C:\\mackay\\kit")
    from vision_api import Vision

    if __name__ == "__main__":
        v = Vision()                                   # device="auto" | "cuda" | "cpu", procs=0 (= kit default)
        r = v.pick("shelf.jpg", "angiolite 4 x 19", webcam=True)
        print(r["decision"], r["pick"] and r["pick"]["box"], r["grasp"] and r["grasp"]["center_px"])
        r = v.pick(frame_bgr, "chroma 2.75 x 33")      # a numpy image (BGR, as OpenCV) works too
        v.close()

HTTP (any language; JSON in, JSON out; one request at a time, others wait):

    kit\\venv\\Scripts\\python kit\\vision_api.py serve [--port 8765] [--host 127.0.0.1] [--device auto]

    GET  /health   -> {"ok": true, "device": ..., "ocr_processes": ...}
    POST /pick     {"image_path": "C:/photos/shelf.jpg"  or  "image_b64": "<jpg/png bytes, base64>",
                    "request": "angiolite 4 x 19", "webcam": false,
                    "depth_path": "d.npy" (optional, metres) , "intrinsics": [fx, fy, cx, cy] (with depth),
                    "out": "folder" (optional: result.json, preview.jpg, crops/, grasp.jsonl written there)}
               -> the same JSON as run.py's result.json (decision, pick, grasp, boxes, times)

The host is 127.0.0.1 (this computer only) unless --host says otherwise, e.g. 0.0.0.0 for the robot's PC on the
same network; there is no login, so open it only on a trusted network.
"""
import json
import os
import sys
import threading
import time
from datetime import datetime

HERE = os.path.dirname(os.path.abspath(__file__))
SOURCE = "https://github.com/Saca2346/mackay-med-robot-vision"   # AGPL-3.0 (LICENSE); a changed copy: put its own source
_ACTIVE = None


def bbox(poly):
    xs, ys = [float(p[0]) for p in poly], [float(p[1]) for p in poly]
    return [round(min(xs), 1), round(min(ys), 1), round(max(xs), 1), round(max(ys), 1)]


def corners(poly):
    return [[round(float(x), 1), round(float(y), 1)] for x, y in poly]


class Vision:
    """The reader with the kit's final flags (kit/run.py FINAL), loaded once."""

    def __init__(self, device="auto", procs=0, classic=False, focus=None, tag="api", verbose=True):
        global _ACTIVE
        if _ACTIVE is not None:
            raise RuntimeError("one Vision per process: the reader keeps its state in module globals")
        sys.path.insert(0, HERE)
        import run as R
        from ocr_models import ensure
        ensure()                                   # the OCR models from the repository: no download, no network
        gpu = R.usable_gpu() if device in ("auto", "cuda") else None
        if device == "cuda" and not gpu and verbose:
            print("no usable NVIDIA GPU for this PyTorch / onnxruntime build: running on the CPU", flush=True)
        dev = "cuda" if gpu else "cpu"
        self.procs = procs or (6 if gpu else max(2, min(8, (os.cpu_count() or 4) // 2)))
        self.device = gpu or "cpu"
        os.environ["KIT_DET_DEVICE"] = "0" if gpu else "cpu"
        if gpu:
            os.environ["OCR_ALGO"] = "HEURISTIC"
        flags = R.FINAL.split() + ["--det", R.MODEL, "--refine-device", dev, "--proc-device", dev, "--ocr", dev,
                                   "--procs", str(self.procs), "--tag", tag]
        if classic:
            flags += R.CLASSIC
        if focus is not None:
            flags += ["--focus", str(focus)]
        self.program = ("AI PC reader, defaults of 14 Dec 2026 (job 103 + owner rules): " + R.FINAL
                        + (" " + " ".join(R.CLASSIC) + " (classic)" if classic else "")
                        + (f" --focus {focus}" if focus is not None else ""))
        if verbose:
            print(f"loading model B (2 views) and {self.procs} OCR processes on {self.device} ...", flush=True)
        argv, cwd = sys.argv, os.getcwd()
        sys.argv = ["aipc_main.py", "run"] + flags                 # aipc_tasks reads its options from sys.argv
        sys.path.insert(0, R.TASKS)
        t = time.perf_counter()
        try:
            import aipc_tasks as T
        finally:
            sys.argv = argv
        self.cwd = cwd       # aipc_tasks works from the repo folder (it changes to it); the caller's paths stay theirs
        self.T = T
        self.load_s = time.perf_counter() - t
        self.warm = False
        self.lock = threading.Lock()
        _ACTIVE = self
        if verbose:
            print(f"loaded in {self.load_s:.1f} s", flush=True)

    def look(self, image, webcam=False):
        """Skim the shelf ahead of the request (order only, never evidence), as the robot on arrival."""
        T = self.T
        T.WEBCAM_FRAME = webcam
        return T.look(self._frame(image))

    def path(self, p):
        """A path of the caller: relative to the folder the caller was in when Vision was made."""
        return p if p is None or os.path.isabs(p) else os.path.join(self.cwd, p)

    def _frame(self, image):
        import cv2
        if isinstance(image, (str, os.PathLike)):
            image = self.path(os.fspath(image))
            f = cv2.imread(image)
            if f is None:
                raise ValueError(f"cannot read photo: {image}")
            return f
        return image

    def warm_up(self, image, request, webcam=False):
        """One untimed read, as every timed AI PC run (the first read of a process is slower)."""
        T = self.T
        t = time.perf_counter()
        T.WEBCAM_FRAME = webcam
        T._CACHE.clear()
        f = self._frame(image)
        T.read_all(f, T.boxes(f), T.parse_request(request), time.perf_counter())
        self.warm = True
        return time.perf_counter() - t

    def pick(self, image, request, webcam=False, depth=None, intrinsics=None, out=None, warm_up=None, looked=None):
        """One request on one photo: steps 1-6 of kit/run.py. image = a path or a BGR numpy image; depth = metres,
        aligned to the photo, with intrinsics {"fx","fy","cx","cy"} or [fx, fy, cx, cy]. out = a folder for
        result.json, preview.jpg, crops/, grasp.jsonl (and the point cloud with depth); None = nothing written.
        warm_up: None = only before the first pick of this process. looked = what look() returned before this
        request (reported in the result). Returns the result.json dictionary."""
        with self.lock:
            return self._pick(image, request, webcam, depth, intrinsics, out, warm_up, looked)

    def _pick(self, image, request, webcam, depth, intrinsics, out, warm_up, looked):
        import cv2
        import numpy as np
        from src.box_grasp import grasp_info, save_pointcloud_npz
        T = self.T
        if isinstance(intrinsics, (list, tuple)):
            intrinsics = dict(zip(("fx", "fy", "cx", "cy"), (float(v) for v in intrinsics)))
        if (depth is None) != (intrinsics is None):
            raise ValueError("depth and intrinsics go together")
        req = T.parse_request(request)
        if isinstance(image, (str, os.PathLike)):
            image = self.path(os.fspath(image))
        out = self.path(out)
        warm_s = None
        if warm_up or (warm_up is None and not self.warm):
            warm_s = self.warm_up(image, request, webcam)
        if out:
            os.makedirs(out, exist_ok=True)

        # ---- steps 1-5: the AI PC reader, clock from the photo read to the PICK
        T.WEBCAM_FRAME = webcam
        T._CACHE.clear()
        T.SNAPPED.clear()
        t0 = time.perf_counter()
        frame = self._frame(image)
        groups = T.boxes(frame)
        detect_s = time.perf_counter() - t0
        pick, done, _ = T.read_all(frame, groups, req, t0)
        all_s = time.perf_counter() - t0
        if depth is not None and depth.shape[:2] != frame.shape[:2]:
            raise ValueError(f"depth {depth.shape[1]}x{depth.shape[0]} is not aligned to the photo "
                             f"{frame.shape[1]}x{frame.shape[0]}")

        dec = {i: (str(d), r) for i, d, _, r in done}
        match = str(T.MATCH)
        green = sorted(i for i, (d, _) in dec.items() if d == match)
        boxes, detections = [], []
        for i, g in enumerate(groups):
            d, reason = dec.get(i, ("not read", None))
            boxes.append({"box": i, "score": round(float(g.box.conf), 4), "bbox": bbox(g.box.poly),
                          "obb": corners(g.box.poly), "decision": d, "reason": reason,
                          "labels": [corners(lab.poly) for lab in g.labels]})
            detections.append({"cls": "box", "score": round(float(g.box.conf), 4), "bbox": bbox(g.box.poly), "box": i})
            for lab in g.labels:
                detections.append({"cls": lab.cls, "score": round(float(lab.conf), 4), "bbox": bbox(lab.poly), "box": i})
        res = {"photo": image if isinstance(image, str) else None, "request": request,
               "decision": "PICK" if pick else "no box verified", "pick": None, "green_boxes": green,
               "time_s": {"detect": round(detect_s, 3), "pick": round(pick[1], 3) if pick else None,
                          "all_boxes_read": round(all_s, 3), "model_load": round(self.load_s, 1),
                          "warm_up": round(warm_s, 1) if warm_s is not None else None},
               "look": dict(looked, reused=T.STAGE.get("look_hit"), skimmed_again=T.STAGE.get("look_miss"))
               if looked else None,
               "device": self.device, "ocr_processes": self.procs, "boxes": boxes, "detections": detections,
               "program": self.program, "grasp": None}

        # ---- step 6: grasp data of the PICK, exactly as production (scripts/test_webcam_box.py write_grasp)
        grasp = outline = None
        if pick:
            i = pick[0]
            outline = T.SNAPPED.get(i, groups[i].box.poly)
            res["pick"] = {"box": i, "score": round(float(groups[i].box.conf), 4), "bbox": bbox(groups[i].box.poly),
                           "obb": corners(groups[i].box.poly), "drawn_outline": corners(outline),
                           "time_s": round(pick[1], 3), "reason": dec[i][1]}
            info = T.save_parts("run", pick)                       # after the clock, as on the AI PC
            extra = {}
            if info:
                if out:
                    import shutil
                    shutil.copytree(os.path.join(T.OUT, info["crops"]["dir"]), os.path.join(out, "crops"),
                                    dirs_exist_ok=True)
                res["pick"]["crops"] = {k: v for k, v in info["crops"].items() if k != "dir"}
                if T.PARTS.get(i, {}).get("barcode_px") is not None:
                    extra["barcode_px"] = T.PARTS[i]["barcode_px"]
            no_grip = [lab.poly for lab in groups[i].labels] + ([extra["barcode_px"]] if "barcode_px" in extra else [])
            neighbours = [g.box.poly for j, g in enumerate(groups) if j != i]
            t_g = time.perf_counter()
            g = grasp_info(groups[i].box.poly, depth, intrinsics, neighbours=neighbours, no_grip=no_grip)
            if "barcode_px" in extra and depth is not None:
                extra["barcode_xyz_m"] = grasp_info(extra["barcode_px"], depth, intrinsics)["xyz_m"]
            grasp = {"time": datetime.now().isoformat(timespec="seconds"), "request": request, "track": i,
                     "status": "PICK", "frame_size": [int(frame.shape[1]), int(frame.shape[0])],
                     "intrinsics": intrinsics, **g, **extra, "pointcloud": None}
            if depth is not None and out:
                from pathlib import Path                    # a Path: the line names the file only, as in production
                grasp["pointcloud"] = save_pointcloud_npz(
                    Path(out) / f"grasp_{i}_{datetime.now():%Y%m%d_%H%M%S}.npz", groups[i].box.poly, depth,
                    intrinsics, neighbours=neighbours, frame_size=[int(frame.shape[1]), int(frame.shape[0])])
            res["time_s"]["grasp"] = round(time.perf_counter() - t_g, 3)
            res["grasp"] = grasp
        if not out:
            return res

        if grasp:
            with open(os.path.join(out, "grasp.jsonl"), "a", encoding="utf-8") as f:
                f.write(json.dumps(grasp) + "\n")
        with open(os.path.join(out, "result.json"), "w", encoding="utf-8") as f:
            json.dump(res, f, indent=1, default=str)
        vis = frame.copy()
        t = max(2, frame.shape[1] // 600)
        for gr in groups:
            cv2.polylines(vis, [np.rint(gr.box.poly).astype(np.int32)], True, (255, 210, 0), t, cv2.LINE_AA)
        if pick:
            cv2.polylines(vis, [np.rint(outline).astype(np.int32)], True, (60, 220, 0), 3 * t, cv2.LINE_AA)
            for q in grasp["no_grip_px"]:
                cv2.polylines(vis, [np.rint(q).astype(np.int32)], True, (60, 60, 230), t, cv2.LINE_AA)
            cx, cy = grasp["center_px"]
            ang = np.radians(grasp["angle_deg"])
            dx, dy = np.sin(ang) * grasp["spine_length_px"] / 2, np.cos(ang) * grasp["spine_length_px"] / 2
            cv2.line(vis, (int(cx - dx), int(cy - dy)), (int(cx + dx), int(cy + dy)), (0, 255, 255), t, cv2.LINE_AA)
            cv2.circle(vis, (int(cx), int(cy)), 4 * t, (0, 255, 255), -1, cv2.LINE_AA)
            txt = f"PICK box {pick[0]} in {pick[1]:.2f} s"
        else:
            txt = "no box verified"
        cv2.putText(vis, f"{request} -> {txt}", (20, 20 + 18 * t), cv2.FONT_HERSHEY_SIMPLEX, 0.5 * t,
                    (60, 220, 0) if pick else (80, 140, 255), t, cv2.LINE_AA)
        cv2.imwrite(os.path.join(out, "preview.jpg"), vis)
        return res

    def close(self):
        global _ACTIVE
        for pool in (self.T.PPOOL, self.T.SKIMPOOL, self.T.CROPPOOL):
            if pool:
                pool.shutdown()
        _ACTIVE = None


def serve(v, host="127.0.0.1", port=8765):
    """A small JSON server over HTTP (standard library only) around one Vision."""
    import base64
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    class Handler(BaseHTTPRequestHandler):
        def _send(self, code, obj):
            body = json.dumps(obj, default=str).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):  # noqa: N802 - http.server's name
            if self.path.rstrip("/") == "/health":
                return self._send(200, {"ok": True, "device": v.device, "ocr_processes": v.procs,
                                        "model_load_s": round(v.load_s, 1), "license": "AGPL-3.0",
                                        "source": SOURCE})   # AGPL section 13: network users can get the source
            return self._send(404, {"error": "GET /health or POST /pick"})

        def do_POST(self):  # noqa: N802
            if self.path.rstrip("/") != "/pick":
                return self._send(404, {"error": "POST /pick"})
            try:
                import cv2
                import numpy as np
                q = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
                if not q.get("request"):
                    raise ValueError('"request" is missing, e.g. "angiolite 4 x 19"')
                if q.get("image_b64"):
                    image = cv2.imdecode(np.frombuffer(base64.b64decode(q["image_b64"]), np.uint8), cv2.IMREAD_COLOR)
                    if image is None:
                        raise ValueError("image_b64 is not a readable jpg / png")
                elif q.get("image_path"):
                    image = q["image_path"]
                else:
                    raise ValueError('give "image_path" or "image_b64"')
                depth = np.load(v.path(q["depth_path"])).astype(np.float32) if q.get("depth_path") else None
                res = v.pick(image, q["request"], webcam=bool(q.get("webcam")), depth=depth,
                             intrinsics=q.get("intrinsics"), out=q.get("out"))
                return self._send(200, res)
            except (ValueError, KeyError, OSError, json.JSONDecodeError) as e:
                return self._send(400, {"error": str(e)})
            except Exception as e:  # noqa: BLE001 - the server keeps running; the error goes back to the caller
                return self._send(500, {"error": f"{type(e).__name__}: {e}"})

        def log_message(self, fmt, *args):
            print(f"{datetime.now():%H:%M:%S} {self.address_string()} {fmt % args}", flush=True)

    httpd = ThreadingHTTPServer((host, port), Handler)
    print(f"Mackay vision API on http://{host}:{port}  (GET /health, POST /pick; Ctrl+C to stop)", flush=True)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()
        v.close()


def main():
    import argparse
    ap = argparse.ArgumentParser(description="Mackay vision reader as a local API (models loaded once).")
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("serve", help="JSON over HTTP: GET /health, POST /pick")
    s.add_argument("--host", default="127.0.0.1", help="127.0.0.1 = this computer only; 0.0.0.0 = the local network")
    s.add_argument("--port", type=int, default=8765)
    s.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    s.add_argument("--procs", type=int, default=0)
    s.add_argument("--warm-up", metavar="PHOTO", help="an untimed read of this photo before serving (else the first pick)")
    a = ap.parse_args()
    v = Vision(device=a.device, procs=a.procs)
    if a.warm_up:
        print(f"warm-up {v.warm_up(v.path(a.warm_up), 'angiolite 4 x 19'):.1f} s", flush=True)
    serve(v, a.host, a.port)


if __name__ == "__main__":
    main()
