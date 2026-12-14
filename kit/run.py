"""Mackay vision, the whole architecture on one photo: which box, and the grasp data for the arm (Leon).

    python run.py PHOTO "REQUEST"
    python run.py example_photos\\task3_shelf_K10.png "angiolite 4 x 19" --webcam
    python run.py PHOTO "REQUEST" --depth depth.npy --intrinsics 912.3,911.8,640.1,400.2     (simulation / RealSense)

Steps (the AI PC reader with the final flags of 10 Nov 2026, job 103, then the production grasp step):
  1 detect   model B (YOLO26s-OBB) on two views merged, 1280 and 544 x 960
  2 crop     every box straightened, 4 outline variants
  3 read     PP-OCRv6 small (text finder + reader) and the text-direction classifier
  4 decide   two-source rule against the GTIN catalogue: PICK only when two independent sources agree
  5 outline  learned edge refiner for the drawn outline; PICK crops (product, brand, detail, barcode located)
  6 grasp    src/box_grasp.py as in production: centre, angle, spine size, gaps to the neighbours, no-grip zones
             (labels, barcode); with --depth + --intrinsics also xyz (m, camera frame), normal / approach and the
             point cloud .npz for GraspGen-X

Output, one folder per run in kit\\output\\<photo>_<time>\\ (or --out):
  result.json   the decision, the PICKed box (bbox + 4 corners), every box with its decision, times
  grasp.jsonl   one line per PICK, the same fields as production grasp.jsonl (docs: docs/GRASP_OUTPUT.md)
  grasp_<box>_<time>.npz   object + scene point cloud, only with --depth
  preview.jpg   every box (cyan), the PICK (green), the grasp centre and axis
  crops\\       product, brand, detail, barcode of the PICK
"""
import argparse
import json
import os
import sys
import time
from datetime import datetime

HERE = os.path.dirname(os.path.abspath(__file__))        # kit/ of the GitHub repo
ROOT = os.path.dirname(HERE)                              # the repo: src/, config/, aipc/tasks (the AI PC reader)
TASKS = os.path.join(ROOT, "aipc", "tasks")
MODEL = os.path.join(ROOT, "models", "box_y26_maxB.pt")  # not in Git: from the team's Drive (kit/README.md)
FINAL = ("--imgsz 544x960 --workers 27 --cls-cpu 1 --proc-threads 1 --order skim --snap 1 --refine 1 "
         "--draw-imgsz 1280 --variants 1 --lazy 1 --ordered-prefetch 1 --priority 1 --refine-webcam 0 "
         "--webcam-ends 1 --views B:1280:0+B:544x960:0 --alt-views 1 --alt-lazy 1 --skim-name 1 --split-sizes 1 "
         "--spine-size 1 --par-variants 1 --pick-crops 1 --top-k 6 --ref-order 1"   # job 103 + 9 Dec order options (no device options)
         " --text-identity 1 --rescue 2 --rescue-late 1 --focus 2 --expand 1 --stop-at-pick 1 --shared-reader 1 --ref-name 1")  # 13 Dec: the owner's defaults (final_1208.py)
CLASSIC = ["--text-identity", "0", "--rescue", "0", "--rescue-late", "0", "--focus", "-1", "--expand", "0", "--stop-at-pick", "0", "--ref-name", "0"]  # before 13 Dec


def usable_gpu():
    """An NVIDIA GPU that this PyTorch build can really run on (CUDA 13 builds need compute capability 7.5+) and
    onnxruntime-gpu for the OCR; else None (the CPU is used, same decisions)."""
    try:
        import onnxruntime
        import torch
        if not torch.cuda.is_available() or "CUDAExecutionProvider" not in onnxruntime.get_available_providers():
            return None
        (torch.ones(8, device="cuda") * 2).sum().item()          # fails on a GPU this build has no kernels for
        return torch.cuda.get_device_name(0)
    except Exception:  # noqa: BLE001
        return None


def load_depth(path, scale):
    import numpy as np
    if path.lower().endswith(".npy"):
        return np.load(path).astype(np.float32)            # already metres
    import cv2
    d = cv2.imread(path, cv2.IMREAD_UNCHANGED)             # 16-bit png: units of --depth-scale (default mm)
    if d is None:
        sys.exit(f"cannot read depth image: {path}")
    return d.astype(np.float32) * scale


def bbox(poly):
    xs, ys = [float(p[0]) for p in poly], [float(p[1]) for p in poly]
    return [round(min(xs), 1), round(min(ys), 1), round(max(xs), 1), round(max(ys), 1)]


def corners(poly):
    return [[round(float(x), 1), round(float(y), 1)] for x, y in poly]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("photo")
    ap.add_argument("request", help='e.g. "angiolite 4 x 19", "Chroma, 2.75 , 33", "permanent sled bag 2029-03-24"')
    ap.add_argument("--out", help="output folder (default kit\\output\\<photo>_<time>)")
    ap.add_argument("--webcam", action="store_true", help="the photo is a webcam frame (Task 3 shelf stills)")
    ap.add_argument("--depth", help="depth image aligned to the photo: .npy in metres, or a 16-bit .png (see --depth-scale)")
    ap.add_argument("--depth-scale", type=float, default=0.001, help="metres per unit of a .png depth (default 0.001 = mm)")
    ap.add_argument("--intrinsics", help="fx,fy,cx,cy of the photo's camera (needed with --depth)")
    ap.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    ap.add_argument("--look", metavar="PHOTO|same",
                    help="skim the shelf ahead of the request (order only, never evidence; as the AI PC's --look 1 of "
                         "8 Dec): a photo of the same shelf view taken before the request, or 'same' for this photo "
                         "(photo tasks); not in the PICK time")
    ap.add_argument("--procs", type=int, default=0, help="OCR processes (default 6 on a GPU, the AI PC's 13 Dec default, "
                                                         "else half the CPU threads, at most 8)")
    ap.add_argument("--no-warmup", action="store_true", help="skip the untimed warm-up run")
    ap.add_argument("--text-rule", action="store_true",
                    help="kept for old commands: the owner's rule of 10 Dec (product + size read in full and unique on the "
                         "shelf) is the DEFAULT since 13 Dec")
    ap.add_argument("--focus", type=int, default=None, metavar="K",
                    help="search only for the requested box: read the boxes the skim points at + K others (default 2 since "
                         "13 Dec, with expand: nothing found -> the rest is read; -1 = read every box)")
    ap.add_argument("--classic", action="store_true",
                    help="the reader as before 13 Dec: two independent sources only, every box read, no rescue read")
    ap.add_argument("--ref-name", action="store_true",
                    help="kept for old commands: the product name taken from a REF read on the box (text rule) is the "
                         "DEFAULT since 13 Dec (owner's decision after the test)")
    a = ap.parse_args()
    photo = os.path.abspath(a.photo)
    if not os.path.isfile(photo):
        sys.exit(f"photo not found: {photo}")
    stem = os.path.splitext(os.path.basename(photo))[0]
    out = os.path.abspath(a.out or os.path.join(HERE, "output", f"{stem}_{datetime.now():%Y%m%d_%H%M%S}"))
    os.makedirs(out, exist_ok=True)
    depth = intr = None
    if a.depth or a.intrinsics:
        if not (a.depth and a.intrinsics):
            sys.exit("--depth and --intrinsics go together")
        depth = load_depth(os.path.abspath(a.depth), a.depth_scale)
        fx, fy, cx, cy = (float(v) for v in a.intrinsics.split(","))
        intr = {"fx": fx, "fy": fy, "cx": cx, "cy": cy}

    gpu = usable_gpu() if a.device in ("auto", "cuda") else None
    if a.device == "cuda" and not gpu:
        print("no usable NVIDIA GPU for this PyTorch / onnxruntime build: running on the CPU", flush=True)
    dev = "cuda" if gpu else "cpu"
    procs = a.procs or (6 if gpu else max(2, min(8, (os.cpu_count() or 4) // 2)))
    look_path = None
    if a.look:
        look_path = photo if a.look == "same" else os.path.abspath(a.look)
        if not os.path.isfile(look_path):
            sys.exit(f"look photo not found: {look_path}")
    os.environ["KIT_DET_DEVICE"] = "0" if gpu else "cpu"
    if gpu:
        os.environ["OCR_ALGO"] = "HEURISTIC"
    flags = FINAL.split() + ["--det", MODEL, "--refine-device", dev,
                             "--proc-device", dev, "--ocr", dev, "--procs", str(procs), "--tag", "run"]
    if a.classic:
        flags += CLASSIC
    if a.focus is not None:
        flags += ["--focus", str(a.focus)]
    sys.argv = ["aipc_main.py", "run"] + flags
    sys.path.insert(0, TASKS)
    print(f"loading model B (2 views) and {procs} OCR processes on {gpu or 'CPU'} ...", flush=True)
    t_load = time.perf_counter()
    import cv2
    import numpy as np
    import aipc_tasks as T
    from src.box_grasp import grasp_info, save_pointcloud_npz
    load_s = time.perf_counter() - t_load
    print(f"loaded in {load_s:.1f} s", flush=True)

    req = T.parse_request(a.request)
    warm_s = None
    if not a.no_warmup:                       # as every timed AI PC run: one untimed call first
        t_w = time.perf_counter()
        T.WEBCAM_FRAME = a.webcam
        T._CACHE.clear()
        f0 = cv2.imread(photo)
        T.read_all(f0, T.boxes(f0), req, time.perf_counter())
        warm_s = time.perf_counter() - t_w
    looked = None
    if look_path:                             # the look: as the robot arrives, before the request (not in the PICK time)
        T.WEBCAM_FRAME = a.webcam
        looked = T.look(cv2.imread(look_path))

    # ---- steps 1-5: the AI PC reader, clock from the photo read to the PICK
    T.WEBCAM_FRAME = a.webcam
    T._CACHE.clear()
    T.SNAPPED.clear()
    t0 = time.perf_counter()
    frame = cv2.imread(photo)
    if frame is None:
        sys.exit(f"cannot read photo: {photo}")
    groups = T.boxes(frame)
    detect_s = time.perf_counter() - t0
    pick, done, _ = T.read_all(frame, groups, req, t0)
    all_s = time.perf_counter() - t0
    if depth is not None and depth.shape[:2] != frame.shape[:2]:
        sys.exit(f"depth {depth.shape[1]}x{depth.shape[0]} is not aligned to the photo {frame.shape[1]}x{frame.shape[0]}")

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
    res = {"photo": photo, "request": a.request, "decision": "PICK" if pick else "no box verified",
           "pick": None, "green_boxes": green,
           "time_s": {"detect": round(detect_s, 3), "pick": round(pick[1], 3) if pick else None,
                      "all_boxes_read": round(all_s, 3), "model_load": round(load_s, 1),
                      "warm_up": round(warm_s, 1) if warm_s is not None else None},
           "look": dict(looked, photo=look_path, reused=T.STAGE.get("look_hit"), skimmed_again=T.STAGE.get("look_miss"))
           if looked else None,
           "device": gpu or "cpu", "ocr_processes": procs, "boxes": boxes, "detections": detections,
           "program": "AI PC reader, defaults of 14 Dec 2026 (job 103 + owner rules): " + FINAL
                      + (" " + " ".join(CLASSIC) + " (classic)" if a.classic else "")
                      + (f" --focus {a.focus}" if a.focus is not None else "")}

    # ---- step 6: grasp data of the PICK, exactly as production (scripts/test_webcam_box.py write_grasp)
    grasp = None
    if pick:
        i = pick[0]
        outline = T.SNAPPED.get(i, groups[i].box.poly)
        res["pick"] = {"box": i, "score": round(float(groups[i].box.conf), 4), "bbox": bbox(groups[i].box.poly),
                       "obb": corners(groups[i].box.poly), "drawn_outline": corners(outline),
                       "time_s": round(pick[1], 3), "reason": dec[i][1]}
        info = T.save_parts("run", pick)                       # after the clock, as on the AI PC
        extra = {}
        if info:
            import shutil
            shutil.copytree(os.path.join(T.OUT, info["crops"]["dir"]), os.path.join(out, "crops"), dirs_exist_ok=True)
            res["pick"]["crops"] = {k: v for k, v in info["crops"].items() if k != "dir"}
            if T.PARTS.get(i, {}).get("barcode_px") is not None:
                extra["barcode_px"] = T.PARTS[i]["barcode_px"]
        no_grip = [lab.poly for lab in groups[i].labels] + ([extra["barcode_px"]] if "barcode_px" in extra else [])
        neighbours = [g.box.poly for j, g in enumerate(groups) if j != i]
        t_g = time.perf_counter()
        g = grasp_info(groups[i].box.poly, depth, intr, neighbours=neighbours, no_grip=no_grip)
        if "barcode_px" in extra and depth is not None:
            extra["barcode_xyz_m"] = grasp_info(extra["barcode_px"], depth, intr)["xyz_m"]
        grasp = {"time": datetime.now().isoformat(timespec="seconds"), "request": a.request, "track": i,
                 "status": "PICK", "frame_size": [int(frame.shape[1]), int(frame.shape[0])], "intrinsics": intr,
                 **g, **extra, "pointcloud": None}
        if depth is not None:
            from pathlib import Path                    # a Path: the line names the file only, as in production
            grasp["pointcloud"] = save_pointcloud_npz(
                Path(out) / f"grasp_{i}_{datetime.now():%Y%m%d_%H%M%S}.npz", groups[i].box.poly, depth, intr,
                neighbours=neighbours, frame_size=[int(frame.shape[1]), int(frame.shape[0])])
        res["time_s"]["grasp"] = round(time.perf_counter() - t_g, 3)
        with open(os.path.join(out, "grasp.jsonl"), "a", encoding="utf-8") as f:
            f.write(json.dumps(grasp) + "\n")
        res["grasp"] = grasp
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
    cv2.putText(vis, f"{a.request} -> {txt}", (20, 20 + 18 * t), cv2.FONT_HERSHEY_SIMPLEX, 0.5 * t,
                (60, 220, 0) if pick else (80, 140, 255), t, cv2.LINE_AA)
    cv2.imwrite(os.path.join(out, "preview.jpg"), vis)

    print(f'request "{a.request}": ' + (f"PICK box {pick[0]} in {pick[1]:.2f} s" if pick else "no box verified")
          + f" | {len(groups)} boxes, detect {detect_s:.2f} s, all read {all_s:.2f} s | green {green} | {gpu or 'cpu'}")
    if grasp:
        xyz = grasp["xyz_m"]
        print(f"grasp: centre {grasp['center_px']} px, angle {grasp['angle_deg']} deg, spine "
              f"{grasp['spine_width_px']} x {grasp['spine_length_px']} px"
              + (f", xyz {xyz} m, depth valid {grasp['depth_valid']:.0%}" if xyz else ", no depth (pixels only)"))
    print(f"-> {out}")
    for pool in (T.PPOOL, T.SKIMPOOL, T.CROPPOOL):
        if pool:
            pool.shutdown()


if __name__ == "__main__":
    main()
