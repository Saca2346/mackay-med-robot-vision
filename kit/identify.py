"""Every box on one photo with the product read on it: one image in, one JSON file out.

    python identify.py PHOTO result.json [--webcam] [--device auto|cuda|cpu]

result.json is a list, one entry per detected box, pixels of the input photo:

    [{"cls": "angiolite", "size": "4 x 19", "verified": true, "score": 0.93, "bbox": [x1, y1, x2, y2],
      "obb": [[x, y] x 4], "box": 6, "read": ["angiolite 4 x 19"]}, ...]

cls       the product read on the box (from the printed text / REF, by the AI PC reader's OCR), "box" if nothing was read.
          The detector itself has only the class "box"; the product always comes from the reading.
size      diameter x length when they were read, else null.
verified  true only when the reader's two-source rule confirms that identity on this box (as for a PICK); false =
          one source only (a guess from the text, do not act on it).
score     the detector's confidence for the box.
This reads EVERY box fully (the AI PC reader's Drive discovery, `discover_all`): several seconds per photo on a GPU,
much longer on a CPU. To find ONE requested box fast use run.py instead.
"""
import argparse
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from run import FINAL, MODEL, TASKS, corners, bbox, usable_gpu  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("photo")
    ap.add_argument("output")
    ap.add_argument("--webcam", action="store_true")
    ap.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    ap.add_argument("--procs", type=int, default=0)
    a = ap.parse_args()
    photo, out_json = os.path.abspath(a.photo), os.path.abspath(a.output)
    gpu = usable_gpu() if a.device in ("auto", "cuda") else None
    dev = "cuda" if gpu else "cpu"
    procs = a.procs or (12 if gpu else max(2, min(8, (os.cpu_count() or 4) // 2)))
    os.environ["KIT_DET_DEVICE"] = "0" if gpu else "cpu"
    if gpu:
        os.environ["OCR_ALGO"] = "HEURISTIC"
    sys.argv = ["aipc_main.py", "identify"] + FINAL.split() + [
        "--det", MODEL, "--refine-device", dev, "--proc-device", dev,
        "--ocr", dev, "--procs", str(procs), "--tag", "identify"]
    sys.path.insert(0, TASKS)
    import cv2
    import aipc_tasks as T
    T.WEBCAM_FRAME = a.webcam
    t0 = time.perf_counter()
    frame = cv2.imread(photo)
    if frame is None:
        sys.exit(f"cannot read photo: {photo}")
    groups = T.boxes(frame)
    t_det = time.perf_counter() - t0
    req0 = T.parse_request("angiolite 3 x 20")        # neutral request, as the AI PC's Drive discovery uses
    T._CACHE.clear()
    found = list(T.POOL.map(lambda i: T.discover_all(frame, groups[i], i, req0), range(len(groups))))
    t_all = time.perf_counter() - t0
    out = []
    for i, (g, f) in enumerate(zip(groups, found)):
        two = [x for x in f["two_sources"] if x[0]]
        ids = [x for x in f["identities"] if x[0]]
        best = (two or ids or [None])[0]
        size = None
        if best and best[1] is not None and best[2] is not None:
            size = f"{best[1]:g} x {best[2]:g}"
        out.append({"cls": best[0] if best else "box", "size": size, "verified": bool(two), "score": round(float(g.box.conf), 4),
                    "bbox": bbox(g.box.poly), "obb": corners(g.box.poly), "box": i,
                    "read": [f"{x[0]} {x[1]:g} x {x[2]:g}" if x[1] is not None and x[2] is not None else str(x[0]) for x in ids]})
    with open(out_json, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=1)
    n_ver = sum(1 for d in out if d["verified"])
    print(f"{len(out)} boxes, {n_ver} verified (two sources), {sum(1 for d in out if d['cls'] != 'box') - n_ver} read with one "
          f"source, detect {t_det:.2f} s, all read {t_all:.1f} s on {gpu or 'cpu'} -> {out_json}")
    for pool in (T.PPOOL, T.SKIMPOOL, T.CROPPOOL):
        if pool:
            pool.shutdown()


if __name__ == "__main__":
    main()
