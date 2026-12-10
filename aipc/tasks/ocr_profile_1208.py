"""8 Dec 2026: where one OCR call spends its time ON THE AI PC GPU, and what a recogniser-only read (PR #3 fast_lines:
lines cut by projection profiles, no text-detection model) would save and change. Measurement only, nothing decided.

Inputs are the reader's real OCR inputs (aipc_tasks.ocr_inputs of the first outline of every box: size labels in 3
orientations + spine tiles) on the Task 1 / Task 2 Drive photos and one Task 3 shelf still. Engine = the production
one (ocr_worker.init: PP-OCRv6 small, CUDA, cls on CPU). OCR_VARIANT picks another engine (ocr_worker variants).

  OCR_ALGO=HEURISTIC PYTHONPATH=../pylib ~/trse_venv/bin/python ocr_profile_1208.py [OUT_JSON]
"""
import json
import os
import statistics as S
import sys
import time

import numpy as np

FLAGS = "--imgsz 544x960 --workers 8 --procs 0 --ocr cpu --variants 1 --views B:1280:0+B:544x960:0 --tag ocrprof".split()


def _runs(profile, min_val, max_gap):
    out, start, gap = [], None, 0
    for i, v in enumerate(profile > min_val):
        if v:
            start = i if start is None else start
            gap = 0
        elif start is not None:
            gap += 1
            if gap > max_gap:
                out.append((start, i - gap + 1))
                start, gap = None, 0
    if start is not None:
        out.append((start, len(profile) - gap))
    return out


def cut_lines(img, max_lines=12):
    """PR #3 src/box_ocr.cut_lines, unchanged."""
    import cv2
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    h, w = gray.shape
    _, b = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    fg = b == 0 if (b == 0).mean() < 0.5 else b == 255
    fg[:, :max(1, w // 100)] = False
    fg[:, -max(1, w // 100):] = False
    fg[:max(1, h // 50)] = False
    fg[-max(1, h // 50):] = False
    fg[fg.mean(axis=1) > 0.6, :] = False
    fg[:, fg.mean(axis=0) > 0.6] = False
    lines = []
    for x0, x1 in _runs(fg.sum(axis=0), 0, max(3, int(0.04 * w))):
        col = fg[:, x0:x1]
        for y0, y1 in _runs(col.sum(axis=1), max(1, 0.01 * (x1 - x0)), max(1, int(0.01 * h))):
            if y1 - y0 < max(5, 0.04 * h):
                continue
            xs = np.where(col[y0:y1].any(axis=0))[0]
            if xs.size == 0:
                continue
            pad = max(2, (y1 - y0) // 6)
            ya, yb = max(0, y0 - pad), min(h, y1 + pad)
            xa, xb = max(0, x0 + xs[0] - pad), min(w, x0 + xs[-1] + 1 + pad)
            lines.append(img[ya:yb, xa:xb])
    return lines[:max_lines]


def norm(t):
    return "".join(ch for ch in t.upper() if ch.isalnum())


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    out_json = os.path.join(here, sys.argv[1] if len(sys.argv) > 1 else "out/ocr_profile_1208.json")   # aipc_tasks cds
    sys.argv = ["aipc_main.py", "prof"] + FLAGS
    import cv2
    import aipc_tasks as T
    import ocr_worker
    from rapidocr.ch_ppocr_rec import TextRecInput
    ocr_worker.init(T.C, "cuda", 2, True)
    eng = ocr_worker._R._engine
    photos = [T.SETS["t1_drive"][0], T.SETS["t2_drive"][0], {r["id"]: r for r in T.task3_requests()}["K10"]["photo"]]
    items = []                                     # (kind, image)
    for p in photos:
        frame = cv2.imread(p)
        T.WEBCAM_FRAME = p.endswith(".png")
        for g in T.boxes(frame):
            c = T.prepare_crops(frame, g, T.cfg)
            sl = c[0]
            for im in T.ocr_inputs(c):
                kind = "label" if any(im.shape == s.shape or im.shape[:2] == s.shape[1::-1][:2] for s in sl) else "spine"
                items.append((kind, im))
    for _ in range(3):
        eng(items[0][1])                           # warm-up
    rows = []
    for kind, im in items:
        t = time.perf_counter()
        o = eng(im, use_cls=True)
        full_ms = (time.perf_counter() - t) * 1000
        el = list(getattr(o, "elapse_list", None) or [0, 0, 0])
        full_txt = [norm(x) for x in (o.txts or ())]
        fast_ms, fast_txt, n_lines = None, None, 0
        if kind == "label" and min(im.shape[:2]) >= 40:
            t = time.perf_counter()
            img0 = cv2.rotate(im, cv2.ROTATE_90_COUNTERCLOCKWISE) if im.shape[0] > 1.5 * im.shape[1] else im
            lines = cut_lines(img0)
            n_lines = len(lines)
            r = eng.text_rec(TextRecInput(img=lines)) if lines else None
            fast_ms = (time.perf_counter() - t) * 1000
            fast_txt = [norm(x) for x, s in zip(r.txts, r.scores) if str(x).strip()] if r else []
        rows.append({"kind": kind, "shape": list(im.shape[:2]), "full_ms": round(full_ms, 2),
                     "det_ms": round(el[0] * 1000, 2) if el[0] else None, "cls_ms": round((el[1] or 0) * 1000, 2),
                     "rec_ms": round((el[2] or 0) * 1000, 2), "full_txt": full_txt, "fast_ms": fast_ms and round(fast_ms, 2),
                     "fast_txt": fast_txt, "lines": n_lines})
    summ = {}
    for kind in ("label", "spine"):
        rs = [r for r in rows if r["kind"] == kind]
        if not rs:
            continue
        tot = sum(r["full_ms"] for r in rs)
        det = sum(r["det_ms"] or 0 for r in rs)
        summ[kind] = {"calls": len(rs), "full_ms_median": round(S.median(r["full_ms"] for r in rs), 2),
                      "det_share": round(det / tot, 3) if tot else None,
                      "cls_share": round(sum(r["cls_ms"] for r in rs) / tot, 3) if tot else None,
                      "rec_share": round(sum(r["rec_ms"] for r in rs) / tot, 3) if tot else None}
        f = [r for r in rs if r["fast_ms"] is not None]
        if f:
            same = sum(1 for r in f if "".join(r["fast_txt"]) == "".join(r["full_txt"]))
            sub = sum(1 for r in f if set(r["full_txt"]) <= set(r["fast_txt"]) and r["full_txt"])
            summ[kind].update({"fast_eligible": len(f), "fast_ms_median": round(S.median(r["fast_ms"] for r in f), 2),
                               "full_ms_median_eligible": round(S.median(r["full_ms"] for r in f), 2),
                               "fast_same_text": same, "fast_contains_all_full_tokens": sub})
    json.dump({"summary": summ, "rows": rows}, open(out_json, "w"), indent=1)
    print(json.dumps(summ))


if __name__ == "__main__":
    main()
