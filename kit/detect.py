"""Box detector of the Mackay medicine-box vision system: one image in, one JSON file out.

    python detect.py image.png result.json
    python detect.py image.png result.json --draw preview.png      # also write the image with the boxes drawn

result.json is a list, one entry per detection, boxes in pixels of the INPUT image (origin top left):

    [{"cls": "box", "score": 0.93, "bbox": [x1, y1, x2, y2]}, ...]

cls    "box" (a whole medicine box), "size_label" (the printed size sticker / print on it) or "expiry_label" (the printed
       expiry date). These are the three classes the model was trained on. The detector does NOT say which product a box is
       (angiolite, Chroma, ...): that is read from the printed text by the OCR step of the full pipeline.
bbox   the axis-aligned rectangle around the detection, x1 < x2, y1 < y2. The model finds ROTATED boxes; with --obb each
       entry also gets "obb": [[x, y] x 4], the four corners of the rotated rectangle (more exact for tilted boxes).

The timing is printed to the terminal, not written to the JSON, so the JSON stays a plain list.
"""
import argparse
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
# Confidence thresholds of the production configuration (box 0.35, size_label 0.45); expiry_label was never used in
# production, 0.35 here.
CONF = {"box": 0.35, "size_label": 0.45, "expiry_label": 0.35}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("image", help="input image (png, jpg, ...)")
    ap.add_argument("output", help="output JSON file")
    ap.add_argument("--weights", default=os.path.join(os.path.dirname(HERE), "models", "box_y26_maxB.pt"))
    ap.add_argument("--imgsz", type=int, default=1280, help="model input size in px (default 1280)")
    ap.add_argument("--device", default="auto", help="auto (GPU if there is one, else cpu), cpu, or 0 / cuda:0")
    ap.add_argument("--obb", action="store_true", help="add the four corners of the rotated box to each entry")
    ap.add_argument("--draw", metavar="PNG", help="also write the image with the detections drawn on it")
    a = ap.parse_args()

    import cv2
    import numpy as np
    import torch
    from ultralytics import YOLO

    img = cv2.imread(a.image)
    if img is None:
        sys.exit(f"cannot read image: {a.image}")
    if not os.path.isfile(a.weights):
        sys.exit(f"model file not found: {a.weights}")
    device = ("0" if torch.cuda.is_available() else "cpu") if a.device == "auto" else a.device

    t0 = time.perf_counter()
    model = YOLO(a.weights, task="obb")
    t_load = time.perf_counter() - t0
    model.predict(np.zeros((64, 64, 3), np.uint8), imgsz=a.imgsz, device=device, verbose=False)   # warm-up, not timed
    t0 = time.perf_counter()
    r = model.predict(img, imgsz=a.imgsz, conf=min(CONF.values()), iou=0.5, device=device, verbose=False)[0]
    t_det = time.perf_counter() - t0

    out = []
    if getattr(r, "obb", None) is not None and len(r.obb):
        polys = r.obb.xyxyxyxy.cpu().numpy()          # (n, 4, 2) corners in input-image px
        cls = r.obb.cls.cpu().numpy().astype(int)
        conf = r.obb.conf.cpu().numpy()
        for p, c, s in zip(polys, cls, conf):
            name = r.names[int(c)]
            if float(s) < CONF.get(name, 0.35):
                continue
            x1, y1 = p.min(axis=0)
            x2, y2 = p.max(axis=0)
            d = {"cls": name, "score": round(float(s), 4),
                 "bbox": [round(float(x1), 1), round(float(y1), 1), round(float(x2), 1), round(float(y2), 1)]}
            if a.obb:
                d["obb"] = [[round(float(x), 1), round(float(y), 1)] for x, y in p]
            out.append(d)
    out.sort(key=lambda d: -d["score"])

    with open(a.output, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)
    if a.draw:
        colors = {"box": (0, 200, 0), "size_label": (255, 160, 0), "expiry_label": (0, 120, 255)}
        for d in out:
            x1, y1, x2, y2 = (int(round(v)) for v in d["bbox"])
            cv2.rectangle(img, (x1, y1), (x2, y2), colors.get(d["cls"], (255, 255, 255)), 2)
            cv2.putText(img, f'{d["cls"]} {d["score"]:.2f}', (x1, max(14, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                        colors.get(d["cls"], (255, 255, 255)), 1, cv2.LINE_AA)
        cv2.imwrite(a.draw, img)
    n = {k: sum(1 for d in out if d["cls"] == k) for k in CONF}
    print(f"{len(out)} detections {n} on {img.shape[1]}x{img.shape[0]} px -> {a.output}")
    print(f"device {device} | detection {t_det * 1000:.0f} ms | model load {t_load:.1f} s (once)")


if __name__ == "__main__":
    main()
