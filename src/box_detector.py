"""
Box + size_label detection with our own trained YOLO model.

Why through Ultralytics (not a hand-written ONNX decoder): our model is OBB (rotated boxes, 4 points), and the
OBB ONNX output format differs between YOLO versions (YOLO11 vs YOLO26). Ultralytics reads .onnx as well as .pt
files and returns the results in the same format, so this code does not change when the model is replaced. It also
runs on the CPU (onnxruntime), e.g. on a laptop without a GPU.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

from src.box_geometry import center, frac_inside, point_in_poly, poly_area, to_poly


@dataclass
class Det:
    cls: str            # "box" or "size_label"
    conf: float         # confidence model, 0..1
    poly: np.ndarray    # (4, 2) corner points in pixels


@dataclass
class BoxGroup:
    box: Det
    labels: list[Det] = field(default_factory=list)   # size_labels of this box (may be >1, e.g. Terumo)


class BoxDetector:
    def __init__(self, weights: str, task: str = "obb", imgsz: int = 640, device: str = "cpu",
                 conf: dict | None = None, iou: float = 0.5, class_alias: dict | None = None,
                 fixed_input: bool = False):
        from ultralytics import YOLO

        # imgsz may be [height, width] for a fixed-size exported model (e.g. OpenVINO 736x1280 for a 16:9 webcam).
        # A .pt model has no fixed size and cannot use the device "intel:..." (that is OpenVINO only).
        # fixed_input (config model.fixed_input): a .pt model keeps [h, w] and gets the full letterbox of that size,
        # exactly like the fixed-size OpenVINO export (used to compare .pt models on a server GPU with the laptop:
        # 17-10, v4 found 20 boxes as OpenVINO 544x960, 20 as .pt fixed 544x960, 19 as .pt 544x960 with minimal
        # padding, 17 as .pt 960 square). Off by default: a square imgsz is what photos (portrait) need.
        self.rect = True
        if str(weights).endswith(".pt"):
            if isinstance(imgsz, (list, tuple)) and fixed_input:
                self.rect = False
            elif isinstance(imgsz, (list, tuple)):
                imgsz = max(imgsz)
            if str(device).startswith("intel"):
                print(f"[detector] {device} hanya untuk model OpenVINO -> model .pt dijalankan di cpu")
                device = "cpu"
        self.model = YOLO(str(weights), task=task)
        self.imgsz = imgsz
        self.device = device
        self.conf = {"box": 0.35, "size_label": 0.25, **(conf or {})}
        self.iou = iou
        # class name in the model -> standard name ("box" / "size_label"); upper / lower case ignored
        alias = class_alias or {"box": "box", "size_label": "size_label"}
        self.alias = {str(v).lower(): k for k, v in alias.items()}
        # warm-up: the first call is always slow (loading / compiling the model), keep it out of the FPS
        h, w = imgsz if isinstance(imgsz, (list, tuple)) else (imgsz, imgsz)
        self.model.predict(np.zeros((h, w, 3), dtype=np.uint8), imgsz=imgsz, device=device, rect=self.rect,
                           verbose=False)

    def _std_name(self, name: str) -> str | None:
        return self.alias.get(str(name).lower())

    def detect(self, frame: np.ndarray) -> tuple[list[Det], float]:
        """One frame -> list of detections + inference time (ms)."""
        t0 = time.perf_counter()
        r = self.model.predict(frame, imgsz=self.imgsz, conf=min(self.conf.values()), iou=self.iou,
                               device=self.device, rect=self.rect, verbose=False)[0]
        ms = (time.perf_counter() - t0) * 1000.0
        names = r.names
        dets: list[Det] = []
        if getattr(r, "obb", None) is not None and len(r.obb):
            polys = r.obb.xyxyxyxy.cpu().numpy()
            cls = r.obb.cls.cpu().numpy().astype(int)
            confs = r.obb.conf.cpu().numpy()
        elif getattr(r, "boxes", None) is not None and len(r.boxes):
            xyxy = r.boxes.xyxy.cpu().numpy()
            polys = np.stack([xyxy[:, [0, 1]], xyxy[:, [2, 1]], xyxy[:, [2, 3]], xyxy[:, [0, 3]]], axis=1)
            cls = r.boxes.cls.cpu().numpy().astype(int)
            confs = r.boxes.conf.cpu().numpy()
        else:
            return dets, ms
        for p, c, s in zip(polys, cls, confs):
            name = self._std_name(names.get(int(c), str(c)) if isinstance(names, dict) else names[int(c)])
            if name is None or float(s) < self.conf.get(name, 0.25):
                continue
            dets.append(Det(cls=name, conf=float(s), poly=to_poly(p)))
        return dets, ms


def group_labels(dets: list[Det], min_overlap: float = 0.5) -> tuple[list[BoxGroup], list[Det]]:
    """
    Pair every size_label with its parent box.
      1. The size_label's centre lies INSIDE the box polygon -> that box is the parent
         (when more than one box contains it, take the smallest box = the most specific).
      2. When no box contains it: the box holding the LARGEST part of the size_label's area, if >= min_overlap.
      3. Otherwise -> an orphan size_label, not used.
    A size_label outside every box is NOT paired with the nearest box: on the shelf it is almost always the label
    of the NEXT box, whose own box was not detected (measured on w300 recordings), and its text would be read as
    the wrong box.
    """
    boxes = [d for d in dets if d.cls == "box"]
    groups = [BoxGroup(box=b) for b in boxes]
    orphans: list[Det] = []
    for lab in (d for d in dets if d.cls == "size_label"):
        c = center(lab.poly)
        inside = [g for g in groups if point_in_poly(c, g.box.poly)]
        if inside:
            min(inside, key=lambda g: poly_area(g.box.poly)).labels.append(lab)
            continue
        best, best_f = None, 0.0
        for g in groups:
            f = frac_inside(lab.poly, g.box.poly)
            if f > best_f:
                best, best_f = g, f
        (best.labels if best is not None and best_f >= min_overlap else orphans).append(lab)
    return groups, orphans
