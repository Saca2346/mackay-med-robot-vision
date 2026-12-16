"""
Two-model detection cascade: the SMALL (fast) model runs every frame as usual through
BoxDetector.detect() in scripts/test_webcam_box.py; the LARGE model (more precise, larger imgsz)
is called again through this module ONLY on the boxes that are candidates (being picked, matching
the requested brand / product, or very similar to the box searched for in the inventory)
-- so the average cost stays low but the precision goes up exactly when it is needed.

Used when the config has model.cascade.enabled = true (see config/box_pipeline_config*.yaml).
"""
from __future__ import annotations

import numpy as np

from src.box_detector import BoxDetector, BoxGroup, group_labels
from src.box_geometry import aabb
from src.box_verifier import CANDIDATE


def candidate_indices(groups: list[BoxGroup], ids, tracker, session, need: int, hint_min: float) -> list[int]:
    """Indices of `groups` worth detecting again with the large model: the box being picked, CANDIDATE boxes
    (brand / product match the request, size not certain yet), or boxes that look very much like the box searched
    for in the inventory (high hint). The same definition as the "hot" boxes of the OCR scheduling in
    test_webcam_box.py, so that the large model and the OCR focus on the same boxes."""
    out = []
    for i, tid in enumerate(ids):
        if tid < 0:
            continue
        st = tracker.state(tid)
        pick = session is not None and tid == session.pick
        if pick or st.stable(need) == CANDIDATE or st.hint >= hint_min:
            out.append(i)
    return out


def _crop_region(frame: np.ndarray, poly, pad_frac: float):
    """Axis-aligned area around the polygon, plus pad_frac context, clipped to the frame.
    -> (crop, x_offset, y_offset) so detections in the crop can be shifted back to full-frame coordinates."""
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = aabb(poly)
    pw, ph = (x2 - x1) * pad_frac, (y2 - y1) * pad_frac
    x1, y1 = max(0, int(x1 - pw)), max(0, int(y1 - ph))
    x2, y2 = min(w, int(x2 + pw)), min(h, int(y2 + ph))
    return frame[y1:y2, x1:x2], x1, y1


def refine_group(frame: np.ndarray, group: BoxGroup, det_big: BoxDetector, pad_frac: float) -> BoxGroup:
    """Detect ONE candidate box again with the large model, in a crop around the small model's position, and
    return the updated group (or `group` unchanged when nothing matches)."""
    crop, x0, y0 = _crop_region(frame, group.box.poly, pad_frac)
    if crop.size == 0:
        return group
    dets, _ = det_big.detect(crop)
    for d in dets:
        d.poly = d.poly + np.array([x0, y0], dtype=np.float32)   # koordinat crop -> koordinat frame penuh

    # TODO(human): match the "box" detection in `dets` that is THIS box (not a neighbouring box that entered the
    # crop because of the `pad_frac` padding), then pair its size_label (group_labels(dets) is already imported
    # and can be used directly on this crop's `dets` list).
    #
    # Decisions to make, each with its consequences:
    #   1. Match threshold: two OBB polygons are rarely pixel-identical (the large model sees the corners
    #      slightly differently from the small model). poly_iou / poly_iom in src/box_geometry.py can be used --
    #      an IoU too strict can reject a detection that is actually right; too loose can take a NEIGHBOURING
    #      box that happens to be in the crop.
    #   2. No matching "box" detection at all (the large model does not see it in this crop, e.g. because the
    #      crop is too narrow or the box just moved): return the ORIGINAL `group` (the small model's result)
    #      -- a box already being tracked must never disappear because of a refinement attempt.
    #   3. More than one matching candidate (two "box" detections in the crop with similar IoU to group.box.poly):
    #      which criterion picks one -- highest confidence, highest IoU, or something else?
    #
    # Return a new BoxGroup: BoxGroup(box=<chosen box Det>, labels=<its paired size_labels>).

    return group


def refine_candidates(frame, groups: list[BoxGroup], ids, tracker, det_big: BoxDetector, session,
                      need: int, hint_min: float, pad_frac: float = 0.25) -> list[BoxGroup]:
    """Run refine_group ONLY on the candidate boxes (candidate_indices); other boxes are used as the small
    model gave them. Called from process() in scripts/test_webcam_box.py after tracker.update()."""
    out = list(groups)
    for i in candidate_indices(groups, ids, tracker, session, need, hint_min):
        out[i] = refine_group(frame, groups[i], det_big, pad_frac)
    return out
