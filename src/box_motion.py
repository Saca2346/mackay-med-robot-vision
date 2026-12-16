"""
Camera motion between frames (hand-held camera / camera on the robot arm): a 2x3 affine from the reference frame to
this frame, from optical flow of corner points on a small image (480 px wide, about 5-10 ms on the CPU).

Used for two things:
  - tracker: old box positions are shifted first before matching (box IDs do not change while the camera moves)
  - OCR: frames taken while the camera moves fast are motion-blurred -> not sent to the OCR

Safeguards (identical boxes side by side = a repeating pattern, the motion can "jump" by one box):
  - each point is tracked forward then backward; points that do not return to where they started are dropped
  - when the motion cannot be measured, the reference frame is NOT replaced: the next frame is measured from the last
    successful frame, so the chain of box positions is not broken. `fails` = how many frames in a row failed.
"""
from __future__ import annotations

import cv2
import numpy as np

FB_MAX_PX = 1.0          # maximum forward-backward error (px of the small image)
MIN_POINTS = 12
MIN_INLIERS = 10


class MotionEstimator:
    def __init__(self, width: int = 480):
        self.width = width
        self.prev = None
        self.fails = 0

    def reset(self) -> None:
        self.prev, self.fails = None, 0

    def update(self, frame: np.ndarray):
        """-> (2x3 affine from the reference frame to this frame in original-frame pixels, or None;
               median shift in original-frame pixels, inf when it could not be measured)."""
        s = self.width / frame.shape[1]
        g = cv2.cvtColor(cv2.resize(frame, None, fx=s, fy=s, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
        prev = self.prev
        if prev is None or prev.shape != g.shape:
            self.prev, self.fails = g, 0
            return None, 0.0                                   # first frame: nothing to compare with yet
        M, shift = self._estimate(prev, g)
        if M is None:
            self.fails += 1                                    # the reference stays the last successful frame
            return None, float("inf")
        self._undo = (prev, self.fails)
        self.prev, self.fails = g, 0
        M[:, 2] /= s                                           # translation in original-frame pixels
        return M, shift / s

    def reject(self) -> None:
        """The motion just measured turned out to be implausible (see consistent): treated as not measured, the
        reference goes back to the previous frame."""
        prev, fails = getattr(self, "_undo", (self.prev, self.fails))
        self.prev, self.fails = prev, fails + 1

    @staticmethod
    def _estimate(prev, g):
        pts = cv2.goodFeaturesToTrack(prev, maxCorners=300, qualityLevel=0.01, minDistance=8)
        if pts is None or len(pts) < MIN_POINTS:
            return None, 0.0
        lk = dict(winSize=(21, 21), maxLevel=3)
        nxt, st, _ = cv2.calcOpticalFlowPyrLK(prev, g, pts, None, **lk)
        back, st2, _ = cv2.calcOpticalFlowPyrLK(g, prev, nxt, None, **lk)
        fb = np.linalg.norm((pts - back).reshape(-1, 2), axis=1)
        ok = (st.ravel() == 1) & (st2.ravel() == 1) & (fb < FB_MAX_PX)
        a, b = pts[ok].reshape(-1, 2), nxt[ok].reshape(-1, 2)
        if len(a) < MIN_POINTS:
            return None, 0.0
        M, inl = cv2.estimateAffinePartial2D(a, b, method=cv2.RANSAC, ransacReprojThreshold=2.0)
        if M is None or inl is None or inl.sum() < MIN_INLIERS:
            return None, 0.0
        keep = inl.ravel() == 1
        return M.astype(np.float32).copy(), float(np.median(np.linalg.norm(b[keep] - a[keep], axis=1)))


def _centers_sides(polys):
    q = np.asarray([np.asarray(p, dtype=np.float32).reshape(-1, 2)[:4] for p in polys], dtype=np.float32)
    sides = np.linalg.norm(np.roll(q, -1, axis=1) - q, axis=2)            # (n, 4)
    return q.mean(axis=1), np.maximum(sides.min(axis=1), 1.0)


def consistent(prev_polys, polys, motion, tol: float = 0.35, min_boxes: int = 5) -> bool:
    """Does the measured camera motion agree with the detected boxes? Boxes seen in the previous frame are shifted
    by `motion`, then their detections are searched (centre within `tol` x box width). A hand moving in front of a
    STILL camera can make the optical flow wrong once (suspected from the 30 Sep test: many box numbers in doubt at
    once while a hand reached for a box). Wrong = with that motion far fewer boxes are found than without motion ->
    this frame counts as "motion not measured" (boxes are not matched to old numbers). "No motion" is NEVER used
    instead (boxes side by side can look matched shifted by one box)."""
    if motion is None or len(prev_polys) < min_boxes or len(polys) < min_boxes:
        return True
    pc, ps = _centers_sides(prev_polys)
    dc, ds = _centers_sides(polys)
    A = np.asarray(motion, dtype=np.float32)
    moved = pc @ A[:, :2].T + A[:, 2]
    if float(np.median(np.linalg.norm(moved - pc, axis=1) / ps)) < tol:
        return True                                                        # small motion: both are the same

    def fit(c):
        # the DETECTIONS that have an old box near them (boxes covered by a hand are not judged)
        d = np.linalg.norm(dc[:, None, :] - c[None, :, :], axis=2).min(axis=1)
        return float(np.mean(d <= tol * ds))

    f_move, f_still = fit(moved), fit(pc)
    return not (f_still >= 0.6 and f_move < 0.5 * f_still)
