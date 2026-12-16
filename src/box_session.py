"""
Selection flow for ONE request on the shelf (stage 2), on top of the tracker + per-box decisions (src/box_verifier.py).

  1 SHELF CHECK  the camera is pointed at the WHOLE shelf and held still; the OCR does not run yet.
                 0 boxes continuously for `empty_s` s             -> SHELF EMPTY (red), the search does not go on
                 boxes seen stably for `count_s` s                -> boxes on the shelf = median count -> SEARCHING
  2 SEARCHING    every box is read (size text + REF code + barcode) and decided per box:
                 a stable MATCH box is visible                     -> FOUND: thick green "PICK", locked to that box
                 ALL boxes VISIBLE NOW are certainly not the target (grey) and their number is >= the boxes on
                 the shelf                                         -> NOT FOUND (red)
                 (boxes off screen do not count: their position is only an estimate and can drift)
                 everything read, but some are doubtful (yellow) / have only one source (blue) / not every box
                 was seen                                          -> NEEDS CONFIRMATION: does NOT conclude "not found"
  3 FOUND        the locked box is watched. When it is gone from its place and its slot stays empty for `gone_s`
                 s -> TAKEN: the empty slot is verified, that box number is dropped (it cannot stick to another
                 box). "Empty" = the slot is fully visible, the camera is still, the other boxes are still detected,
                 NO detection in the slot, AND the slot image differs from the box image (a detector that briefly
                 misses the box does not count as taken) AND the slot image is still (a passing / covering hand does
                 not count).
                 the same request remains (qty / request_again) -> SEARCHING again WITHOUT that box
                 nothing remains                                   -> DONE
                 the newly empty slot is filled again within `recheck_s` s -> warning (box not taken after all?)
                 the box number is in doubt (a hand reaching / covering), another number sits still in its slot, or
                 its look changed -> RECHECK: still locked but must NOT be picked; a new read pointing exactly at the
                 requested box -> PICK CONFIRMED; a contradiction / not confirmed for `relock_s` s (while the box is
                 in the slot) -> PICK CANCELLED. A box pulled out stays watched until TAKEN.
A box with the same product / brand but another size is never a MATCH: decide_multi requires product AND diameter
AND length to be exactly equal from >= 2 independent sources, and one contradicting source = not the target / doubtful.
"""
from __future__ import annotations

import statistics
from collections import deque
from dataclasses import dataclass

import cv2
import numpy as np

from src.box_geometry import frac_inside, inside_fraction, poly_iou, to_poly
from src.box_verifier import (CANDIDATE, COMBINE_WINDOW, CONFIRM, EMPTY, EXPIRED, IGNORED, MATCH, READING,
                              _shift, combined_score, pick_fefo)

CEK_RAK, RAK_KOSONG, MENCARI = "CHECKING SHELF", "SHELF EMPTY", "SEARCHING"
DITEMUKAN, PERLU_KONFIRMASI, TIDAK_ADA, SELESAI = "FOUND", "NEEDS CONFIRMATION", "NOT FOUND", "DONE"
PHASE_COLOR = {CEK_RAK: "white", RAK_KOSONG: "red", MENCARI: "white", DITEMUKAN: "green",
               PERLU_KONFIRMASI: "yellow", TIDAK_ADA: "red", SELESAI: "green"}
DONE = (IGNORED, EXPIRED)             # certainly not picked
SAME_BOX_NCC = 0.5                    # slot image still this similar to the PICK box -> the box is still there
STILL_SLOT_NCC = 0.85                 # two consecutive slot images this similar = the slot content is still
PATCH = (32, 96)                      # (width, height) of the straightened slot image used for comparison
RECENT_OUT = 25                       # frames: a box that just left the screen can still be pointed to
STILL_MIN = 6                         # consecutive frames still relative to the shelf before it may become PICK
MAX_OVERLAP = 0.25                    # a box covering another box > 25 % = IN FRONT of the shelf (held), not on it
RELOCK_S = 10.0                       # a lock being rechecked: cancelled when not confirmed while the box is in its slot
RECHECK_MAX_S = 20.0                  # ... and at most this many seconds in total since the recheck started
HOLD_S = 15.0                         # a new / moved box on the shelf not read for this long -> taken is uncertain
LOOK_OFF_FRAMES = 5                   # consecutive still frames with a different slot look -> the box is rechecked


@dataclass
class Taken:
    track: int
    time: float
    slot: np.ndarray
    gtin: str = ""
    lot: str = ""
    expiry: object = None


def warp(poly, motion):
    p = np.asarray(poly, dtype=np.float32).reshape(-1, 2)
    if motion is None:
        return p
    A = np.asarray(motion, dtype=np.float32)
    return p @ A[:, :2].T + A[:, 2]


def slot_patch(frame, poly):
    """Slot image straightened to a fixed size, grey, normalised (mean 0, deviation 1). None when flat."""
    w, h = PATCH
    src = to_poly(poly).astype(np.float32)
    dst = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    g = cv2.warpPerspective(frame, cv2.getPerspectiveTransform(src, dst), (w, h))
    g = cv2.cvtColor(g, cv2.COLOR_BGR2GRAY).astype(np.float32)
    sd = float(g.std())
    return None if sd < 2.0 else (g - g.mean()) / sd


def cover(slot, poly) -> float:
    """Share of the SLOT area covered by other polygons, 0..1 (a neighbour leaning slightly into the gap < 0.6)."""
    a = cv2.convexHull(to_poly(slot)).reshape(-1, 2)
    b = cv2.convexHull(to_poly(poly)).reshape(-1, 2)
    area = float(abs(cv2.contourArea(a)))
    inter, _ = cv2.intersectConvexConvex(a, b)
    return float(max(inter, 0.0) / area) if area > 0 else 0.0


def shelf_shift(tracker, ids, skip=None):
    """Position correction from the other visible boxes (median of detection - estimate), so the slot follows the
    shelf and NOT the box being pulled out."""
    res = [r for t, r in getattr(tracker, "residual", {}).items() if t in ids and t != skip]
    return np.median(np.asarray(res), axis=0) if len(res) >= 3 else np.zeros(2, np.float32)


def moving_on_shelf(tracker, tid, poly, shelf) -> bool:
    """Is this box moving RELATIVE TO THE SHELF (pulled / held), not because of the camera? A new number (no position
    difference yet) counts as moving until it is shown to be still."""
    r = getattr(tracker, "residual", {}).get(tid)
    if r is None:
        return True
    q = to_poly(poly)
    sides = [float(np.linalg.norm(q[(k + 1) % 4] - q[k])) for k in range(4)]
    return float(np.hypot(*(np.asarray(r) - shelf))) > max(0.08 * max(sides), 0.3 * min(sides))


def on_shelf(tracker, ids, polys, tid) -> tuple[bool, str]:
    """Does this box stand ON THE SHELF (may become PICK)? A box held in a hand moves relative to the shelf and / or
    covers other boxes behind it (measured in a test video: a box already taken and then held in front of the shelf
    was briefly chosen again)."""
    t = tracker.tracks.get(tid, {})
    if t.get("still", 0) < STILL_MIN:
        return False, "moving / held in hand"
    p = polys[ids.index(tid)]
    for j, q in enumerate(polys):
        if ids[j] != tid and (frac_inside(q, p) > MAX_OVERLAP or frac_inside(p, q) > MAX_OVERLAP):
            return False, "covers another box (in front of the shelf?)"
    return True, ""


def ncc(a, b) -> float:
    return float((a * b).mean()) if a is not None and b is not None else 0.0


def _direction(poly, frame_size) -> str:
    w, h = frame_size
    cx, cy = to_poly(poly).mean(axis=0)
    dx = "kiri" if cx < 0 else "kanan" if cx > w else ""
    dy = "atas" if cy < 0 else "bawah" if cy > h else ""
    return " ".join(d for d in (dx, dy) if d)


def pick_status(st) -> tuple[str, str]:
    """The locked PICK box: "solid" (the last non-empty read is a MATCH -> may be picked), "tahan" (hold: the last
    non-empty read is weaker but does NOT contradict, e.g. the label covered by a hand -> wait, do not pick yet),
    or "batal" (cancel). Contradiction (not the target / expired / conflicting evidence), the box number in doubt,
    no MATCH in the last 2 non-empty reads, or 3 unread in a row -> cancel."""
    if st is None:
        return "batal", "box number lost"
    if st.stale:
        return "batal", "box number in doubt - reading again"
    if len(st.support) == len(st.history) and st.history:
        return _pick_status_evidence(st)
    h = list(st.history)
    info = [(d, k) for d, k in h if k != EMPTY]
    trailing = 0
    for _, k in reversed(h):
        if k != EMPTY:
            break
        trailing += 1
    for d, k in info[-2:]:
        if d in (IGNORED, EXPIRED) or (d == CONFIRM and k != EMPTY):
            return "batal", f"verification changed: {d}"
    if trailing >= 3:
        return "batal", "unreadable several times in a row"
    combined = st.combined_match(2)                 # combined evidence of several reads (TrackState.combined_match)
    if not (combined or any(d == MATCH for d, _ in info[-2:])):
        return "batal", "readings no longer match"
    if trailing:
        return "tahan", "last reading empty - label covered / slot empty?"
    solid = info and (info[-1][0] == MATCH or (combined and info[-1][0] == CANDIDATE))
    return ("solid", "") if solid else ("tahan", "last reading incomplete")


def _pick_status_evidence(st) -> tuple[str, str]:
    """A STABLE PICK lock (per-source evidence of every read available, see TrackState.support). A box already
    verified with >= 2 sources stays locked as long as nothing contradicts it: a partial read ("angiolite" only, REF
    only) or an empty one is NOT a contradiction and no longer cancels the lock (before: green-yellow blinking).
    One contradicting read (e.g. "2.5 29" read as "125129") -> hold (yellow, do NOT pick) and read again; back to
    solid when afterwards >= 2 reads agree with a combined score >= 2. Two contradicting reads in the window of the
    latest reads, expired, number in doubt, or 3 unread -> cancel."""
    rows = [(d, k, s) for (d, k), s in zip(st.history, st.support) if k != EMPTY]
    trailing = 0
    for _, k in reversed(st.history):
        if k != EMPTY:
            break
        trailing += 1
    if any(d == EXPIRED for d, _, _ in rows):
        return "batal", "expired"
    if trailing >= 3:
        return "batal", "unreadable several times in a row"
    last = rows[-COMBINE_WINDOW:]
    bad = [i for i, (d, _, (_, c)) in enumerate(last) if c or d in (IGNORED, EXPIRED)]
    if len(bad) >= 2:
        return "batal", f"{len(bad)} contradicting readings"
    if len(bad) == 1:
        agree = [a for d, _, (a, c) in last[bad[0] + 1:] if a and not c]
        if len(agree) >= 2 and combined_score(frozenset().union(*agree))[0] >= 2:
            return "solid", ""                            # a single contradiction is outweighed by the reads after it
        return "tahan", "one contradicting reading - reading again"
    if trailing >= 2:
        return "tahan", "last reading empty - label covered / slot empty?"
    if not any(a for _, _, (a, _) in last) and not any(d == MATCH for d, _, _ in last):
        return "tahan", "label not read again yet"
    return "solid", ""


def relock_status(rows) -> tuple[str, str]:
    """A PICK lock being RECHECKED: the box number was in doubt (a hand reaching / covering the box, the box bumped),
    its slot is now held by another number, or the look of the box in the slot changed. Only NEW reads are used:
    `rows` = [(decision, (atoms, contradiction) or None)], empty reads already dropped.
    The box in that slot was already verified with >= 2 sources; the only doubt is "still the same box?". So it is
    enough that new reads point EXACTLY at the requested product + size (complete text, REF, barcode or GTIN;
    fragments of several reads may be combined) without contradiction -> solid. A sibling box (e.g. angiolite 4 x 19
    next to it) always contradicts through its size, and a read of "angiolite" alone is never enough. One
    contradiction -> the following reads must score >= 2; two contradictions / expired -> cancel; otherwise -> check
    (wait, do NOT pick)."""
    if any(d == EXPIRED for d, _ in rows):
        return "batal", "expired"
    bad = [i for i, (d, s) in enumerate(rows) if d == IGNORED or (s[1] if s is not None else d == CONFIRM)]
    if len(bad) >= 2:
        return "batal", f"{len(bad)} recheck readings contradict"
    after = rows[bad[0] + 1:] if bad else rows
    if any(d == MATCH for d, _ in after):
        return "solid", ""
    parts = [s[0] for _, s in after if s is not None and s[0]]
    if parts:
        score, gtins = combined_score(frozenset().union(*parts))
        if score >= (2 if bad else 1) and len(gtins) <= 1:
            return "solid", ""
    return "cek", "one recheck reading contradicts - reading again" if bad else "waiting for a complete recheck reading"


class SelectionSession:
    def __init__(self, req, need: int = 2, qty: int = 1, cfg: dict | None = None, expected: int = 0):
        c = cfg or {}
        self.req, self.need, self.remaining = req, need, qty
        self.count_s = float(c.get("count_s", 1.5))
        self.empty_s = float(c.get("empty_s", 2.0))
        self.gone_s = float(c.get("gone_s", 2.0))
        self.recheck_s = float(c.get("recheck_s", 5.0))
        self.relock_s = float(c.get("relock_s", RELOCK_S))
        self.recheck_max_s = float(c.get("recheck_max_s", RECHECK_MAX_S))
        self.hold_s = float(c.get("hold_s", HOLD_S))
        self.expected = int(expected or c.get("expected_count", 0) or 0)
        self.phase = CEK_RAK
        self.samples: deque = deque()          # (time, number of boxes visible) on still frames
        self.zero_since = None
        self._ready = 0
        self.shelf_n = 0                       # number of boxes on the shelf before any was taken
        self.pick = None                       # number of the PICK box (locked)
        self.slot = None                       # polygon of the PICK box's place, shifted with the camera motion
        self.box_patch = None                  # image of the PICK box when last seen (camera still)
        self.prev_patch = None                 # slot image of the previous frame (is the slot content still?)
        self.gone_since = self.occupied_since = None
        self.pulling = False                   # the PICK box has been seen pulled out of its slot
        self.solid = False                     # the PICK box is fully verified now (the robot may pick it)
        self.pick_epoch = 0                    # TrackState epoch of the PICK box when locked (changed = number in doubt)
        self.recheck_since = None              # the lock is being rechecked since (only the time the box is in its slot)
        self.recheck_t0 = None                 # ... started when, NEVER moved (total limit recheck_max_s)
        self.hold_since = None                 # box not in its slot, waiting for a new box on the shelf to be read (moved?)
        self.recheck_from = None               # None: all reads of that box are new; a number: only reads from this one on
        self.look_off = 0                      # consecutive still frames where the slot looks different from its box
        self.adopted = None                    # (number, TrackState, motion?) the original PICK box when its slot was taken over
                                               #   by another number
        self.neigh: dict = {}                  # centres of the other boxes when PICK was locked (follow the camera)
        self._shelf = np.zeros(2, np.float32)
        self.taken: list[Taken] = []
        self.watch = None                      # (slot, time taken, number, box image) a slot still being watched
        self._warned = None
        self.events: list[tuple] = []          # (time, event, number, reason, TrackState|None)
        self.message, self.detail, self.warning = "CHECKING SHELF", "", ""
        self.stats: dict = {}

    # ------------------------------------------------------------------ outside
    @property
    def ocr_allowed(self) -> bool:
        return self.phase not in (CEK_RAK, RAK_KOSONG)

    def start_searching(self) -> None:
        """Target lock (src/box_lock.py): search from the first frame instead of counting the shelf first. The count
        goes on in the background (_count) and is reported once; it is only needed to say NOT FOUND, which a locked
        search never concludes (the full search takes over first)."""
        if self.phase == CEK_RAK:
            self.phase = MENCARI
            self.message = f"SEARCHING {self.req}"

    @property
    def color(self) -> str:
        return PHASE_COLOR[self.phase]

    def request_again(self, n: int = 1, now: float = 0.0) -> None:
        """The same request once more. The current PICK box must be verified as taken first."""
        self.remaining += n
        self._event(now, "REQUEST AGAIN", None, f"{self.remaining} left")
        if self.phase in (SELESAI, TIDAK_ADA, PERLU_KONFIRMASI):
            self.phase = MENCARI

    def lost(self, now: float) -> None:
        """The camera position was lost too long (every box number forgotten): the PICK slot cannot be followed any more."""
        if self.phase == DITEMUKAN:
            self._event(now, "PICK CANCELLED", self.pick, "camera position lost - checking again")
            self._unlock()
        self.watch = None

    def drain_events(self) -> list[tuple]:
        ev, self.events = self.events, []
        return ev

    # ------------------------------------------------------------------ per frame
    def update(self, now: float, ids: list[int], polys: list, tracker, frame_size, motion=None,
               still: bool = True, frame=None) -> None:
        """ids/polys = boxes detected in this frame (already through tracker.update with the same `motion`)."""
        self.warning = ""
        fix = self._shelf = shelf_shift(tracker, ids, skip=self.pick)
        if self.slot is not None:
            self.slot = warp(self.slot, motion) + fix
        if self.watch is not None:
            self.watch = (warp(self.watch[0], motion) + fix, *self.watch[1:])
        if self.neigh:
            self.neigh = {t: warp(q, motion) + fix for t, q in self.neigh.items()}
        self._count(now, len(ids), still,
                    sum(1 for t, p in zip(ids, polys) if not moving_on_shelf(tracker, t, p, fix)))
        if self.phase in (CEK_RAK, RAK_KOSONG):
            self._check_shelf(now)
        if self.phase == DITEMUKAN:
            self._follow_pick(now, ids, polys, tracker, frame_size, still, frame)
            if any(t not in tracker.tracks for t in ids):
                # TAKEN dropped a box number that is still in view this frame (live test 10-10: the final check
                # declared TAKEN while a neighbour held that number -> KeyError when searching on in the same frame)
                keep = [i for i, t in enumerate(ids) if t in tracker.tracks]
                ids, polys = [ids[i] for i in keep], [polys[i] for i in keep]
        if self.phase in (MENCARI, PERLU_KONFIRMASI, TIDAK_ADA):
            self._search(now, ids, polys, tracker, frame_size, still, frame)
        self._check_watch(now, polys, frame_size, frame)
        if self.phase == SELESAI:
            self.message = f"DONE: {len(self.taken)} x {self.req} taken, empty slot verified"
            self.detail = "type the next request in the terminal and press Enter (or press r for the same item again)"

    # ------------------------------------------------------------------ 1 shelf check + count
    def _count(self, now, n, still, n_rest=None):
        """n = boxes detected; n_rest = those among them still relative to the shelf (to raise the box count)."""
        if n > 0:
            self.zero_since = None
        elif still and self.zero_since is None:
            self.zero_since = now
        if still:
            self.samples.append((now, n, n if n_rest is None else n_rest))
        while self.samples and self.samples[0][0] < now - max(self.count_s, self.empty_s) - 1.0:
            self.samples.popleft()
        win = [(t, k, r) for t, k, r in self.samples if t >= now - self.count_s]
        ready = len(win) >= 5 and now - win[0][0] >= 0.8 * self.count_s and min(k for _, k, _ in win) > 0
        self._ready = int(statistics.median(k for _, k, _ in win)) if ready else 0
        self.stats["visible"] = n
        if self._ready and self.phase not in (CEK_RAK, RAK_KOSONG):
            # the shelf looks more complete than when it was counted -> the box count is raised (stricter). Only boxes
            # STILL on the shelf: a box being held / pulled does not add to the count (test 30 Sep: 20 boxes on the
            # shelf recorded as 22 -> in the end "only 19 of 22 seen")
            rest = int(statistics.median(r for _, _, r in win))
            first = self.shelf_n == 0
            self.shelf_n = max(self.shelf_n, rest + len(self.taken))
            if first and self.shelf_n:                     # counted while already searching (start_searching)
                self._event(now, "BOX COUNT", None, f"{self.shelf_n} boxes on the shelf")

    def _check_shelf(self, now):
        if self._ready:
            self.shelf_n = max(self.shelf_n, self._ready)
            self._event(now, "BOX COUNT", None, f"{self.shelf_n} boxes on the shelf")
            self.phase = MENCARI
            return
        if self.zero_since is not None and now - self.zero_since >= self.empty_s:
            if self.phase != RAK_KOSONG:
                self._event(now, RAK_KOSONG, None, "no boxes on the shelf")
            self.phase = RAK_KOSONG
            self.message = "SHELF EMPTY: no boxes - search stopped"
            self.detail = "point the camera at a shelf with boxes and hold still"
            return
        self.message = f"CHECKING SHELF: counting boxes ({self.stats.get('visible', 0)} visible)"
        self.detail = "point the camera at the WHOLE shelf and hold still for 2 s"

    # ------------------------------------------------------------------ 2 mencari
    def _search(self, now, ids, polys, tracker, frame_size, still, frame):
        if self.remaining <= 0:
            self.phase = SELESAI
            return
        tracks = tracker.tracks
        states = {tid: t["state"] for tid, t in tracks.items()}
        need = self.need
        # a box whose lock would be cancelled right away (e.g. 2 contradicting readings in the window) is not picked:
        # stress test 15-10 K07, PICK / PICK CANCELLED 17 times in 2 s on the same readings
        match_all = [tid for tid in ids if tid in states and states[tid].stable(need) == MATCH
                     and pick_status(states[tid])[0] != "batal"]
        shelf_ok = {tid: on_shelf(tracker, ids, polys, tid) for tid in match_all}
        match_vis = {tid: states[tid] for tid in match_all if shelf_ok[tid][0]}
        if match_all and not match_vis:
            tid = match_all[0]
            self.phase = MENCARI
            self.message = f"SEARCHING {self.req}: matching box #{tid} is not on the shelf ({shelf_ok[tid][1]})"
            self.detail = "only a box resting on the shelf is picked - put the box on the shelf / hold the camera still"
            return
        if match_vis:
            self.pick = pick_fefo(match_vis, need)
            self.slot = to_poly(polys[ids.index(self.pick)]).copy()
            self.box_patch = self.prev_patch = None
            self.gone_since = self.occupied_since = None
            self.pulling, self.solid = False, True
            st = states[self.pick]
            self.pick_epoch, self.recheck_since, self.recheck_from, self.look_off = st.epoch, None, None, 0
            self.recheck_t0 = self.hold_since = None
            self.adopted = None
            self.neigh = {t: to_poly(p).copy() for t, p in zip(ids, polys) if t != self.pick}
            self._event(now, "PICK", self.pick, st.last_reason, st)
            self.phase = DITEMUKAN
            self._follow_pick(now, ids, polys, tracker, frame_size, still, frame)
            return

        # Decisions only from the boxes VISIBLE now. Positions of boxes off screen are only estimates (they can drift
        # when the camera angle changes a lot), so they are never used to conclude "not found".
        kinds = {k: [] for k in ("done", "reading", "confirm", "candidate")}
        for tid in ids:
            st = states[tid]
            s = st.stable(need)
            kinds["done" if s in DONE else "reading" if s == READING or st.pending else
                  "candidate" if s == CANDIDATE else "confirm"].append(tid)
        # a matching box that JUST left the screen (its position can still be trusted): a direction hint only
        match_out = [tid for tid, t in tracks.items() if tid not in ids and t.get("was_out")
                     and t.get("out", 0) <= RECENT_OUT and states[tid].history
                     and states[tid].history[-1][0] == MATCH]
        n_taken = len(self.taken)
        need_n = max(self.shelf_n - n_taken, 0)
        shortfall = bool(self.expected) and self.shelf_n < self.expected
        if self.expected:
            need_n = max(need_n, self.expected - n_taken)
        n_done, n_vis = len(kinds["done"]), len(ids)
        n_exp = sum(1 for t in kinds["done"] if states[t].stable(need) == EXPIRED)
        self.stats.update(visible=n_vis, done=n_done, need=need_n, reading=len(kinds["reading"]),
                          confirm=len(kinds["confirm"]), candidate=len(kinds["candidate"]))

        def tags(tids, limit=5):
            out = []
            for t in tids[:limit]:
                d = _direction(tracks[t]["poly"], frame_size) if frame_size else ""
                out.append(f"#{t}" + (f" ({d})" if d else ""))
            return " ".join(out) + (" ..." if len(tids) > limit else "")

        req = str(self.req)
        if n_vis and n_done == n_vis and n_vis >= need_n and not shortfall:
            if self.phase != TIDAK_ADA:
                why = f"{n_done} boxes visible, none is the target" + (f" ({n_exp} expired)" if n_exp else "")
                if n_taken:
                    why += f"; {n_taken} already taken"
                self._event(now, TIDAK_ADA, None, why)
            self.phase = TIDAK_ADA
            self.message = (f"NOT FOUND: no " + ("more " if n_taken else "") + f"{req} on the shelf "
                            + f"({n_done} boxes checked, none is the target)")
            self.detail = (f"{n_exp} expired boxes (purple) are not picked" if n_exp else
                           "if a new box is put on the shelf, point the camera at it")
        elif match_out:
            self.phase = MENCARI
            self.message = f"SEARCHING {req}: matching box {tags(match_out)} just left the screen"
            self.detail = "point the camera at that box and hold still (it is read again before PICK)"
        elif n_vis and not kinds["reading"]:
            self.phase = PERLU_KONFIRMASI
            parts = []
            if kinds["candidate"]:
                parts.append(f"{tags(kinds['candidate'])} only 1 matching source")
            if kinds["confirm"]:
                parts.append(f"{tags(kinds['confirm'])} not certain")
            if shortfall:
                parts.append(f"{self.shelf_n} of {self.expected} boxes detected")
            elif n_vis < need_n:
                parts.append(f"only {n_vis} of {need_n} boxes visible")
            self.message = f"NEEDS CONFIRMATION {req}: " + ("; ".join(parts) or "not certain")
            if kinds["candidate"] or kinds["confirm"]:
                self.detail = "move the camera closer to that box / show its barcode - the system never guesses 'not found'"
            else:
                self.detail = "move the camera back until the WHOLE shelf is visible, hold still"
        else:
            self.phase = MENCARI
            self.message = (f"SEARCHING {req}: {n_done} not the target, {len(kinds['reading'])} being read"
                            + (f", {len(kinds['confirm'])} unsure" if kinds["confirm"] else "")
                            + f" | {max(self.shelf_n - n_taken, 0)} boxes on the shelf")
            self.detail = ("point the camera at the shelf" if not n_vis else "bring the box to the centre of the screen and hold still")

    # ------------------------------------------------------------------ 3 the PICK box
    def _follow_pick(self, now, ids, polys, tracker, frame_size, still, frame):
        tid = self.pick
        st = tracker.tracks[tid]["state"] if tid in tracker.tracks else None
        req = str(self.req)
        if st is not None and st.epoch != self.pick_epoch:
            # the box number is in doubt (a hand reaching / covering the box, the box bumped): its old reads are gone.
            # The lock is NOT cancelled at once (before: PICK CANCELLED exactly when the nurse took that box, and
            # TAKEN was never recorded); the box in this slot is rechecked first, the robot must NOT pick it.
            self.pick_epoch = st.epoch
            self._recheck(now, tid, st, "box number in doubt - reconfirming")
        if self.recheck_t0 is not None and now - self.recheck_t0 >= self.recheck_max_s \
                and self.gone_since is None and self.hold_since is None:
            # (the slot already looks empty and taken is being confirmed: its own limits gone_s / hold_s; replay
            # uji_01 - the box was taken 6 s after the recheck started, a 20 s limit cut that stage -> CANCELLED, not TAKEN)
            # total limit, including while the box is not in its slot (test 30 Sep 14:04: two detections alternating in
            # an empty slot, the number taken over back and forth and the time limit reset again and again -> stuck 60 s)
            # Final check (live test 09-10 17:31: the box WAS taken, the neighbour leaned into its slot, and the pick
            # was cancelled instead of TAKEN): moved or taken? Target still visible anywhere -> moved / unsure ->
            # cancel and search again. Target nowhere, and the slot no longer looks like the picked box -> TAKEN.
            self._cancel_or_taken(now, tid, st, tracker, ids, frame, still,
                                  f"not reconfirmed within {self.recheck_max_s:g} s")
            return
        at = poly_iou(polys[ids.index(tid)], self.slot) if tid in ids else 0.0
        pulled = at >= 0.2 and moving_on_shelf(tracker, tid, polys[ids.index(tid)], self._shelf)
        if at >= 0.5 and not pulled:                     # the PICK box is still sitting in its slot
            if self.adopted is None:
                self.hold_since = None
            if self.recheck_since is not None:
                status, why = relock_status(self._fresh_rows(st))
                waited = now - self.recheck_since
                if status == "solid":
                    self.adopted = None
                    self._event(now, "PICK CONFIRMED", tid,
                                "reconfirmed: " + (st.combined_sources() or st.last_reason), st)
                    self.recheck_since = self.recheck_from = self.recheck_t0 = self.hold_since = None
                    self.box_patch = None                # the box image is taken again from the box just confirmed
                elif status == "cek":
                    if waited >= self.relock_s:
                        status, why = "batal", f"not reconfirmed within {self.relock_s:g} s ({why})"
                    else:
                        why = f"{why}, {waited:.0f}/{self.relock_s:g} s"
            else:
                status, why = pick_status(st)
            if status == "batal" and self.adopted is not None and self.adopted[2] and self.adopted[0] not in ids \
                    and sum(1 for d, _ in self._fresh_rows(st) if d == IGNORED) >= 2:
                # test 30 Sep: the PICK box was taken, its neighbour (Xperience Pro) leaned into the gap and was
                # "rechecked" -> read 2x as not the target. ANOTHER box is CERTAINLY in that slot and the PICK box is
                # seen nowhere -> already taken (before: PICK CANCELLED, TAKEN not recorded).
                old, old_st, _ = self.adopted
                if self._settle_taken(now, ids, polys, tracker, old, old_st, {tid}, frame_size, watch=False,
                                      reason=f"box no longer visible; its slot is now filled by another box #{tid} "
                                             "(not the target)"):
                    return
                status, why = "cek", "making sure the box was not moved elsewhere on the shelf"
            if status == "batal":
                self._cancel_or_taken(now, tid, st, tracker, ids, frame, still, why)
                return
            differs = False
            if status == "solid" and still and frame is not None and self.box_patch is not None:
                # the look of the box in the slot changed without its number being in doubt (swapped? covered by a
                # hand?). Only while the camera is still and IN A ROW: the narrow slot patch never fits exactly between
                # frames while the camera moves (hand-held replay: "different" every 1-2 s = green-yellow blinking again)
                differs = ncc(slot_patch(frame, self.slot), self.box_patch) < SAME_BOX_NCC
                self.look_off = self.look_off + 1 if differs else 0
                if self.look_off >= LOOK_OFF_FRAMES:
                    status, why = "cek", "the box in the slot looks different from when it was picked"
                    self._recheck(now, tid, st, why, from_reads=st.reads)
                    self.look_off = 0
            self.solid = status == "solid"
            if at >= 0.8:                                # small jitter only: tidy the slot position
                self.slot = to_poly(polys[ids.index(tid)]).copy()
            if frame is not None and self.solid and not differs and (still or self.box_patch is None):
                # only from a box fully verified now (not while a hand covers it / it is being rechecked):
                # used for "box still in the slot?" and "slot empty?" when confirming taken
                self.box_patch = slot_patch(frame, self.slot)
            self.prev_patch = None
            self.gone_since = self.occupied_since = None
            others = [t for t in ids if t != tid]
            sure = sum(1 for t in others if tracker.tracks[t]["state"].stable(self.need) in DONE)
            if self.solid:
                # the sources of the decision (readings combined), not the reason of the last reading alone: that one
                # often reads "only text matches" while the PICK rests on text + REF of earlier readings (16-10 demo)
                why_pick = st.combined_sources() or st.last_reason
                self.message = f"FOUND: PICK #{tid} {req}" + (f" ({why_pick})" if why_pick else "")
            else:
                self.message = f"FOUND: #{tid} {req} - rechecking, do NOT take it yet ({why})"
            self.detail = ((f"{len(others)} other boxes are not picked ({sure} certainly not the target)" if others else "")
                           + (f" | {self.remaining} still requested" if self.remaining > 1 else ""))
            return
        if self.recheck_since is not None:
            self.recheck_since = now                     # the recheck time limit only runs while the box is in its slot
        if at >= 0.2:                                    # the PICK box is being pulled out of its slot
            self.pulling = True
            self.gone_since = self.occupied_since = None
            self.message = f"FOUND: #{tid} is being taken"
            self.detail = "after the box is out, hold the camera still on its slot"
            return
        # the PICK box is no longer in its slot: taken, covered by a hand, the detector briefly missed it, number changed?
        visible = frame_size is not None and inside_fraction(self.slot, frame_size) >= 0.9
        others = [p for i, p in enumerate(polys) if ids[i] != tid]
        inside = [(ids[i], p) for i, p in enumerate(polys) if ids[i] != tid and cover(self.slot, p) >= 0.6]
        if inside and all(moving_on_shelf(tracker, t, p, self._shelf) for t, p in inside) and self.pulling:
            self.gone_since = self.occupied_since = None       # the box being pulled (its number changes)
            self.message = f"FOUND: #{tid} is being taken"
            self.detail = "after the box is out, hold the camera still on its slot"
            return
        if self.adopted is None and len(inside) == 1 and tid not in ids \
                and not moving_on_shelf(tracker, *inside[0], self._shelf):
            # one box STILL in the slot with another number, the old number seen nowhere: usually the same box
            # (its number was lost while covered by a hand). The lock moves to that number and is rechecked from
            # its own reads (another box in that slot -> contradiction -> cancel). ONCE per lock: a slot whose number
            # keeps changing (test 30 Sep 14:04, #262 <-> #356 dozens of times) falls to "another box" / the 20 s limit.
            new = inside[0][0]
            nst = tracker.tracks[new]["state"]
            self._event(now, "RECHECK", new, f"box in slot #{tid} is now #{new} - reconfirming", nst)
            # the original PICK box, and whether there was MOTION: the PICK box was pulled, or a known neighbour
            # shifted >= 0.5 x width into this slot (without motion, a contradicting read = an ordinary CANCEL)
            q = to_poly(self.slot)
            w = min(float(np.linalg.norm(q[(k + 1) % 4] - q[k])) for k in range(4))
            q0 = self.neigh.get(new)
            moved_in = q0 is not None and \
                float(np.linalg.norm(to_poly(inside[0][1]).mean(axis=0) - q0.mean(axis=0))) >= 0.5 * w
            self.adopted = (tid, st, self.pulling or moved_in)
            self.pick, self.pick_epoch = new, nst.epoch
            self.recheck_since, self.recheck_from = now, None
            self.recheck_t0 = self.recheck_t0 if self.recheck_t0 is not None else now
            self.gone_since = self.occupied_since = None
            self.solid = False
            self.message = f"FOUND: #{new} {req} - rechecking, do NOT take it yet (box number changed)"
            return
        if inside:
            self.gone_since = None
            self.occupied_since = self.occupied_since or now
            self.message = f"FOUND: #{tid} - another box is in its slot, checking"
            if now - self.occupied_since >= self.gone_s:
                self._event(now, "PICK CANCELLED", tid, "a resting box with another number is in the slot - checking again", st)
                self._unlock()
            return
        self.occupied_since = None
        cur = slot_patch(frame, self.slot) if frame is not None and visible else None
        same_box = frame is not None and ncc(cur, self.box_patch) >= SAME_BOX_NCC
        slot_still = frame is None or (cur is None and self.prev_patch is None) or             ncc(cur, self.prev_patch) >= STILL_SLOT_NCC
        self.prev_patch = cur
        if visible and still and others and not same_box and slot_still:
            self.gone_since = self.gone_since or now
            left = self.gone_s - (now - self.gone_since)
            if left <= 0:
                self._settle_taken(now, ids, polys, tracker, tid, st, {tid}, frame_size)
                return
            self.message = f"FOUND: #{tid} is not in its slot - confirming it was taken ({left:.1f} s)"
            self.detail = "hold the camera still, the slot must stay empty"
            return
        self.gone_since = None
        self.message = f"FOUND: PICK #{tid} {req}"
        if not visible:
            self.detail = "that box's slot is off screen - point the camera there and hold still"
        elif same_box:
            self.detail = f"box #{tid} is still in its slot (not taken yet)"
        elif not slot_still:
            self.detail = "slot still moving / covered - wait until it is still"
        else:
            self.detail = "hold the camera still to confirm it was taken"

    def _moved_here(self, ids, polys, tracker, skip, frame_size=None) -> list:
        """Boxes STILL on the shelf that appeared in a place that was EMPTY when PICK was locked (>= 0.5 x width from
        every box visible then), whole on the screen, and not yet certainly not the target -> [(number, state)]. It may
        be the PICK box itself, moved instead of taken (replay test 30 Sep 14:09).
        Judged by POSITION, not by number: uji_01 (30 Sep evening) the box really was taken, but a paper box outside the
        shelf and a box at the screen edge whose numbers kept changing and were never read counted as "new boxes" ->
        TAKEN held for 15 s, then CANCELLED."""
        known = list(self.neigh.values())
        out = []
        for t, p in zip(ids, polys):
            if t in skip or t not in tracker.tracks:
                continue
            if frame_size is not None and inside_fraction(p, frame_size) < 0.9:
                continue                                  # cut off at the screen edge: not a box placed on the shelf
            s = tracker.tracks[t]["state"].stable(self.need)
            if s in DONE or moving_on_shelf(tracker, t, p, self._shelf):
                continue
            # in the column and span of a box already there when locked: that box itself (only its number changed) or
            # a piece of it split by the arm (the piece's centre far from the box centre, but still inside its box)
            if any(lat <= 0.5 and along <= 0.5 for lat, along in (_shift(k, p) for k in known)):
                continue
            out.append((t, s))
        return out

    def _settle_taken(self, now, ids, polys, tracker, tid, st, skip, frame_size=None, **kw) -> bool:
        """The PICK box is no longer in its slot. TAKEN only when there is no new / moved box on the shelf that might be
        that box itself; such a box read as the target -> moved (CANCELLED, searched again in its new place);
        not read for `hold_s` s -> CANCELLED too (taken or moved cannot be confirmed). -> True = done."""
        moved = self._moved_here(ids, polys, tracker, skip, frame_size)
        if any(s == MATCH for _, s in moved):
            self._event(now, "PICK CANCELLED", tid, "box moved elsewhere on the shelf - searching again", st)
            self._unlock()
            return True
        if moved:
            self.hold_since = self.hold_since if self.hold_since is not None else now
            if now - self.hold_since >= self.hold_s:
                # final check (live test 09-10 17:30): the "new" box is usually a neighbour that slid / leaned into
                # the gap. Every moved box read at least once and never like the target, target read nowhere -> TAKEN.
                # A moved box that was never read could be the target itself -> cancel and search again (as before).
                if self._moved_not_target(moved, tracker) and not self._target_read_anywhere(ids, tracker):
                    self._taken(now, tid, st, tracker, watch=False,
                                reason="box not visible anywhere; the boxes that shifted on the shelf are not the target")
                    return True
                self._event(now, "PICK CANCELLED", tid, "taken or moved? a new box on the shelf is not read yet "
                                                     "- searching again", st)
                self._unlock()
                return True
            self.message = (f"FOUND: #{tid} not in its slot - making sure it was not moved elsewhere "
                            f"(reading {', '.join('#' + str(t) for t, _ in moved[:4])})")
            self.detail = "do not take another box yet; the box just put on the shelf is being read"
            return False
        self._taken(now, tid, st, tracker, **kw)
        return True

    def _taken(self, now, tid, st, tracker, reason="empty slot verified", watch=True):
        self.taken.append(Taken(tid, now, self.slot.copy(), st.gtin if st else "", st.lot if st else "",
                                st.expiry if st else None))
        tracker.tracks.pop(tid, None)          # this number must not stick to another box
        self.remaining -= 1
        # a slot already filled by a neighbour (watch=False) is not watched for "filled again"
        self.watch = (self.slot.copy(), now, tid, self.box_patch) if watch else None
        self._event(now, "TAKEN", tid, reason, st)
        self.adopted, self.neigh = None, {}
        self.pick, self.slot, self.box_patch, self.prev_patch, self.gone_since = None, None, None, None, None
        self.recheck_since = self.recheck_from = self.recheck_t0 = self.hold_since = None
        self.phase = SELESAI if self.remaining <= 0 else MENCARI

    def _cancel_or_taken(self, now, tid, st, tracker, ids, frame, still, why) -> None:
        """Final check before cancelling a PICK (live test 09-10: the box WAS taken, a neighbour leaned into its slot,
        and the pick was cancelled instead of TAKEN). Moved or taken?
          target read anywhere, or the slot still looks like the picked box, or no slot image -> cancel, search again
          camera still, target read nowhere, slot looks different (empty / another box)        -> TAKEN"""
        if still and not self._target_on_screen(ids, tracker, frame):
            self._taken(now, tid, st, tracker, watch=False,
                        reason=f"final check: target not seen anywhere and its slot no longer looks like it ({why})")
            return
        self._event(now, "PICK CANCELLED", tid, why, st)
        self._unlock()

    def _target_read_anywhere(self, ids, tracker) -> bool:
        """Does any visible box read as the requested box (stable MATCH, or MATCH in its last reading)?"""
        for t in ids:
            if t < 0 or t not in tracker.tracks:
                continue
            s = tracker.tracks[t]["state"]
            if s.stable(self.need) == MATCH or (s.history and s.history[-1][0] == MATCH):
                return True
        return False

    @staticmethod
    def _moved_not_target(moved, tracker) -> bool:
        """Every box that shifted on the shelf has at least one real reading, and none of them ever read like the
        target (MATCH or CANDIDATE)."""
        for t, _ in moved:
            rows = [d for d, k in tracker.tracks[t]["state"].history if k != EMPTY] if t in tracker.tracks else []
            if not rows or any(d in (MATCH, CANDIDATE) for d in rows):
                return False
        return True

    def _target_on_screen(self, ids, tracker, frame) -> bool:
        """Is the requested box (possibly) still in view? True when any visible box reads MATCH (now or in its last
        reading), or when the picked slot still looks like the picked box. Unknown (no slot image) -> True, so the
        caller keeps the old, safe behaviour (cancel, search again) instead of declaring TAKEN."""
        if self._target_read_anywhere(ids, tracker):
            return True
        if frame is None or self.box_patch is None or self.slot is None:
            return True
        return ncc(slot_patch(frame, self.slot), self.box_patch) >= SAME_BOX_NCC

    def _unlock(self):
        self.solid = False
        self.pick, self.slot, self.box_patch, self.prev_patch = None, None, None, None
        self.gone_since = self.occupied_since = None
        self.recheck_since = self.recheck_from = self.recheck_t0 = self.hold_since = None
        self.adopted = None
        self.neigh = {}
        self.phase = MENCARI

    def _recheck(self, now, tid, st, why, from_reads=None):
        """Start (or continue) rechecking the PICK box: the robot must not pick it until a new read points
        exactly at the requested box (relock_status)."""
        if self.recheck_since is None:
            self.recheck_since = now
            self._event(now, "RECHECK", tid, why, st)
        if self.recheck_t0 is None:
            self.recheck_t0 = now
        self.recheck_from = from_reads
        self.solid = False

    def _fresh_rows(self, st):
        """Non-empty reads that are NEW since the lock recheck started: [(decision, (atoms, contradiction) or None)]."""
        h = list(st.history)
        sup = list(st.support) if len(st.support) == len(h) else [None] * len(h)
        rows = list(zip(h, sup))
        if self.recheck_from is not None:
            n = st.reads - self.recheck_from
            rows = rows[-n:] if n > 0 else []
        return [(d, s) for (d, k), s in rows if k != EMPTY]

    def _check_watch(self, now, polys, frame_size, frame):
        if self.watch is None:
            return
        slot, t0, tid, patch = self.watch
        if now - t0 > self.recheck_s:
            self.watch = None
            return
        refilled = any(cover(slot, p) >= 0.6 for p in polys)
        if not refilled and frame is not None and frame_size is not None and inside_fraction(slot, frame_size) >= 0.9:
            refilled = ncc(slot_patch(frame, slot), patch) >= SAME_BOX_NCC
        if refilled:
            self.warning = f"WARNING: slot #{tid} was empty and is filled again - make sure the box was really taken"
            if self._warned != tid:
                self._event(now, "WARNING", tid, "slot filled again after the box was taken")
                self._warned = tid

    # ------------------------------------------------------------------ bantu
    def _event(self, now, what, tid, reason, st=None):
        self.events.append((now, what, tid, reason, st))
