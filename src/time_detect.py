"""Time-based (deadline / anytime) detection for one request (docs/TIME_BASED_DETECTION.md).

The detector, the reader and the skim are injected callables, so this module holds only the scheduling: what is
read, in which order and how long. Decisions stay with the existing rules (src/box_target_evidence.read_target_evidence
and src/box_verifier): a PICK needs a MATCH from ONE read (two independent sources inside that read, AGENTS.md rule 1;
the date gate, rule 2, is applied by the reader). Reads of different frames are never fused into one MATCH.

Per frame (`step`):
  1. detect   one detector pass (the caller picks the view; time-multiplexed multiview = another view next tick)
  2. track    the boxes keep their number across frames (SimpleTracker), so a box is skimmed and read once,
              not once per frame
  3. skim     NEW tracks only, all in one OCR call per page (mosaic of spine strips). Order only, never evidence.
              A SkimCache keeps the skim of a shelf view across requests (and from a `look` before the first
              request): a box at the same place whose spine still looks the same reuses its skim text, no OCR.
  4. read     the best candidates (requested name seen, then requested numbers seen, size label, detector
              confidence) while this tick's read budget and the request's deadline allow; at most `top_k` boxes
              that the skim did not point at, and only when every pointed box is done
  5. decide   MATCH on a stable track -> PICK and stop; ignored / expired -> that box is dropped; needs_confirmation
              -> read again after `reread_s`, up to `max_reads`; deadline -> HOLD with the best candidate, or TIMEOUT

Every event is one JSON-serialisable dict (schema version 1, see EVENT_KEYS)."""
from __future__ import annotations

import datetime as dt
import math
import re
import time
from dataclasses import dataclass, field
from typing import Callable

import numpy as np

SCHEMA = 1
MATCH, IGNORED, EXPIRED, CONFIRM, CANDIDATE = "match", "ignored", "expired", "needs_confirmation", "candidate"
REJECT = (IGNORED, EXPIRED)
EVENTS = ("start", "tick", "track_new", "read", "pick", "hold", "timeout", "look")
EVENT_KEYS = ("v", "t", "ts", "frame", "event", "request")      # present in every event


# ------------------------------------------------------------------ budget
@dataclass
class Budget:
    """Deadline for one request. total_s: the whole request; tick_read_s: reading time per frame (live camera: the
    next frame is detected after this, so tracks keep up); min_read_s: a read is not started when less than the
    expected read time (EMA of finished reads, at least this) is left before the deadline."""
    total_s: float = 3.0
    tick_read_s: float = 0.6
    min_read_s: float = 0.15
    clock: Callable[[], float] = time.monotonic
    t0: float = 0.0

    def start(self) -> None:
        self.t0 = self.clock()

    def elapsed(self) -> float:
        return self.clock() - self.t0

    def left(self) -> float:
        return self.total_s - self.elapsed()

    def expired(self) -> bool:
        return self.left() <= 0.0


# ------------------------------------------------------------------ skim (scheduling only)
_NUM = re.compile(r"(?<![\d.,])\d{1,2}(?:[.,]\d{1,2})?(?![\d.,]*\d)")
_GLUED = re.compile(r"(?<![\d.,])(\d)[.,](\d{1,2})(\d{2})(?![\d.,]*\d)")      # "2.529" = 2.5 x 29


def skim_score(text: str, req) -> tuple[int, int]:
    """-> (requested size numbers seen 0..2, requested product name seen 0/1). Same rules as the AI PC skim
    (aipc/tasks/aipc_tasks.py quick_hits / name_hit). Order only, never evidence."""
    nums = {float(n.replace(",", ".")) for n in _NUM.findall(text)}
    for a, b, c in _GLUED.findall(text):
        nums |= {float(f"{a}.{b}"), float(c)}
    hits = sum(x is not None and x in nums for x in (getattr(req, "diameter", None), getattr(req, "length", None)))
    words = [w for w in re.findall(r"[a-z]+", (getattr(req, "product", "") or "").lower()) if len(w) >= 4]
    low = text.lower()
    return int(hits), int(any(w in low for w in words))


def mosaic(crops, strip_h: int = 56, max_w: int = 640, per_page: int = 14, gap: int = 10):
    """Spine crops (already turned horizontal, src/box_evidence.prepare_crops) -> pages for ONE OCR call each.
    Each crop becomes a strip `strip_h` high (width kept in proportion, at most `max_w`), strips are stacked with a
    white gap. -> (pages, rects); rects[i] = (page, y0, y1, x1) of crop i, or None for a missing crop.
    Why: the text detector is ~89 % of one OCR call (273 of 307 ms measured) and costs about the same for a 640 px
    page as for one 640 px spine, so 14 spines cost about one call instead of 14."""
    pages, rects, rows, y = [], [None] * len(crops), [], 0

    def flush():
        nonlocal rows, y
        if rows:
            page = np.full((y - gap, max_w, 3), 255, np.uint8)
            for img, y0 in rows:
                page[y0:y0 + img.shape[0], :img.shape[1]] = img
            pages.append(page)
        rows, y = [], 0

    for i, c in enumerate(crops):
        if c is None or not getattr(c, "size", 0):
            continue
        if c.ndim == 2:
            c = np.repeat(c[:, :, None], 3, axis=2)
        if c.shape[0] > c.shape[1]:                     # safety: strips are read left to right
            c = np.ascontiguousarray(np.rot90(c, -1))
        s = strip_h / c.shape[0]
        w = max(1, min(max_w, int(round(c.shape[1] * s))))
        img = _resize(c, w, strip_h)
        if len(rows) == per_page:
            flush()
        rects[i] = (len(pages), y, y + strip_h, w)
        rows.append((img, y))
        y += strip_h + gap
    flush()
    return pages, rects


def _resize(img, w, h):
    try:
        import cv2
        return cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)
    except ImportError:                                  # pragma: no cover - cv2 is a project dependency
        ys = (np.arange(h) * img.shape[0] / h).astype(int)
        xs = (np.arange(w) * img.shape[1] / w).astype(int)
        return img[ys][:, xs]


def split_tokens(page_tokens, rects, min_conf: float = 0.5) -> list[str]:
    """OCR tokens of every page -> skim text per crop. page_tokens[p] = [(text, conf, poly)]; a token belongs to the
    strip that holds its centre (a token across two strips is impossible: the gap is white)."""
    out = [[] for _ in rects]
    for i, r in enumerate(rects):
        if r is None:
            continue
        p, y0, y1, x1 = r
        for text, conf, poly in page_tokens[p] if p < len(page_tokens) else ():
            if conf < min_conf or poly is None:
                continue
            cx, cy = np.asarray(poly, dtype=np.float32).reshape(-1, 2).mean(axis=0)
            if y0 <= cy < y1 and cx <= x1:
                out[i].append(text)
    return [" ".join(t) for t in out]


# ------------------------------------------------------------------ skim cache (one shelf view, many requests)
def spine_print(spine) -> np.ndarray | None:
    """Small normalised grey thumbnail (16 x 128) of a spine crop, to tell whether the box at a place is still the
    same box (normalised cross-correlation of two prints, 1.0 = identical)."""
    if spine is None or not getattr(spine, "size", 0):
        return None
    g = np.asarray(spine)
    tall = g.shape[0] > g.shape[1]
    small = _resize(g, 16, 128) if tall else _resize(g, 128, 16)      # shrink first (crops are up to ~2300 px long)
    if tall:
        small = np.rot90(small, -1)
    t = small.astype(np.float32)
    if t.ndim == 3:
        t = t.mean(axis=2)
    t -= t.mean()
    n = float(np.linalg.norm(t))
    return t / n if n > 1e-6 else None


def _aabb_iou(a, b) -> float:
    a = np.asarray(a, dtype=np.float32).reshape(-1, 2)
    b = np.asarray(b, dtype=np.float32).reshape(-1, 2)
    ax0, ay0, ax1, ay1 = a[:, 0].min(), a[:, 1].min(), a[:, 0].max(), a[:, 1].max()
    bx0, by0, bx1, by1 = b[:, 0].min(), b[:, 1].min(), b[:, 0].max(), b[:, 1].max()
    iw, ih = max(0.0, min(ax1, bx1) - max(ax0, bx0)), max(0.0, min(ay1, by1) - max(ay0, by0))
    inter = iw * ih
    union = (ax1 - ax0) * (ay1 - ay0) + (bx1 - bx0) * (by1 - by0) - inter
    return float(inter / union) if union > 0 else 0.0


class SkimCache:
    """Skim texts of one shelf view, kept across requests. The skim text of a box does not depend on the request
    (skim_score is applied per request), so a box seen before is not skimmed again when it is at the same place
    (box IoU >= min_iou) AND its spine still looks the same (print correlation >= min_ncc) AND the entry is younger
    than max_age_s. A moved stack, another box at that place or a new camera position misses and is skimmed again.
    The skim only orders the reads; every decision still comes from a fresh read (AGENTS.md rule 1)."""

    def __init__(self, max_age_s: float = 120.0, min_iou: float = 0.6, min_ncc: float = 0.9, max_entries: int = 256,
                 clock: Callable[[], float] = time.monotonic):
        self.max_age_s, self.min_iou, self.min_ncc = float(max_age_s), float(min_iou), float(min_ncc)
        self.max_entries, self.clock = int(max_entries), clock
        self.entries: list[dict] = []
        self.hits = self.misses = 0

    def _alive(self) -> list[dict]:
        now = self.clock()
        self.entries = [e for e in self.entries if now - e["t"] <= self.max_age_s]
        return self.entries

    def get(self, poly, spine) -> str | None:
        pr = spine_print(spine)
        best, best_ncc = None, self.min_ncc
        if pr is not None:
            for e in self._alive():
                if _aabb_iou(poly, e["poly"]) >= self.min_iou:
                    ncc = float((pr * e["print"]).sum())
                    if ncc >= best_ncc:
                        best, best_ncc = e, ncc
        if best is None:
            self.misses += 1
            return None
        self.hits += 1
        return best["text"]

    def put(self, poly, spine, text: str) -> None:
        pr = spine_print(spine)
        if pr is None:
            return
        self.drop(poly)                                  # the newest view of a place replaces the older one
        self.entries.append({"poly": np.asarray(poly, dtype=np.float32).reshape(-1, 2).copy(), "print": pr,
                             "text": text or "", "t": self.clock()})
        if len(self.entries) > self.max_entries:
            self.entries = self.entries[-self.max_entries:]

    def drop(self, poly) -> None:
        """Forget the place of this box (it was picked: the shelf changed there)."""
        self.entries = [e for e in self.entries if _aabb_iou(poly, e["poly"]) < self.min_iou]

    def clear(self) -> None:
        self.entries = []

    def __len__(self) -> int:
        return len(self._alive())


# ------------------------------------------------------------------ geometry for the output
def obb_info(poly) -> dict:
    p = np.asarray(poly, dtype=np.float32).reshape(-1, 2)[:4]
    c = p.mean(axis=0)
    e1, e2 = p[1] - p[0], p[2] - p[1]
    long = e1 if np.linalg.norm(e1) >= np.linalg.norm(e2) else e2
    ang = math.degrees(math.atan2(float(long[1]), float(long[0])))
    ang = (ang + 90.0) % 180.0 - 90.0                 # -90..90, 0 = spine lying horizontal
    return {"obb": [[round(float(x), 1), round(float(y), 1)] for x, y in p],
            "center": [round(float(c[0]), 1), round(float(c[1]), 1)], "angle_deg": round(ang, 1)}


# ------------------------------------------------------------------ engine
@dataclass
class Box:
    """One detected box of one frame: poly (4x2), detector confidence and an opaque payload for skim / read
    (e.g. the prepare_crops result)."""
    poly: np.ndarray
    conf: float = 0.0
    payload: object = None
    spine: object = None          # horizontal spine crop for the skim mosaic, or a callable giving it (made only
                                  # for new tracks); None = nothing to skim
    has_label: bool = False       # a size label was detected inside this box


@dataclass
class Track:
    tid: int
    first_t: float
    seen: int = 0                 # consecutive frames this track was detected
    last_frame: int = -1
    box: Box | None = None
    skim: tuple[int, int] | None = None
    skim_text: str = ""
    reads: int = 0
    last_read_t: float = -1e9
    decision: str = ""
    reason: str = ""
    rejected: bool = False

    def score(self) -> tuple:
        hits, name = self.skim or (0, 0)
        b = self.box
        return (name, hits, int(bool(b and b.has_label)), float(b.conf if b else 0.0))

    def pointed(self) -> bool:
        """The skim showed the requested name or a requested number (worth reading first)."""
        return bool(self.skim and (self.skim[0] or self.skim[1]))


class TimeBasedDetector:
    """detect(frame) -> list[Box]; read(payload, req) -> (decision, reason); skim(list of spine crops) -> list of
    skim texts (batched; e.g. mosaic + one OCR call per page) or None to read in detector-confidence order.
    tracker: object with update(polys, motion=None, frame_size=None) -> ids (src.box_verifier.SimpleTracker)."""

    def __init__(self, detect, read, skim=None, *, budget: Budget | None = None, top_k: int = 3,
                 stable_frames: int = 2, reread_s: float = 0.4, max_reads: int = 3, tracker=None,
                 wall: Callable[[], dt.datetime] | None = None, skim_cache: SkimCache | None = None):
        self.detect, self.read, self.skim = detect, read, skim
        self.skim_cache = skim_cache
        self.budget = budget or Budget()
        self.top_k, self.stable_frames = int(top_k), int(stable_frames)
        self.reread_s, self.max_reads = float(reread_s), int(max_reads)
        if tracker is None:
            from src.box_verifier import SimpleTracker
            tracker = SimpleTracker()
        self.tracker = tracker
        self.wall = wall or (lambda: dt.datetime.now(dt.timezone.utc))
        self.req, self.req_text = None, ""
        self.tracks: dict[int, Track] = {}
        self.frame = -1
        self.done = False
        self.result: dict | None = None
        self.read_ema = None
        self.stage = {"detect": 0.0, "skim": 0.0, "read": 0.0}
        self.fallback_reads = 0
        self.skim_cached = 0

    # ---- events
    def _ev(self, event: str, **kw) -> dict:
        e = {"v": SCHEMA, "t": int(round(self.budget.elapsed() * 1000)), "ts": self.wall().isoformat(),
             "frame": self.frame, "event": event, "request": self.req_text}
        e.update(kw)
        return e

    def _track_fields(self, tr: Track) -> dict:
        b = tr.box
        out = {"track": tr.tid, "conf": round(float(b.conf), 3) if b else None}
        if b is not None:
            out.update(obb_info(b.poly))
        return out

    # ---- request
    def request(self, req, text: str | None = None) -> list[dict]:
        """Start a new request: forget all tracks (no reads of an earlier request are reused) and start the clock."""
        self.req, self.req_text = req, text if text is not None else str(req)
        self.tracks.clear()
        if hasattr(self.tracker, "reset"):
            self.tracker.reset()
        self.frame, self.done, self.result, self.fallback_reads, self.skim_cached = -1, False, None, 0, 0
        self.stage = {"detect": 0.0, "skim": 0.0, "read": 0.0}
        self.budget.start()
        return [self._ev("start", budget_ms=int(self.budget.total_s * 1000))]

    # ---- one frame
    def step(self, frame, boxes: list[Box] | None = None) -> list[dict]:
        """One frame. boxes: detections already made for this frame (photo mode: detect once, step again)."""
        if self.done or self.req is None:
            return []
        self.frame += 1
        clock, events = self.budget.clock, []
        if self.budget.expired():
            return self._finish(events)
        t = clock()
        if boxes is None:
            boxes = self.detect(frame)
        self.stage["detect"] += clock() - t
        h, w = (frame.shape[:2] if hasattr(frame, "shape") else (None, None))
        ids = self.tracker.update([b.poly for b in boxes], None, (w, h) if w else None)
        now = self.budget.elapsed()
        seen_now = set()
        new = []
        # a track number the tracker doubts (re-entered view, weak match) may now be another box: its read and skim
        # belong to the old box, so it starts again as a new track (same rule as TrackState.mark_stale)
        for tid, _why in getattr(self.tracker, "doubted", ()) or ():
            self.tracks.pop(tid, None)
        for tid, b in zip(ids, boxes):
            tr = self.tracks.get(tid)
            if tr is None:
                tr = self.tracks[tid] = Track(tid=tid, first_t=now)
                new.append(tr)
            tr.seen = tr.seen + 1 if tr.last_frame == self.frame - 1 else 1
            tr.last_frame, tr.box = self.frame, b
            seen_now.add(tid)
        # 3. skim: only the tracks that are new, one batched call
        if new and self.skim is not None:
            t = clock()
            texts = self.skim_texts([tr.box for tr in new])
            self.stage["skim"] += clock() - t
            for tr, text in zip(new, texts):
                tr.skim_text = text or ""
                tr.skim = skim_score(tr.skim_text, self.req)
        for tr in new:
            events.append(self._ev("track_new", **self._track_fields(tr), skim=list(tr.skim or (0, 0))))
        # a MATCH read on an earlier frame becomes a PICK once the track is stable
        for tid in seen_now:
            tr = self.tracks[tid]
            if tr.decision == MATCH and tr.seen >= self.stable_frames:
                return self._pick(tr, events)
        # 4. read while this tick's budget allows
        tick_end = clock() + self.budget.tick_read_s
        n_read = 0
        while not self.done:
            expect = max(self.budget.min_read_s, self.read_ema or 0.0)
            if self.budget.left() < expect or (n_read and clock() + expect > tick_end + 1e-9):
                break
            tr = self._next(seen_now)
            if tr is None:
                break
            t = clock()
            decision, reason = self.read(tr.box.payload, self.req)
            dur = clock() - t
            self.stage["read"] += dur
            self.read_ema = dur if self.read_ema is None else 0.7 * self.read_ema + 0.3 * dur
            tr.reads += 1
            n_read += 1
            tr.last_read_t = self.budget.elapsed()
            tr.decision, tr.reason = decision, reason
            if decision in REJECT:
                tr.rejected = True
            if not tr.pointed():
                self.fallback_reads += 1
            events.append(self._ev("read", **self._track_fields(tr), decision=decision, reason=reason,
                                   reads=tr.reads, read_ms=int(round(dur * 1000))))
            if decision == MATCH and tr.seen >= self.stable_frames:
                return self._pick(tr, events)
        events.append(self._ev("tick", boxes=len(boxes), tracks=len(self.tracks), new=len(new),
                               skim_cached=self.skim_cached, stage_ms=self._stage_ms(),
                               left_ms=int(round(self.budget.left() * 1000))))
        waiting = any(t.decision == MATCH and not t.rejected for t in self.tracks.values())
        if self.budget.expired() or (self.budget.left() < expect and not waiting):
            return self._finish(events)                  # no read fits before the deadline any more
        return events

    def skim_texts(self, boxes: list[Box]) -> list[str]:
        """Skim text per box: from the SkimCache when the box was skimmed before at that place, else one batched skim
        call for all the others (their texts are then stored)."""
        spines = [b.spine() if callable(b.spine) else b.spine for b in boxes]
        texts: list[str | None] = [None] * len(boxes)
        if self.skim_cache is not None:
            texts = [self.skim_cache.get(b.poly, sp) for b, sp in zip(boxes, spines)]
        miss = [i for i, x in enumerate(texts) if x is None]
        self.skim_cached += len(boxes) - len(miss)
        if miss and self.skim is not None:
            got = self.skim([spines[i] for i in miss])
            for i, text in zip(miss, got):
                texts[i] = text or ""
                if self.skim_cache is not None:
                    self.skim_cache.put(boxes[i].poly, spines[i], texts[i])
        return [x or "" for x in texts]

    def look(self, frame, boxes: list[Box] | None = None) -> dict:
        """Shelf view without a request (robot arrived at the shelf): detect and skim every box into the SkimCache,
        so the first request does not pay for the skim. Reads nothing, decides nothing. -> one 'look' event."""
        t0 = time.perf_counter()
        if boxes is None:
            boxes = self.detect(frame)
        t1 = time.perf_counter()
        before = self.skim_cached
        if boxes and self.skim is not None:
            self.skim_texts(boxes)
        cached = self.skim_cached - before
        self.skim_cached = before
        return {"v": SCHEMA, "t": 0, "ts": self.wall().isoformat(), "frame": -1, "event": "look", "request": "",
                "boxes": len(boxes), "skimmed": len(boxes) - cached, "skim_cached": cached,
                "stage_ms": {"detect": int(round((t1 - t0) * 1000)), "skim": int(round((time.perf_counter() - t1) * 1000))},
                "cache": len(self.skim_cache) if self.skim_cache is not None else 0}

    def _eligible(self, tr: Track, seen_now, any_time: bool = False) -> bool:
        if tr.tid not in seen_now or tr.rejected or tr.reads >= self.max_reads or tr.decision == MATCH:
            return False
        if tr.reads and self.skim is not None and not tr.pointed():
            return False                                 # a box the skim did not point at is read once at most
        return any_time or tr.reads == 0 or self.budget.elapsed() - tr.last_read_t >= self.reread_s

    def _next(self, seen_now, any_time: bool = False) -> Track | None:
        """Best candidate to read now. Boxes the skim pointed at first (by score; with equal skim evidence a box not read
        yet goes before a re-read, so four look-alike boxes are each tried once before any is read twice); the others, by score, only when
        no pointed box is left to read, at most top_k of them per request, and only when there is no skim at all
        or the skim found nothing for them."""
        if any(t.decision == MATCH and t.tid in seen_now for t in self.tracks.values()):
            return None                                  # a MATCH waits for stable_frames: read nothing else
        cands = [t for t in self.tracks.values() if self._eligible(t, seen_now, any_time)]
        if not cands:
            return None
        pointed = [t for t in cands if t.pointed()]
        if pointed:                                      # equal skim evidence: an untried box before a re-read
            return max(pointed, key=lambda t: (t.score()[:2], t.reads == 0, t.score()))
        if any(t.pointed() and not t.rejected and t.reads < self.max_reads and t.decision != MATCH
               for t in self.tracks.values()):
            return None                                  # a pointed box waits for its re-read: do not spend on others
        if self.fallback_reads >= self.top_k and self.skim is not None:
            return None
        return max(cands, key=Track.score)

    def _stage_ms(self) -> dict:
        return {k: int(round(v * 1000)) for k, v in self.stage.items()}

    def _pick(self, tr: Track, events: list) -> list[dict]:
        self.done = True
        if self.skim_cache is not None and tr.box is not None:
            self.skim_cache.drop(tr.box.poly)            # this box is taken: its place changes
        e = self._ev("pick", **self._track_fields(tr), decision=MATCH, reason=tr.reason, reads=tr.reads,
                     stage_ms=self._stage_ms(), budget_ms=int(self.budget.total_s * 1000))
        self.result = e
        events.append(e)
        return events

    def _best(self) -> Track | None:
        cands = [t for t in self.tracks.values() if not t.rejected and (t.reads or t.pointed())]
        if not cands:
            return None
        rank = {CANDIDATE: 3, CONFIRM: 2, "reading": 1}
        return max(cands, key=lambda t: (t.score()[:2], rank.get(t.decision, 0), t.score()))

    def _finish(self, events: list) -> list[dict]:
        """Deadline: HOLD with the best candidate (never a PICK), or TIMEOUT when no box is left."""
        self.done = True
        best = self._best()
        if best is None:
            e = self._ev("timeout", decision="none", reason="no candidate box", stage_ms=self._stage_ms(),
                         budget_ms=int(self.budget.total_s * 1000), tracks=len(self.tracks))
        else:
            e = self._ev("hold", **self._track_fields(best), decision=best.decision or "unread",
                         reason=best.reason or "deadline before a MATCH", reads=best.reads,
                         stage_ms=self._stage_ms(), budget_ms=int(self.budget.total_s * 1000),
                         tracks=len(self.tracks))
        self.result = e
        events.append(e)
        return events

    def finish(self) -> list[dict]:
        """End the request now (stream ended, photo mode has nothing left to read)."""
        return [] if self.done else self._finish([])

    def idle(self) -> bool:
        """Photo mode: nothing will ever be read again on the boxes of this frame (all rejected, read max_reads
        times, or the fallback quota spent), even after every pending re-read is due."""
        seen = {t.tid for t in self.tracks.values() if t.last_frame == self.frame}
        if any(t.tid in seen and t.decision == MATCH for t in self.tracks.values()):
            return False                                 # a MATCH waits for stable_frames: step again
        return self._next(seen, any_time=True) is None


def run_photo(engine: TimeBasedDetector, frame, req, text: str | None = None) -> list[dict]:
    """One photo: detect once, then step on the same detections until PICK, deadline, or nothing left to read.
    stable_frames counts steps on the same photo, so photo mode should use stable_frames=1."""
    events = engine.request(req, text)
    t = engine.budget.clock()
    boxes = engine.detect(frame)
    engine.stage["detect"] += engine.budget.clock() - t
    while not engine.done:
        out = engine.step(frame, boxes)
        events += out
        if engine.done:
            break
        if engine.idle():
            events += engine.finish()
            break
        # a re-read waits reread_s: do not spin, sleep until the earliest one is due (or the deadline)
        due = [t.last_read_t + engine.reread_s for t in engine.tracks.values()
               if not t.rejected and 0 < t.reads < engine.max_reads and t.decision != MATCH]
        wait = min(due) - engine.budget.elapsed() if due else 0.0
        if wait <= 0 and not any(e["event"] == "read" for e in out):
            wait = engine.budget.min_read_s              # never spin on the same photo without reading
        if wait > 0:
            _sleep(engine.budget, min(wait, max(0.0, engine.budget.left())))
    return events


def _sleep(budget: Budget, s: float) -> None:
    clock = budget.clock
    if getattr(clock, "advance", None):                 # test clock
        clock.advance(s)
    elif s > 0:
        time.sleep(s)
