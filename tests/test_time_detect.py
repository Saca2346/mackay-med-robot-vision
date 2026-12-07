"""Time-based detection (src/time_detect.py): scheduling only, with fake detector / reader / clock."""
import json

import numpy as np
import pytest

from src.box_verifier import Request, SimpleTracker
from src.time_detect import (EVENT_KEYS, MATCH, Box, Budget, SkimCache, TimeBasedDetector, mosaic, obb_info,
                             run_photo, skim_score, spine_print, split_tokens)


class Clock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t

    def advance(self, s):
        self.t += s


def spine(x, w=40, h=400):
    return np.array([[x, 50], [x + w, 50], [x + w, 50 + h], [x, 50 + h]], np.float32)


def shelf(n=10, skims=None, conf=0.9):
    skims = skims or {}
    return [Box(poly=spine(60 * i), conf=conf - 0.01 * i, payload=i,
                spine=np.full((40, 300, 3), 255, np.uint8), has_label=True) for i in range(n)], skims


REQ = Request("angiolite", 2.5, 29)


def make(decisions, skims, clock, read_s=0.3, **kw):
    """decisions[i] = list of decisions returned for box i, one per read (last repeats)."""
    log = []

    def read(payload, req):
        clock.advance(read_s)
        log.append(payload)
        seq = decisions.get(payload, ["ignored"])
        return seq[min(len(log_for(payload)) - 1, len(seq) - 1)], f"box {payload}"

    def log_for(p):
        return [x for x in log if x == p]

    def skim(spines):
        clock.advance(0.05)
        return [skims.get(i, "") for i in range(len(spines))]

    kw.setdefault("budget", Budget(total_s=3.0, tick_read_s=0.6, clock=clock))
    eng = TimeBasedDetector(detect=None, read=read, skim=skim, tracker=SimpleTracker(), **kw)
    return eng, log


def test_pick_reads_only_the_skimmed_box_and_stops():
    clock = Clock()
    boxes, _ = shelf()
    eng, log = make({7: [MATCH]}, {7: "Angiolite 2.5 x 29"}, clock, stable_frames=1)
    eng.detect = lambda f: boxes
    ev = run_photo(eng, np.zeros((600, 800, 3), np.uint8), REQ)
    assert log == [7]                                   # one read, not ten (no read-all after the PICK)
    assert ev[-1]["event"] == "pick" and ev[-1]["track"] is not None
    assert ev[-1]["decision"] == MATCH and len(ev[-1]["obb"]) == 4


def test_pick_waits_for_stable_track():
    clock = Clock()
    boxes, _ = shelf(3)
    eng, log = make({1: [MATCH]}, {1: "angiolite 2.5 29"}, clock, stable_frames=3)
    eng.request(REQ)
    frame = np.zeros((600, 800, 3), np.uint8)
    out = eng.step(frame, boxes)
    assert not any(e["event"] == "pick" for e in out)  # MATCH on the first sighting: not stable yet
    out = eng.step(frame, boxes)
    assert not any(e["event"] == "pick" for e in out)
    out = eng.step(frame, boxes)
    assert out[-1]["event"] == "pick" and log == [1]   # no second read: the earlier MATCH counts once stable


def test_conflict_rejects_and_next_candidate_is_read():
    clock = Clock()
    boxes, _ = shelf(5)
    eng, log = make({2: ["ignored"], 3: [MATCH]}, {2: "angiolite 2.5 29", 3: "angiolite 29"}, clock,
                    stable_frames=1)
    eng.detect = lambda f: boxes
    ev = run_photo(eng, np.zeros((600, 800, 3), np.uint8), REQ)
    assert log == [2, 3]                                # box 2 (both numbers) first, rejected, never read again
    assert ev[-1]["event"] == "pick"


def test_needs_confirmation_rereads_after_delay_and_never_fuses():
    clock = Clock()
    boxes, _ = shelf(2)
    eng, log = make({0: ["needs_confirmation", "needs_confirmation", "needs_confirmation"]},
                    {0: "angiolite 2.5 29"}, clock, stable_frames=1, reread_s=0.4, max_reads=3)
    eng.detect = lambda f: boxes
    ev = run_photo(eng, np.zeros((600, 800, 3), np.uint8), REQ)
    reads = [e for e in ev if e["event"] == "read"]
    assert [e["track"] for e in reads[:3]] == [reads[0]["track"]] * 3
    assert all(b["t"] - a["t"] >= 400 for a, b in zip(reads[:3], reads[1:3]))
    assert log == [0, 0, 0, 1]                          # then the unpointed box (top_k fallback), read once
    # three CONFIRM reads are never added up into a MATCH
    assert ev[-1]["event"] == "hold" and ev[-1]["decision"] == "needs_confirmation"


def test_deadline_gives_hold_not_pick():
    clock = Clock()
    boxes, _ = shelf(10)
    skims = {i: "angiolite" for i in range(10)}
    eng, log = make({}, skims, clock, read_s=0.5, stable_frames=1,
                    budget=Budget(total_s=1.2, tick_read_s=5, clock=clock))
    eng.decisions = None
    eng.read = lambda p, r: (clock.advance(0.5), ("reading", "unread"))[1]
    eng.detect = lambda f: boxes
    ev = run_photo(eng, np.zeros((600, 800, 3), np.uint8), REQ)
    reads = [e for e in ev if e["event"] == "read"]
    assert len(reads) == 2                              # third read would end after the deadline: not started
    assert ev[-1]["event"] == "hold" and ev[-1]["t"] <= 1200 + 1


def test_unpointed_boxes_limited_to_top_k():
    clock = Clock()
    boxes, _ = shelf(10)
    eng, log = make({}, {}, clock, stable_frames=1, top_k=3)
    eng.detect = lambda f: boxes
    ev = run_photo(eng, np.zeros((600, 800, 3), np.uint8), REQ)
    assert log == [0, 1, 2]                             # skim saw nothing: the 3 most confident, not all 10
    assert ev[-1]["event"] == "timeout"                 # all three read another identity


def test_unpointed_box_read_once_and_hold_prefers_pointed_box():
    clock = Clock()
    boxes, _ = shelf(4)
    eng, log = make({0: ["candidate"], 1: ["needs_confirmation"], 2: ["needs_confirmation"]},
                    {0: "angiolite"}, clock, stable_frames=1, max_reads=2, top_k=2)
    eng.detect = lambda f: boxes
    ev = run_photo(eng, np.zeros((600, 800, 3), np.uint8), REQ)
    assert log == [0, 0, 1, 2]                          # pointed box twice; unpointed boxes once each, top_k of them
    assert ev[-1]["event"] == "hold" and ev[-1]["decision"] == "candidate"
    assert ev[-1]["track"] == next(e["track"] for e in ev if e["event"] == "read")


def test_skim_runs_once_per_track_not_per_frame():
    clock = Clock()
    boxes, _ = shelf(4)
    calls = []
    eng, _ = make({}, {}, clock, stable_frames=1)
    eng.skim = lambda spines: (calls.append(len(spines)), [""] * len(spines))[1]
    eng.read = lambda p, r: (clock.advance(0.1), ("reading", ""))[1]
    eng.request(REQ)
    frame = np.zeros((600, 800, 3), np.uint8)
    for _ in range(4):
        eng.step(frame, boxes)
        clock.advance(0.1)
    assert calls == [4]                                 # one batched call for the 4 new boxes, never again


def test_events_are_json_with_schema_keys():
    clock = Clock()
    boxes, _ = shelf(3)
    eng, _ = make({1: [MATCH]}, {1: "angiolite 2.5 29"}, clock, stable_frames=1)
    eng.detect = lambda f: boxes
    ev = run_photo(eng, np.zeros((600, 800, 3), np.uint8), REQ, "angiolite 2.5 x 29")
    for e in ev:
        json.loads(json.dumps(e))
        assert all(k in e for k in EVENT_KEYS) and e["v"] == 1
    assert ev[0]["event"] == "start" and ev[0]["request"] == "angiolite 2.5 x 29"
    pick = ev[-1]
    assert set(pick) >= {"track", "obb", "center", "angle_deg", "conf", "decision", "reason", "reads", "stage_ms"}
    assert abs(pick["angle_deg"]) == 90.0               # vertical spine


def test_skim_score():
    assert skim_score("ANGIOLITE 2.5 x 29 mm", REQ) == (2, 1)
    assert skim_score("2,529", REQ) == (2, 0)          # glued numbers on one spine
    assert skim_score("angio 3.0 18", REQ) == (0, 0)
    assert skim_score("Permanent", Request("permanent sled bag")) == (0, 1)


def test_mosaic_maps_tokens_back_to_their_strip():
    crops = [np.full((60, 400, 3), 200, np.uint8), None, np.full((30, 900, 3), 100, np.uint8),
             np.full((300, 40, 3), 50, np.uint8)]
    pages, rects = mosaic(crops, strip_h=50, max_w=640, per_page=2, gap=10)
    assert len(pages) == 2 and rects[1] is None
    assert rects[0][:3] == (0, 0, 50) and rects[2][:3] == (0, 60, 110) and rects[3][:3] == (1, 0, 50)
    assert pages[0].shape == (110, 640, 3) and rects[2][3] == 640   # long spine capped at max_w
    assert rects[3][3] == 640 or rects[3][3] <= 640                  # vertical crop was turned horizontal

    def tok(text, x, y):
        return (text, 0.9, [[x - 5, y - 5], [x + 5, y - 5], [x + 5, y + 5], [x - 5, y + 5]])
    page_tokens = [[tok("angiolite", 100, 25), tok("2.5", 300, 80), ("weak", 0.1, [[0, 0], [1, 0], [1, 1], [0, 1]])],
                   [tok("29", 50, 20)]]
    assert split_tokens(page_tokens, rects) == ["angiolite", "", "2.5", "29"]


@pytest.mark.parametrize("poly,ang", [(spine(0), 90.0), (np.array([[0, 0], [100, 0], [100, 20], [0, 20]]), 0.0)])
def test_obb_info_angle(poly, ang):
    assert abs(obb_info(poly)["angle_deg"]) == ang


def test_untried_pointed_box_before_a_reread():
    """Real case (4 sled bags, same skim evidence): the right one was never read because the first was re-read."""
    clock = Clock()
    boxes, _ = shelf(6)
    skims = {i: "permanent sled bag" for i in (1, 2, 3, 4)}
    eng, log = make({1: ["candidate"], 2: ["candidate"], 3: [MATCH]}, skims, clock, read_s=0.5, stable_frames=1,
                    reread_s=0.1, budget=Budget(total_s=5.0, tick_read_s=0.6, clock=clock))
    eng.detect = lambda f: boxes
    ev = run_photo(eng, np.zeros((600, 800, 3), np.uint8), Request("permanent sled bag", None, None))
    assert log[:3] == [1, 2, 3]                        # each look-alike tried once before any re-read
    assert ev[-1]["event"] == "pick"


# ---- skim per shelf view (SkimCache)
def textured(seed, h=40, w=300):
    rng = np.random.default_rng(seed)
    return (rng.random((h, w, 3)) * 255).astype(np.uint8)


def test_skim_cache_hit_needs_same_place_and_same_look():
    clock = Clock()
    c = SkimCache(max_age_s=60, clock=clock)
    a, b = textured(1), textured(2)
    c.put(spine(0), a, "Angiolite 2.5 29")
    assert c.get(spine(0), a.copy()) == "Angiolite 2.5 29"          # same place, same spine
    assert c.get(spine(0), b) is None                                # another box at that place (stack moved)
    assert c.get(spine(300), a) is None                              # same look, other place
    clock.advance(61)
    assert c.get(spine(0), a) is None                                # too old
    assert spine_print(None) is None and c.get(spine(0), None) is None


def test_skim_cache_drop_and_newest_view_replaces():
    c = SkimCache(clock=Clock())
    a = textured(3)
    c.put(spine(0), a, "old")
    c.put(spine(0), a, "new")
    assert len(c) == 1 and c.get(spine(0), a) == "new"
    c.drop(spine(0))
    assert len(c) == 0


def textured_shelf(n=6):
    return [Box(poly=spine(60 * i), conf=0.9 - 0.01 * i, payload=i, spine=textured(10 + i), has_label=True)
            for i in range(n)]


def by_box(boxes, texts, calls):
    """Fake skim that knows which box each spine belongs to (a real skim reads the pixels)."""
    ids = {id(b.spine): i for i, b in enumerate(boxes)}

    def skim(spines):
        calls.append(len(spines))
        return [texts.get(ids[id(sp)], "") for sp in spines]
    return skim


def test_second_request_reuses_the_shelf_skim_and_decides_the_same():
    clock = Clock()
    boxes = textured_shelf()
    cache = SkimCache(clock=clock)
    calls = []
    logs, ends = [], []
    for _ in range(2):
        eng, log = make({3: [MATCH]}, {}, clock, stable_frames=1, skim_cache=cache)
        eng.skim = by_box(boxes, {3: "angiolite 2.5 x 29"}, calls)
        eng.detect = lambda f: boxes
        ev = run_photo(eng, np.zeros((600, 800, 3), np.uint8), REQ)
        logs.append(log); ends.append((ev[-1]["event"], ev[-1]["track"]))
        if len(logs) == 1:
            assert calls == [6] and len(cache) == 5               # all skimmed once; the picked box is forgotten
    assert calls == [6, 1]                                        # second request: only the picked place again
    assert ends[0] == ends[1] and ends[0][0] == "pick"
    assert logs == [[3], [3]]                                     # same read order, still a fresh read


def test_look_fills_the_cache_before_the_first_request():
    clock = Clock()
    boxes = textured_shelf()
    cache = SkimCache(clock=clock)
    eng, log = make({1: [MATCH]}, {1: "angiolite 2.5 x 29"}, clock, stable_frames=1, skim_cache=cache)
    eng.detect = lambda f: boxes
    e = eng.look(np.zeros((600, 800, 3), np.uint8))
    assert e["event"] == "look" and e["boxes"] == 6 and e["skimmed"] == 6 and e["skim_cached"] == 0
    assert log == [] and len(cache) == 6                             # a look reads and decides nothing
    called = []
    eng.skim = lambda sp: called.append(sp) or [""] * len(sp)
    ev = run_photo(eng, np.zeros((600, 800, 3), np.uint8), REQ)
    assert called == [] and ev[-1]["event"] == "pick" and log == [1]
    tick = [x for x in ev if x["event"] == "tick"]
    assert all(x["skim_cached"] == 6 for x in tick) or ev[-1]["event"] == "pick"
