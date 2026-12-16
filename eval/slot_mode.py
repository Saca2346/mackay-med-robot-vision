"""Location mode + verify one box, compared with the current reader on the same photos (16 Dec 2026, owner's request).

For a desktop with the kit set up; started by eval\\RUN_SLOT_MODE.bat (RUN_DESKTOP.md). Test data: eval\\data (team Drive).

Per request, on the same photo, in the same process (caches cleared before each mode):
  CURRENT   the reader as it runs today (owner defaults, final_1208.py): skim, focus, read, stop at the first PICK.
  SLOT      the request looked up in the shelf inventory (product + size, + printed date when asked) -> its slot -> the
            detected box at that slot -> THAT box read with the reader's own full read and rules (two sources, or the
            owner's text rule with the shelf-uniqueness check on the look's skim; dated request needs its date).
            MATCH -> PICK. Anything else -> fallback: the current reader on the whole shelf (time added).
            Not in the inventory -> "not on the shelf" at once, nothing read.
  LOCATION  the slot's box with no reading at all (what an OCR-free location mode would pick).
  MOVED     a box moved on the shelf (simulated): the slot points at the NEIGHBOUR box. What LOCATION picks (wrong by
            construction) and what SLOT's one-box verify decides there (must not be MATCH: that would be a wrong box).
The slot map: Task 3 = the shelf inventory (inventory_reference.csv) + the shelf positions of 29 Oct
(aipc/tasks/task3_positions.json; 6 slots no run verified are placed as Claude read them, --claude-slots 1, not owner
review); webcam sets = their left-to-right order (read by Claude from the calibration photo). In this data the map is
right by construction: a real shelf map must be kept up to date by the team (MOVED shows what happens when it is not).
Webcam sets: the first still of each take only, for both modes. Out: eval\\slot_out\\slot_mode.json + summary.md."""
import argparse
import csv
import json
import os
import statistics
import sys
import time

import cv2

T = None   # the reader module (aipc_tasks), set in main()
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def key_of(req):
    """product, diameter, length, expiry of a parsed request (the slot lookup key)."""
    return (req.product, req.diameter, req.length, req.expiry)


def same(a, b):
    return (a is None and b is None) or (a is not None and b is not None and abs(float(a) - float(b)) < 1e-6)


def lookup(inventory, req):
    """Box ids of the inventory rows that hold the requested product + size (+ the printed date when asked)."""
    out = []
    for box_id, (p, d, l, e) in inventory.items():
        if p != req.product:
            continue
        if req.diameter is not None and not (same(d, req.diameter) and same(l, req.length)):
            continue
        if req.expiry is not None and e != req.expiry:
            continue
        out.append(box_id)
    return out


def task3_inventory():
    import datetime as dt
    path = os.path.join(T.T3, "live_20261029_155853", "inventory_reference.csv")
    inv = {}
    for r in csv.DictReader(open(path, encoding="utf-8")):
        exp = dt.date.fromisoformat(r["expiry"]) if r.get("expiry") else None
        inv[r["box_id"]] = (r["product"], float(r["diameter"]) if r["diameter"] else None,
                            float(r["length"]) if r["length"] else None, exp)
    return inv


def text_unique(frame, groups, i, req):
    """The owner's text rule needs the product + size unique on the shelf: no OTHER box's skim (the look's text when the
    robot looked on arrival) shows the requested name and both size numbers (as aipc_tasks._text_unique)."""
    first = []
    for g in groups:
        c = T.variant_crops(frame, g) if len(T.VARIANTS) > 1 else T.prepare_crops(frame, g, T.cfg)
        first.append(c[0] if isinstance(c, list) else c)
    both = list(T.POOL.map(lambda j: T.skim_both_looked(groups[j], first[j], req), range(len(groups))))
    return not any(j != i and both[j][1] and both[j][0] >= 2 for j in range(len(groups)))


def verify_one(frame, groups, i, req):
    """One box, the reader's own full read and rules (date gate, text tag, rescue read inside T.full)."""
    crops = T.variant_crops(frame, groups[i]) if len(T.VARIANTS) > 1 else T.prepare_crops(frame, groups[i], T.cfg)
    d, reason = T.full(crops, req)
    if T.TEXT_ID and str(d) == "candidate" and str(reason).startswith(T.TEXT_TAG):
        if text_unique(frame, groups, i, req):
            d, reason = T.MATCH, T.TEXT_MATCH + reason[len(T.TEXT_TAG):]
    return str(d), str(reason)


def current(frame, groups, req, t0):
    pick, done, _ = T.read_all(frame, groups, req, t0)
    return (pick[0] if pick else None), (round(pick[1], 3) if pick else None), round(time.perf_counter() - t0, 3)


def run_set(name, items, slot_ids_of, inventory, looked_photo):
    """items: [{id, request, target, photo}]; slot_ids_of(groups) -> {detected index: box id}."""
    rows = []
    T.WEBCAM_FRAME = True
    looked = dict(T.look(cv2.imread(looked_photo))) if T.LOOK_ON else None
    for k, r in enumerate([items[0]] + items):                 # the first request once more as warm-up, not counted
        req = T.parse_request(r["request"])
        tgt = r["target"]
        # CURRENT
        T._CACHE.clear()
        t0 = time.perf_counter()
        frame = cv2.imread(r["photo"])
        groups = T.boxes(frame)
        t_det = time.perf_counter() - t0
        c_box, c_pick_s, c_end_s = current(frame, groups, req, t0)
        ids = slot_ids_of(groups)
        # SLOT (+ LOCATION)
        T._CACHE.clear()
        T._TEXTCTX.clear()
        t0 = time.perf_counter()
        frame = cv2.imread(r["photo"])
        groups = T.boxes(frame)
        ids = slot_ids_of(groups)
        slots = lookup(inventory, req)
        cands = [i for i in sorted(ids) if ids[i] in slots]
        loc_box = ids[cands[0]] if cands else None
        s_box, s_dec, fallback, verified = None, [], False, 0
        for i in cands:                                        # usually one; a dateless Sled Bag request: each slot
            d, why = verify_one(frame, groups, i, req)
            verified += 1
            s_dec.append([ids[i], d, why])
            if d == T.MATCH:
                s_box = i
                break
        s_verify_s = round(time.perf_counter() - t0, 3)
        if s_box is None and slots:                            # in the inventory, not verified at its slot
            fallback = True
            T._CACHE.clear()
            s_box, _, _ = current(frame, groups, req, t0)
        s_end_s = round(time.perf_counter() - t0, 3)
        # MOVED: the slot points at the neighbour box
        moved = None
        if cands:
            xs = sorted(range(len(groups)), key=lambda j: float(groups[j].box.poly[:, 0].mean()))
            p = xs.index(cands[0])
            nb = xs[p + 1] if p + 1 < len(xs) else xs[p - 1]
            T._CACHE.clear()
            T._TEXTCTX.clear()
            t1 = time.perf_counter()
            d, why = verify_one(frame, groups, nb, req)
            moved = {"neighbour": ids.get(nb), "location_picks_wrong_box": ids.get(nb) != tgt,
                     "verify": d, "reason": why[:200], "verify_s": round(time.perf_counter() - t1, 3),
                     "verify_wrong_match": d == T.MATCH and ids.get(nb) != tgt}
        if k == 0:
            continue
        row = {"id": r["id"], "request": r["request"], "target": tgt, "boxes": len(groups), "detect_s": round(t_det, 3),
               "current": {"pick": ids.get(c_box) if c_box is not None else None, "pick_s": c_pick_s, "end_s": c_end_s,
                           "right": (ids.get(c_box) == tgt) if c_box is not None else (tgt is None)},
               "slot": {"slots": slots, "slot_found_on_photo": bool(cands), "boxes_verified": verified,
                        "decisions": s_dec, "fallback": fallback,
                        "pick": ids.get(s_box) if s_box is not None else None,
                        "pick_s": s_end_s if s_box is not None else None, "verify_s": s_verify_s, "end_s": s_end_s,
                        "right": (ids.get(s_box) == tgt) if s_box is not None else (tgt is None)},
               "location_only": {"pick": loc_box, "right": loc_box == tgt},
               "moved": moved}
        rows.append(row)
        print(name, r["id"], r["request"], "| current", row["current"]["pick"], c_pick_s, "| slot", row["slot"]["pick"],
              row["slot"]["pick_s"], "fallback" if fallback else "", "| moved:", moved and moved["verify"], flush=True)
    return {"set": name, "look": looked, "rows": rows}


def summarize(sets):
    lines = ["# Location mode + verify one box vs the current reader", "",
             "Same photos, same process, caches cleared before each mode. Times in seconds from reading the photo.", "",
             "| Set | Mode | Right / asked | Wrong box | Median PICK s | Max PICK s | PICK < 2 s | Fallback |",
             "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    allrows = [r for s in sets for r in s["rows"]]
    groups = [(s["set"], s["rows"]) for s in sets] + [("all", allrows)]
    for name, rows in groups:
        for mode in ("current", "slot", "location_only"):
            right = sum(1 for r in rows if r[mode]["right"])
            wrong = sum(1 for r in rows if r[mode]["pick"] is not None and r[mode]["pick"] != r["target"])
            ts = [r[mode]["pick_s"] for r in rows if mode != "location_only" and r[mode]["pick"] is not None
                  and r[mode]["pick"] == r["target"]]
            fb = sum(1 for r in rows if mode == "slot" and r["slot"]["fallback"])
            lines.append(f"| {name} | {mode} | {right} / {len(rows)} | {wrong} | "
                         f"{statistics.median(ts):.2f} | {max(ts):.2f} | {sum(t < 2 for t in ts)} | {fb if mode == 'slot' else ''} |"
                         if ts else f"| {name} | {mode} | {right} / {len(rows)} | {wrong} | - | - | - | {fb if mode == 'slot' else ''} |")
    mv = [r["moved"] for r in allrows if r["moved"]]
    lines += ["", f"MOVED (box moved, the map points at the neighbour), {len(mv)} requests: location only picks the wrong "
              f"box {sum(m['location_picks_wrong_box'] for m in mv)} times; the one-box verify says MATCH on the wrong box "
              f"{sum(m['verify_wrong_match'] for m in mv)} times (must be 0), refuses it {sum(m['verify'] != 'match' for m in mv)} "
              f"times (then the fallback reads the whole shelf).", "",
              "LOCATION is right here because the map is right by construction (inventory and positions of the same day); "
              "its risk is a shelf that changed (MOVED). Absent products: SLOT answers from the inventory without reading."]
    return "\n".join(lines)


def main():
    global T
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default=REPO)
    ap.add_argument("--livesets", required=True, help="folder with box20_multi, box12_multi, box10close_multi")
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="auto")
    a = ap.parse_args()
    out = os.path.abspath(a.out)
    os.makedirs(out, exist_ok=True)
    sys.path.insert(0, os.path.join(a.repo, "kit"))
    from vision_api import Vision
    V = Vision(device=a.device, tag="slot_mode")
    T = V.T
    T.opts["--claude-slots"] = "1"                 # the 6 slots no run verified: Claude's reading (see docstring)
    sets = []
    # Task 3: 41 requests, each on the first still of its own take
    reqs = T.task3_requests()
    look_photo = next(r for r in reqs if not r["target"])["photo"]
    sets.append(run_set("task3", reqs, T.shelf_ids, task3_inventory(), look_photo))
    # 3 webcam sets: the k-th detected box from the left = the k-th of order_left_to_right (only when the count matches)
    for s in ("box20_multi", "box12_multi", "box10close_multi"):
        d = os.path.join(os.path.abspath(a.livesets), s)
        js = json.load(open(os.path.join(d, "set.json")))
        order = js["order_left_to_right"]

        def ids_of(groups, order=order):
            xs = sorted(range(len(groups)), key=lambda i: float(groups[i].box.poly[:, 0].mean()))
            return {i: order[j] for j, i in enumerate(xs)} if len(groups) == len(order) else {i: "?" for i in xs}
        items = [{"id": r["id"], "request": r["request"], "target": r["target"],
                  "photo": os.path.join(d, (r.get("photos") or [r["photo"]])[0])} for r in js["requests"]]
        inv = {r["target"]: key_of(T.parse_request(r["request"])) for r in js["requests"] if r["target"]}
        sets.append(run_set(s, items, ids_of, inv, items[0]["photo"]))
    json.dump({"sets": sets}, open(os.path.join(out, "slot_mode.json"), "w"), indent=1, default=str)
    md = summarize(sets)
    open(os.path.join(out, "summary.md"), "w", encoding="utf-8").write(md + "\n")
    print("\n" + md)
    V.close()


if __name__ == "__main__":   # Windows: the OCR worker processes re-import this file; nothing may run then
    main()
