"""10 Dec 2026 (owner): slow-motion process videos for Task 3 (41 requests), Tasks 1-2 and Leo's Drive photos; env
PV_EXTRA adds reader flags (e.g. "--focus 2"), PV_TAG names the output. Based on process_video_1209.py (9 Dec):
9 Dec 2026 (owner): Task 3 process video, all 41 requests, in the dashboard style of 2_proses_leo_drive_dashboard.mp4 but
SLOWER and with the way the model works shown as pictures (no narration).

Each request is run for real first (final flags + --stop-at-pick 1 + --claude-slots 1, 12 OCR processes), nothing drawn while the
clock runs. The video is then rendered from that run's own log in slow motion: real time x SLOW, and each explaining stage
(DETECT, CROP, ORDER) at least a minimum number of seconds so it can be followed. The clock on screen is always REAL time.
  DETECT  the detector's rotated boxes appear one by one (blue), with a scan line
  CROP    every box is cut out and straightened: a tile board fills (one tile per box)
  ORDER   the look's skim text is matched with the request: tiles re-sort, the first K (top-k) are the ones read first
  READ    tiles turn pink while their OCR runs (12 processes at once) and take their decision colour when it ends
  DECIDE  first MATCH (two independent sources) -> green outline + the brand / detail / barcode crops
  OCR_ALGO=HEURISTIC PYTHONPATH=../pylib ~/trse_venv/bin/python process_video_1210.py task3|tasks|leo [SLOW] [N_REQUESTS]
  -> out/pv1210/<mode>_slow<PV_TAG>.mp4, _events.jsonl, _results.json
"""
import json
import math
import os
import subprocess
import sys
import time

from final_1208 import FINAL_FLAGS  # noqa: E402

W, H, FPS = 1280, 720, 25
BG, PANEL, LINE = (29, 24, 21), (38, 32, 28), (70, 62, 56)
WHITE, GREY, GREEN, PINK, BLUE, AMBER = (235, 235, 235), (150, 150, 150), (60, 210, 60), (170, 90, 230), (230, 170, 80), (120, 170, 255)
STAGES = ("LOOK", "DETECT", "CROP", "ORDER", "READ", "DECIDE")
CARDS = {"LOOK": ("skim the shelf", "before the request"), "DETECT": ("YOLO26s-OBB x2 views", "rotated boxes"),
         "CROP": ("cut out + straighten", "one strip per box"), "ORDER": ("skim vs request", "likely boxes first"),
         "READ": ("OCR, 12 processes", "size + REF + date"), "DECIDE": ("2 independent sources", "-> MATCH = PICK")}
MIN_VD = {"DETECT": 1.6, "CROP": 1.4, "ORDER": 1.4, "READ": 1.8, "DECIDE": 1.4}


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "task3"
    slow = float(sys.argv[2]) if len(sys.argv) > 2 else 4.0
    limit = int(sys.argv[3]) if len(sys.argv) > 3 else 0
    extra = os.environ.get("PV_EXTRA", "")
    outname = f"{mode}_slow{os.environ.get('PV_TAG', '')}"
    here = os.path.dirname(os.path.abspath(__file__))
    sys.argv = ["aipc_main.py", "pv"] + (FINAL_FLAGS + " --stop-at-pick 1 --claude-slots 1 --tag pv1210 " + extra).split()
    import cv2
    import numpy as np
    import aipc_tasks as T
    F = cv2.FONT_HERSHEY_SIMPLEX
    out_dir = os.path.join(here, "out", "pv1210")
    os.makedirs(out_dir, exist_ok=True)
    procs = T.opts["--procs"]
    focus = int(T.opts["--focus"])

    if mode == "task3":
        reqs = [dict(r, webcam=True) for r in T.task3_requests()]
        shelf_look = next(r for r in reqs if r["id"] == "N01")["photo"]
        for r in reqs:
            r["look_photo"], r["look_src"] = shelf_look, "N01, another take"
    elif mode == "tasks":                    # expected boxes: requests.csv of the kit (AI PC result, every run)
        reqs = [dict(id=i, request=T.SETS[k][1], photo=T.SETS[k][0], target=b, webcam=False, look_photo=T.SETS[k][0],
                     look_src="this photo") for i, k, b in (("Task 1 Drive", "t1_drive", 1), ("Task 1 mentor", "t1_orig", 4),
                                                            ("Task 2 Drive", "t2_drive", 17))]
    else:                                     # Leo's Drive photos: the requests the Drive run chose (lk_drive_1, 8 Dec)
        d = json.load(open(os.path.join(here, "out", "lk_drive_1", "drive.json")))
        base = os.path.join(T.C, "results/drive_photos_20261029/src_photos/main")
        rows = sorted((r for r in d["rows"] if r.get("chosen") and r["chosen"].get("pick_s")), key=lambda r: r["chosen"]["pick_s"])
        reqs = [dict(id=r["photo"][:-4], request=r["chosen"]["request"], photo=os.path.join(base, r["photo"]), target=None,
                     webcam=False, look_photo=os.path.join(base, r["photo"]), look_src="this photo") for r in rows]
    if os.environ.get("PV_IDS"):                   # PV_IDS="K11,K14": only these requests, in this order
        want = os.environ["PV_IDS"].split(",")
        reqs = [r for w in want for r in reqs if r["id"] == w]
    if limit:
        reqs = reqs[:limit]
    n_req = len(reqs)

    ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}",
                           "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-preset", "veryfast", "-crf", "24",
                           "-pix_fmt", "yuv420p", os.path.join(out_dir, outname + ".mp4")], stdin=subprocess.PIPE)
    evlog = open(os.path.join(out_dir, outname + "_events.jsonl"), "w")

    def put(img, n=1):
        for _ in range(n):
            ff.stdin.write(img.tobytes())

    def text(img, s, xy, sc=0.5, col=WHITE, th=1):
        cv2.putText(img, s, xy, F, sc, col, th, cv2.LINE_AA)

    def panel(img, x, y, w, h, title, col=(120, 200, 255)):
        cv2.rectangle(img, (x, y), (x + w, y + h), PANEL, -1)
        cv2.rectangle(img, (x, y), (x + w, y + h), LINE, 1)
        text(img, title, (x + 10, y + 20), 0.48, col)

    def card_screen(lines, hold):
        img = np.full((H, W, 3), BG, np.uint8)
        y = 150
        for s, sc, col, th in lines:
            text(img, s, (80, y), sc, col, th)
            y += int(46 * sc / 0.6) + 8
        put(img, int(hold * FPS))

    # warm-up (the first call builds the GPU kernels), not in the video
    T.WEBCAM_FRAME = reqs[0]["webcam"]
    f0 = cv2.imread(reqs[0]["photo"])
    T._CACHE.clear()
    T.read_all(f0, T.boxes(f0), T.parse_request(reqs[0]["request"]), time.perf_counter())
    time.sleep(2.0)
    topk = int(T.TOPK) or 6
    looked = {}
    intro = {"task3": (f"Task 3 - shelf of 20 boxes, {n_req} requests", "20 requests ask for a box that is on the shelf, 21 for a product that is NOT on it."),
             "tasks": ("Tasks 1 and 2 - one request per photo", "Task 1 Drive photo, Task 1 mentor's photo, Task 2 Drive photo (33 boxes)."),
             "leo": (f"Leo's Drive photos - {n_req} requests", "One product in many sizes per photo, 10-35 boxes.")}[mode]
    fmode = (f"FOCUS: only the boxes the skim points at + {focus} others are read; the rest of the shelf is skipped."
             if focus >= 0 else "The skim's first boxes are read first; reading stops at the PICK.")
    card_screen([(intro[0], 1.1, WHITE, 2), (intro[1], 0.6, GREY, 1),
                 (f"Every request runs for real on the AI PC (GPU, {procs} OCR processes); the video replays it in slow motion.", 0.6, GREY, 1),
                 (fmode, 0.6, AMBER, 1),
                 *([("TEXT RULE (owner, 10 Dec): product + size read in full and unique on the shelf = identity (no barcode / LOT / REF needed).", 0.55, GREEN, 1)]
                   if T.TEXT_ID else []),
                 (f"Slow motion x{slow:g}; DETECT / CROP / ORDER are held longer so each step can be seen. The clock is REAL time.", 0.6, GREY, 1),
                 ("", 0.5, GREY, 1),
                 ("LOOK    skim the whole shelf before the request", 0.62, AMBER, 1),
                 ("DETECT  the detector draws a rotated box around every medicine box", 0.62, BLUE, 1),
                 ("CROP    every box is cut out and straightened into a strip", 0.62, WHITE, 1),
                 ("ORDER   the skim text is matched with the request: likely boxes first", 0.62, PINK, 1),
                 ("READ    OCR reads the strips (pink = reading), colour = decision", 0.62, PINK, 1),
                 ("DECIDE  the first box with TWO independent sources is the PICK (green)", 0.62, GREEN, 1)], 5.5)

    tally = {"shelf_ok": 0, "shelf": 0, "absent_ok": 0, "absent": 0}
    results = []
    for k, rq in enumerate(reqs):
        rtext, photo, target = rq["request"], rq["photo"], rq["target"]
        title = f"{'Task 3 - ' if mode == 'task3' else ''}{rq['id'][:40]}  ({k + 1}/{n_req})"
        T.WEBCAM_FRAME = rq["webcam"]
        if rq["look_photo"] not in looked:        # the look happens before the request (robot positioning), not timed
            info_ = T.look(cv2.imread(rq["look_photo"]))
            looked[rq["look_photo"]] = (info_, [(e[0], e[2]) for e in T.LOOK], list(T.LOOK))
        shelf_info, look_texts, entries = looked[rq["look_photo"]]
        T.LOOK[:] = entries                       # this photo's look (another photo's look may have been taken since)
        print("look", rq["look_photo"][-40:], shelf_info, flush=True)
        T._CACHE.clear()
        T.SNAPPED.clear()
        req = T.parse_request(rtext)
        # ---------------- the timed run (nothing drawn)
        t0 = time.perf_counter()
        frame = cv2.imread(photo)
        t_read = time.perf_counter() - t0
        groups = T.boxes(frame)
        t_det = time.perf_counter() - t0
        pick, done, t_skim = T.read_all(frame, groups, req, t0)
        t_end = time.perf_counter() - t0
        st = dict(T.STAGE)
        ids = T.shelf_ids(groups) if mode == "task3" else {i: f"box {i}" for i in range(len(groups))}
        # ---------------- after the clock: crops for the panels, then the video from the log
        parts = []
        if pick:
            infoc = T.save_parts(f"pv_{outname}_{k + 1}", pick)        # 10 Dec: own key per video (no stale crops)
            dd = os.path.join(T.OUT, infoc["crops"]["dir"]) if infoc else ""
            for name in ("brand", "detail", "barcode"):
                p = os.path.join(dd, name + ".png")
                if dd and os.path.exists(p):
                    parts.append((name, cv2.imread(p)))
        reads = sorted(done, key=lambda x: x[2])
        n_box = len(groups)
        crop_img = {}
        for i in range(n_box):
            c = T.prepare_crops(frame, groups[i], T.cfg)[1]
            if c is not None:
                crop_img[i] = cv2.rotate(c, cv2.ROTATE_90_COUNTERCLOCKWISE) if c.shape[0] > c.shape[1] else c
        order = st.get("order") or list(range(n_box))
        hits, names = st.get("hits") or [0] * n_box, st.get("name_seen") or [0] * n_box
        by_x = sorted(range(n_box), key=lambda i: float(groups[i].box.poly[:, 0].mean()))
        rank = {b: r for r, b in enumerate(order)}
        rest_at = st.get("top_k_rest_at")
        pick_id = ids.get(pick[0]) if pick else None
        if mode == "task3":
            ok = (pick_id == target) if target else (pick is None)
        elif mode == "tasks":
            ok = pick is not None and pick[0] == target
            target = f"box {target}"
        else:
            ok = pick is not None                  # no box-level truth for Leo's photos: a PICK is counted, not scored
        tally["shelf" if target else "absent"] += 1
        tally["shelf_ok" if target else "absent_ok"] += int(ok)
        skipped = set(range(n_box)) - set(st["focus_list"]) if "focus_list" in st else set()   # never read (--focus)
        res_row = {"id": rq["id"], "request": rtext, "target": target, "pick_box": pick[0] if pick else None, "pick_id": pick_id,
                   "pick_s": round(pick[1], 3) if pick else None, "boxes": n_box, "ok": ok, "end_s": round(t_end, 3),
                   "reads": len(done), "skipped": len(st.get("focus_list") and set(range(len(groups))) - set(st["focus_list"]) or [])}
        results.append(res_row)
        ms = lambda s: int(round(s * 1000))  # noqa: E731
        ev = [(-2, {"t": -1, "event": "look", "boxes": shelf_info["boxes"], "look_ms": ms(shelf_info["look_s"]), "from": rq["look_src"]}),
              (0.0, {"t": 0, "event": "request", "request": rtext}),
              (t_read, {"t": ms(t_read), "event": "photo_read"}),
              (t_det, {"t": ms(t_det), "event": "detect", "boxes": n_box, "views": 2})]
        t_crop = t_det + (st.get("crop_s") or 0)
        ev.append((t_crop, {"t": ms(t_crop), "event": "crops", "boxes": n_box}))
        if t_skim is not None:
            ev.append((t_skim, {"t": ms(t_skim), "event": "order", "first": order[:topk], "look_reused": st.get("look_hit")}))
        for i, dd_, t, why in reads:
            ev.append((t, {"t": ms(t), "event": "read", "box": i, "decision": str(dd_), "reason": (why or "")[:60]}))
        if pick:
            ev.append((pick[1], {"t": ms(pick[1]), "event": "pick", "box": pick[0], "shelf_id": pick_id,
                                 "outline_ms": ms(st.get("snap_s") or 0), "crops_ms": ms(st.get("crops_s") or 0)}))
            if st.get("stopped_at_pick"):
                ev.append((pick[1], {"t": ms(pick[1]), "event": "stop", "reads_dropped": st["stopped_at_pick"]}))
        else:
            ev.append((t_end, {"t": ms(t_end), "event": "none", "reason": "no box with two sources"}))
        ev.sort(key=lambda x: x[0])
        for _, e in ev:
            evlog.write(json.dumps({"request": rtext, "photo": os.path.basename(photo), **e}) + "\n")
        evlog.flush()
        print(f"[{k + 1}/{n_req}] {rq['id']} | {rtext} | " + (f"PICK box {pick[0]} ({pick_id}) {pick[1]:.3f} s" if pick else "none")
              + f" | {n_box} boxes | " + ("ok" if ok else "NOT OK"), flush=True)

        # ---------------- video time map: real time -> video seconds (slow motion, stages held at least MIN_VD)
        end_r = pick[1] if pick else t_end
        b1 = t_det
        b2 = max(b1, t_crop)
        b3 = max(b2, t_skim if t_skim is not None else b2)
        b4 = max(b3, end_r)
        segs = []
        for name, r0, r1 in (("DETECT", 0.0, b1), ("CROP", b1, b2), ("ORDER", b2, b3), ("READ", b3, b4), ("DECIDE", b4, b4)):
            segs.append((name, r0, r1, max((r1 - r0) * slow, MIN_VD[name] * max(1.0, slow / 4))))

        def locate(v):
            acc = 0.0
            for name, r0, r1, vd in segs:
                if v < acc + vd:
                    f = (v - acc) / vd
                    return name, r0 + f * (r1 - r0), f
                acc += vd
            return "DECIDE", b4, 1.0

        run_len = sum(s[3] for s in segs)

        # photo layout
        s = min(600 / frame.shape[1], 336 / frame.shape[0])
        ph = cv2.resize(frame, (int(frame.shape[1] * s), int(frame.shape[0] * s)), interpolation=cv2.INTER_AREA)
        px, py = 12 + (600 - ph.shape[1]) // 2, 66
        polys = [np.int32(np.rint(np.float32(g.box.poly) * s + [px, py])) for g in groups]
        pick_poly = np.int32(np.rint(np.float32(T.SNAPPED.get(pick[0], groups[pick[0]].box.poly)) * s + [px, py])) if pick else None
        # tile board
        cols = 4
        rows_n = max(1, math.ceil(n_box / cols))
        tw, th_ = 148, min(44, int(204 / rows_n))
        tile_im = {}
        for i, c in crop_img.items():
            sc = min((tw - 6) / c.shape[1], (th_ - 15) / c.shape[0])
            tile_im[i] = cv2.resize(c, (max(1, int(c.shape[1] * sc)), max(1, int(c.shape[0] * sc))), interpolation=cv2.INTER_AREA)
        dec_of = {i: (str(d), t, why) for i, d, t, why in reads}

        def tile_state(i, now, stage):
            if i in skipped and stage in ("ORDER", "READ", "DECIDE"):
                return "skipped"
            if stage in ("DETECT", "CROP", "ORDER", "LOOK"):
                return "idle"
            if i in dec_of and dec_of[i][1] <= now:
                d = dec_of[i][0]
                return "match" if d == "match" else "one" if d in ("needs_confirmation", "candidate") else "no"
            start = t_skim if (rank[i] < topk and t_skim is not None) else rest_at
            if start is None:                       # the rest was never started: the PICK came first (--stop-at-pick)
                return "dropped" if (pick and now >= pick[1]) else "queued"
            return "reading" if now >= start else "queued"

        def render(v, phase, fl=0.0):
            img = np.full((H, W, 3), BG, np.uint8)
            if phase == "look":
                stage, now, f = "LOOK", 0.0, fl
            elif phase == "end":
                stage, now, f = "DECIDE", b4, 1.0
            else:
                stage, now, f = locate(v)
            # header
            text(img, "REQUEST", (14, 20), 0.42, GREY)
            text(img, rtext, (14, 48), 0.72, WHITE, 2)
            text(img, title, (360, 20), 0.42, GREY)
            text(img, "blue = detector box   pink = being read   green = PICK", (360, 36), 0.36, GREY)
            text(img, f"slow motion x{slow:g}  |  clock = real time", (360, 52), 0.36, AMBER)
            if mode == "task3":
                text(img, f"so far: shelf {sum(1 for r in results[:k] if r['target'] and r['ok'])}/{sum(1 for r in results[:k] if r['target'])}"
                          f"  absent {sum(1 for r in results[:k] if not r['target'] and r['ok'])}/{sum(1 for r in results[:k] if not r['target'])}",
                     (360, 66 - 2), 0.36, GREY)
            else:
                text(img, f"so far: PICK {sum(1 for r in results[:k] if r['pick_box'] is not None)}/{k}", (360, 66 - 2), 0.36, GREY)
            img[py:py + ph.shape[0], px:px + ph.shape[1]] = ph
            last = [e for t, e in ev if 0 <= t <= now and e["event"] == "read"]
            # ---- photo overlays
            if stage == "DETECT" and phase == "run":
                shown = by_x[:max(0, int(f * n_box + 0.999))]
                xs = px + int(f * ph.shape[1])
                cv2.line(img, (xs, py), (xs, py + ph.shape[0]), (80, 200, 255), 1, cv2.LINE_AA)
                for i in shown:
                    cv2.polylines(img, [polys[i]], True, BLUE, 1, cv2.LINE_AA)
            if stage == "CROP" and phase == "run":
                for i in range(n_box):
                    cv2.polylines(img, [polys[i]], True, BLUE, 1, cv2.LINE_AA)
            if stage == "ORDER" and phase == "run":
                for r_, i in enumerate(order[:topk]):
                    c = polys[i].mean(axis=0).astype(int)
                    cv2.circle(img, tuple(c), 9, PINK, -1, cv2.LINE_AA)
                    text(img, str(r_ + 1), (c[0] - 4, c[1] + 4), 0.38, (20, 20, 20), 1)
            if stage in ("READ", "DECIDE") and phase in ("run", "end"):
                if last and not (pick and now >= pick[1]):
                    q = polys[last[-1]["box"]]
                    cv2.polylines(img, [q], True, PINK, 2, cv2.LINE_AA)
            if pick and now >= pick[1] and phase in ("run", "end"):
                cv2.polylines(img, [pick_poly], True, GREEN, 3, cv2.LINE_AA)
            # ---- stage cards under the photo
            for j, name in enumerate(STAGES):
                x = 12 + j * 101
                on = name == stage
                cv2.rectangle(img, (x, 408), (x + 96, 466), (200, 150, 60) if on else PANEL, -1)
                cv2.rectangle(img, (x, 408), (x + 96, 466), LINE, 1)
                text(img, name, (x + 6, 424), 0.44, (20, 20, 20) if on else WHITE, 1)
                a, b = CARDS[name]
                text(img, a, (x + 6, 440), 0.3, (20, 20, 20) if on else GREY)
                text(img, b, (x + 6, 453), 0.3, (20, 20, 20) if on else GREY)
            # ---- tile board
            ttl = {"LOOK": "BOXES", "DETECT": "BOXES  (waiting for the detector)", "CROP": "CROPS  one straightened strip per box",
                   "ORDER": (f"FOCUS  only the {n_box - len(skipped)} boxes the skim points at (+{focus}) will be read" if focus >= 0
                             else f"ORDER  tiles sorted by the skim: the first {topk} are read first"),
                   "READ": f"READ  {topk} first, the rest after   (pink = OCR running)", "DECIDE": "DECIDE  first box with two sources"}[stage]
            panel(img, 12, 472, 600, 240, ttl)
            seq = by_x if stage in ("LOOK", "DETECT", "CROP") else order
            n_show = 0 if stage in ("LOOK", "DETECT") else (int(f * n_box + 0.999) if stage == "CROP" else n_box)
            for pos, i in enumerate(seq[:n_show]):
                cx, cy = 18 + (pos % cols) * (tw + 1), 496 + (pos // cols) * (th_ + 1)
                stt = tile_state(i, now, stage) if stage in ("ORDER", "READ", "DECIDE") else "idle"
                bcol = {"idle": LINE, "reading": PINK, "match": GREEN, "one": AMBER, "no": (110, 110, 110), "dropped": (60, 55, 50), "queued": (95, 85, 80), "skipped": (48, 42, 38)}[stt]
                cv2.rectangle(img, (cx, cy), (cx + tw - 2, cy + th_ - 2), (20, 18, 16), -1)
                thick = 2 if stt in ("reading", "match") else 1
                if stage != "CROP" and rank[i] < topk and stage in ("ORDER", "READ", "DECIDE") and stt == "idle":
                    bcol, thick = (140, 90, 190), 1
                cv2.rectangle(img, (cx, cy), (cx + tw - 2, cy + th_ - 2), bcol, thick)
                ti = tile_im.get(i)
                if ti is not None:
                    img[cy + 2:cy + 2 + ti.shape[0], cx + 3:cx + 3 + ti.shape[1]] = ti if stt != "skipped" else (ti * 0.3).astype(np.uint8)
                lab = f"#{rank[i] + 1}  box {i}" if stage not in ("CROP",) else f"box {i}"
                text(img, lab, (cx + 4, cy + th_ - 5), 0.3, WHITE if stt != "dropped" else GREY)
                if stt in ("match", "one", "no", "reading", "dropped", "queued", "skipped"):
                    text(img, {"match": "MATCH", "one": "1 source", "no": "no", "reading": "reading", "dropped": "stopped", "queued": "queued",
                               "skipped": "not read"}[stt],
                         (cx + tw - 56, cy + th_ - 5), 0.3, bcol if stt not in ("no", "queued", "skipped") else GREY)
            # ---- right side
            rx = 630
            tt = "look" if phase == "look" else f"{min(max(0.0, now), end_r):.3f} s"
            text(img, "t (real)", (rx + 262, 20), 0.42, GREY)
            text(img, tt, (rx + 255, 52), 0.8, WHITE, 2)
            text(img, f"{n_box} boxes | OCR GPU x{procs} | YOLO26s-OBB x2" + (f" | focus +{focus}" if focus >= 0 else ""), (rx, 20), 0.42, GREY)
            for j, name in enumerate(STAGES):
                x = rx + 400 + (j % 3) * 82
                y = 10 + (j // 3) * 26
                on = name == stage
                cv2.rectangle(img, (x, y), (x + 76, y + 22), (200, 150, 60) if on else PANEL, -1)
                cv2.rectangle(img, (x, y), (x + 76, y + 22), LINE, 1)
                text(img, name, (x + 8, y + 16), 0.42, (20, 20, 20) if on else GREY)
            ordered = stage in ("ORDER", "READ", "DECIDE")
            panel(img, rx, 66, 640, 176, (f"ORDER  skim text of each box vs the request (look {shelf_info['look_s'] * 1000:.0f} ms, before the request)"
                                          if ordered else f"SKIM  the look read every box before the request ({shelf_info['look_s'] * 1000:.0f} ms)"))
            if not ordered:
                lt = sorted(look_texts, key=lambda e: float(e[0][:, 0].mean()))
                n_l = len(lt) if stage != "LOOK" else int(f * len(lt) + 0.999)
                for j, (_, txt) in enumerate(lt[:n_l][:12]):
                    text(img, f"{j + 1:>2}", (rx + 10, 100 + j * 12), 0.36, GREY)
                    text(img, txt[:78], (rx + 40, 100 + j * 12), 0.36, (205, 205, 205))
            else:
                for j, i in enumerate(order[:12]):
                    p = np.float32(groups[i].box.poly)
                    best = max(look_texts, key=lambda e: T._poly_iou(p, e[0]), default=None)
                    txt = best[1] if best is not None and T._poly_iou(p, best[0]) >= 0.6 else ""
                    hit = bool(hits[i]) or bool(names[i])
                    y = 100 + j * 12
                    text(img, f"{j + 1:>2}. box {i:>2}", (rx + 10, y), 0.36, GREEN if hit else GREY)
                    text(img, txt[:70], (rx + 110, y), 0.36, PINK if hit else (205, 205, 205))
                if topk <= 12:
                    cv2.line(img, (rx + 6, 100 + topk * 12 - 9), (rx + 630, 100 + topk * 12 - 9), (140, 90, 190), 1)
            panel(img, rx, 250, 640, 132, "READ")
            if last and stage in ("READ", "DECIDE"):
                e = last[-1]
                bi = crop_img.get(e["box"])
                dec = e["decision"]
                col = GREEN if dec == "match" else AMBER if dec in ("needs_confirmation", "candidate") else GREY
                text(img, f"box #{e['box']}   t={e['t']} ms   {dec}", (rx + 70, 270), 0.45, col)
                text(img, e.get("reason", "")[:70], (rx + 10, 372), 0.34, GREY)
                if bi is not None:
                    sc = min(600 / bi.shape[1], 70 / bi.shape[0])
                    r = cv2.resize(bi, (max(1, int(bi.shape[1] * sc)), max(1, int(bi.shape[0] * sc))), interpolation=cv2.INTER_AREA)
                    img[292:292 + r.shape[0], rx + 10:rx + 10 + r.shape[1]] = r
                    text(img, f"input {bi.shape[1]}x{bi.shape[0]}", (rx + 470, 270), 0.4, GREY)
            done_ = pick is not None and now >= pick[1] and phase in ("run", "end")
            panel(img, rx, 390, 640, 200 if done_ else 320, "events.jsonl")
            shown = [e for t, e in ev if t < 0 or (phase in ("run", "end") and t <= now)]
            for j, e in enumerate(shown[-(12 if done_ else 21):]):
                col = GREEN if e["event"] == "pick" else AMBER if e["event"] == "look" else (200, 200, 200)
                text(img, json.dumps(e)[:96], (rx + 8, 430 + j * 13), 0.33, col)
            if done_ and parts:
                for j, (name, im) in enumerate(parts[:3]):
                    x = rx + j * 212
                    text(img, name, (x + 4, 612), 0.38, GREEN)
                    sc = min(200 / im.shape[1], 80 / im.shape[0])
                    r = cv2.resize(im, (max(1, int(im.shape[1] * sc)), max(1, int(im.shape[0] * sc))), interpolation=cv2.INTER_AREA)
                    img[620:620 + r.shape[0], x + 4:x + 4 + r.shape[1]] = r
            if phase == "end":
                nread = len(reads)
                if pick:
                    rule = " [text rule]" if any(str(r_).startswith("text: product + size") for i_, d_, t_, r_ in reads if i_ == pick[0]) else ""
                    msg = f"PICK {pick_id}{rule}  {pick[1]:.2f} s  ({nread} read)" + ((f"  expected {target}  OK" if ok else f"  expected {target}  WRONG") if target else "")
                elif mode == "task3":
                    msg = f"no box verified ({t_end:.2f} s, {nread} read) " + ("- not on the shelf: OK" if ok else f"- expected {target}: one source only")
                else:
                    msg = f"no box verified ({t_end:.2f} s, {nread} read)"
                text(img, msg, (630, 706), 0.6, GREEN if ok else (90, 90, 240), 2)
            return img

        put(render(0, "look", 0.0), 1)
        n_look = int((3.0 if k == 0 else 1.6) * FPS)
        for q in range(n_look):
            put(render(0, "look", q / max(1, n_look - 1)))
        for q in range(int(run_len * FPS) + 1):
            put(render(q / FPS, "run"))
        put(render(0, "end"), int(3.2 * max(1.0, slow / 4) * FPS))
    # closing card
    picks_ = [r["pick_s"] for r in results if r["pick_s"]]
    med_ = sorted(picks_)[len(picks_) // 2] if picks_ else 0
    reads_ = sum(r["reads"] for r in results)
    common = [(f"OCR box reads in total: {reads_} for {n_req} requests ({reads_ / max(1, n_req):.1f} per request)"
               + (f"; boxes never read (focus): {sum(r['skipped'] for r in results)}" if focus >= 0 else ""), 0.6, GREY, 1),
              ("Nothing is painted: every number and box in this video is from the run.", 0.6, GREY, 1)]
    if mode == "task3":
        lines = [("Task 3 - result of this run", 1.1, WHITE, 2), (f"requests: {n_req}", 0.7, GREY, 1),
                 (f"shelf requests: PICK on the right box {tally['shelf_ok']} of {tally['shelf']}", 0.8, GREEN, 1),
                 (f"absent products: no PICK (correct) {tally['absent_ok']} of {tally['absent']}", 0.8, GREEN, 1),
                 (f"shelf boxes without PICK: {tally['shelf'] - tally['shelf_ok']} (only one source could be read: the two-source rule gives no PICK)", 0.6, AMBER, 1)]
    elif mode == "tasks":
        lines = [("Tasks 1 and 2 - result of this run", 1.1, WHITE, 2),
                 (f"PICK on the expected box: {tally['shelf_ok']} of {tally['shelf']}", 0.8, GREEN, 1)]
    else:
        lines = [("Leo's Drive photos - result of this run", 1.1, WHITE, 2),
                 (f"PICK (two sources) on {tally['absent_ok']} of {n_req} photos; no box-level truth for these photos", 0.8, GREEN, 1)]
    lines.append((f"time to PICK: median {med_:.2f} s, max {max(picks_) if picks_ else 0:.2f} s", 0.7, GREY, 1))
    card_screen(lines + common, 6.5)
    evlog.close()
    json.dump({"mode": mode, "slow": slow, "extra": extra, "procs": procs, "focus": focus, "tally": tally, "rows": results}, open(os.path.join(out_dir, outname + "_results.json"), "w"), indent=1)
    ff.stdin.close()
    ff.wait()
    for pool in (T.PPOOL, T.SKIMPOOL, T.CROPPOOL):
        if pool:
            pool.shutdown()
    print("PV_DONE", json.dumps(tally), flush=True)


if __name__ == "__main__":
    main()
