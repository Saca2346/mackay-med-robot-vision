"""8 Dec 2026 (owner): process videos of the AI PC reader in the style of the cloud session's leo_demo_process.mp4.

Each request is run for real first (final flags of 8 Dec: job 103 + --look 1 + 12 OCR processes, + --stop-at-pick 1),
with nothing drawn while the clock runs; the video is then rendered frame by frame (25 fps, 1280 x 720, real speed)
from that run's own log. No narration. Left: the photo with every detected box numbered (thin), the box whose read
ends highlighted, the PICK in green. Right: the program clock, the stage strip (LOOK DETECT CROP ORDER READ DECIDE), the
SKIM panel (the look's skim text of the boxes read first, requested numbers / name in pink), the READ panel (the box
just read, its input size and decision) and events.jsonl (every step with its time stamp in ms).

  OCR_ALGO=HEURISTIC PYTHONPATH=../pylib ~/trse_venv/bin/python process_video_1208.py tasks|leo
  -> out/pv1208/<mode>.mp4 and <mode>_events.jsonl
"""
import json
import os
import subprocess
import sys
import time

from final_1208 import FINAL_FLAGS  # noqa: E402

W, H, FPS = 1280, 720, 25
BG, PANEL, LINE = (29, 24, 21), (38, 32, 28), (70, 62, 56)
WHITE, GREY, GREEN, CYAN, PINK, BLUE = (235, 235, 235), (150, 150, 150), (60, 210, 60), (230, 200, 60), (170, 90, 230), (210, 160, 90)
STAGES = ("LOOK", "DETECT", "CROP", "ORDER", "READ", "DECIDE")


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "tasks"
    here = os.path.dirname(os.path.abspath(__file__))
    sys.argv = ["aipc_main.py", "pv"] + (FINAL_FLAGS + " --stop-at-pick 1 --tag pv1208").split()
    import cv2
    import numpy as np
    import aipc_tasks as T
    F = cv2.FONT_HERSHEY_SIMPLEX
    out_dir = os.path.join(here, "out", "pv1208")
    os.makedirs(out_dir, exist_ok=True)

    if mode == "tasks":
        t3 = {r["id"]: r for r in T.task3_requests()}
        jobs = [("Task 1 - Drive photo", T.SETS["t1_drive"][0], T.SETS["t1_drive"][1], False),
                ("Task 1 - mentor's photo", T.SETS["t1_orig"][0], T.SETS["t1_orig"][1], False),
                ("Task 2 - Drive photo", T.SETS["t2_drive"][0], T.SETS["t2_drive"][1], False)]
        jobs += [(f"Task 3 shelf {k}", t3[k]["photo"], t3[k]["request"], True) for k in ("K04", "K10", "K16", "K21", "K07", "N02")]
        shelf_look = t3["N01"]["photo"]
    else:                                   # Leo's Drive photos: the requests the Drive run chose (lk_drive_1, 8 Dec)
        d = json.load(open(os.path.join(here, "out", "lk_drive_1", "drive.json")))
        base = os.path.join(T.C, "results/drive_photos_20261029/src_photos/main")
        rows = sorted((r for r in d["rows"] if r.get("chosen") and r["chosen"].get("pick_s")), key=lambda r: r["chosen"]["pick_s"])
        jobs = [(f"Leo Drive - {r['photo'][:-4]}", os.path.join(base, r["photo"]), r["chosen"]["request"], False) for r in rows]
        shelf_look = None

    ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}",
                           "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-preset", "veryfast", "-crf", "22",
                           "-pix_fmt", "yuv420p", os.path.join(out_dir, f"{mode}.mp4")], stdin=subprocess.PIPE)
    evlog = open(os.path.join(out_dir, f"{mode}_events.jsonl"), "w")

    def put(img, n=1):
        for _ in range(n):
            ff.stdin.write(img.tobytes())

    def text(img, s, xy, sc=0.5, col=WHITE, th=1):
        cv2.putText(img, s, xy, F, sc, col, th, cv2.LINE_AA)

    def panel(img, x, y, w, h, title):
        cv2.rectangle(img, (x, y), (x + w, y + h), PANEL, -1)
        cv2.rectangle(img, (x, y), (x + w, y + h), LINE, 1)
        text(img, title, (x + 10, y + 20), 0.48, (120, 200, 255))

    # warm-up (the first call builds the GPU kernels), not in the video
    f0 = cv2.imread(jobs[0][1])
    T.WEBCAM_FRAME = jobs[0][3]
    T._CACHE.clear()
    T.read_all(f0, T.boxes(f0), T.parse_request(jobs[0][2]), time.perf_counter())
    time.sleep(2.0)

    shelf_info = None
    for k, (title, photo, rtext, webcam) in enumerate(jobs):
        T.WEBCAM_FRAME = webcam
        if webcam:
            if shelf_info is None:
                shelf_info = T.look(cv2.imread(shelf_look))
            info, src = shelf_info, "N01, another take"
        else:
            info, src = T.look(cv2.imread(photo)), "this photo"
        look_texts = [(e[0], e[2]) for e in T.LOOK]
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
        # ---------------- after the clock: crops for the panels, then the video from the log
        parts = []
        if pick:
            infoc = T.save_parts(f"pv{mode}{k + 1}", pick)
            dd = os.path.join(T.OUT, infoc["crops"]["dir"]) if infoc else ""
            for name in ("product", "brand", "detail", "barcode"):
                p = os.path.join(dd, name + ".png")
                if dd and os.path.exists(p):
                    parts.append((name, cv2.imread(p)))
        reads = sorted(done, key=lambda x: x[2])
        box_img = {}
        for i, _, _, _ in reads:
            c = T.prepare_crops(frame, groups[i], T.cfg)[1]
            if c is not None:
                box_img[i] = cv2.rotate(c, cv2.ROTATE_90_COUNTERCLOCKWISE) if c.shape[0] > c.shape[1] else c
        order = st.get("order") or list(range(len(groups)))
        hits, names = st.get("hits") or [0] * len(groups), st.get("name_seen") or [0] * len(groups)
        # the look's skim text of each request box (the same place), for the SKIM panel
        skim_lines = []
        for i in order[:14]:
            p = np.float32(groups[i].box.poly)
            best = max(look_texts, key=lambda e: T._poly_iou(p, e[0]), default=None)
            txt = best[1] if best is not None and T._poly_iou(p, best[0]) >= 0.6 else ""
            skim_lines.append((i, txt, bool(hits[i]) or bool(names[i])))
        ms = lambda s: int(round(s * 1000))  # noqa: E731
        ev = [(-2, {"t": -1, "event": "look", "boxes": info["boxes"], "look_ms": ms(info["look_s"]), "from": src}),
              (0.0, {"t": 0, "event": "request", "request": rtext}),
              (t_read, {"t": ms(t_read), "event": "photo_read"}),
              (t_det, {"t": ms(t_det), "event": "detect", "boxes": len(groups), "views": 2})]
        if st.get("crop_s") is not None:
            ev.append((t_det + st["crop_s"], {"t": ms(t_det + st["crop_s"]), "event": "crops", "boxes": len(groups)}))
        if t_skim is not None:
            ev.append((t_skim, {"t": ms(t_skim), "event": "order", "first": order[:6], "look_reused": st.get("look_hit")}))
        for i, dd_, t, why in reads:
            ev.append((t, {"t": ms(t), "event": "read", "box": i, "decision": str(dd_), "reason": (why or "")[:60]}))
        if pick:
            ev.append((pick[1], {"t": ms(pick[1]), "event": "pick", "box": pick[0], "outline_ms": ms(st.get("snap_s") or 0),
                                 "crops_ms": ms(st.get("crops_s") or 0)}))
            if st.get("stopped_at_pick"):
                ev.append((pick[1], {"t": ms(pick[1]), "event": "stop", "reads_dropped": st["stopped_at_pick"]}))
        else:
            ev.append((t_end, {"t": ms(t_end), "event": "none", "reason": "no box with two sources"}))
        ev.sort(key=lambda x: x[0])
        for _, e in ev:
            evlog.write(json.dumps({"request": rtext, "photo": os.path.basename(photo), **e}) + "\n")
        print(f"[{k + 1}/{len(jobs)}] {title} | {rtext} | " + (f"PICK box {pick[0]} {pick[1]:.3f} s" if pick else "none")
              + f" | {len(groups)} boxes", flush=True)

        # photo layout
        s = min(600 / frame.shape[1], 640 / frame.shape[0])
        ph = cv2.resize(frame, (int(frame.shape[1] * s), int(frame.shape[0] * s)), interpolation=cv2.INTER_AREA)
        px, py = 12 + (600 - ph.shape[1]) // 2, 66
        polys = [np.int32(np.rint(np.float32(g.box.poly) * s + [px, py])) for g in groups]
        pick_poly = np.int32(np.rint(np.float32(T.SNAPPED.get(pick[0], groups[pick[0]].box.poly)) * s + [px, py])) if pick else None

        def render(now, phase):
            img = np.full((H, W, 3), BG, np.uint8)
            text(img, "REQUEST", (14, 20), 0.42, GREY)
            text(img, rtext, (14, 48), 0.72, WHITE, 2)
            text(img, title, (360, 20), 0.42, GREY)
            img[py:py + ph.shape[0], px:px + ph.shape[1]] = ph
            last = [e for t, e in ev if 0 <= t <= now and e["event"] == "read"]
            cur = last[-1]["box"] if last and phase == "run" else None
            for i, q in enumerate(polys):   # 9 Dec (owner): no white boxes; only the box being read (pink) and the PICK
                if cur != i:
                    continue
                cv2.polylines(img, [q], True, PINK, 2, cv2.LINE_AA)
                c = q.mean(axis=0).astype(int)
                x0 = int(q[:, 0].min())
                cv2.rectangle(img, (max(px, x0 - 20), c[1] - 9), (max(px, x0 - 20) + 19, c[1] + 7), (20, 20, 20), -1)
                text(img, str(i), (max(px, x0 - 19), c[1] + 4), 0.38, PINK)
            if pick and now >= pick[1] and phase == "run":
                cv2.polylines(img, [pick_poly], True, GREEN, 3, cv2.LINE_AA)
            # right side
            rx = 630
            text(img, "t", (rx + 270, 20), 0.42, GREY)
            tt = "look" if phase == "look" else f"{min(max(0.0, now), (pick[1] if pick else t_end)):.2f} s"
            text(img, tt, (rx + 255, 52), 0.8, WHITE, 2)
            text(img, f"{len(groups)} boxes | OCR GPU x12 | YOLO26s-OBB x2", (rx, 20), 0.42, GREY)
            active = ("LOOK" if phase == "look" else "DETECT" if now < t_det else "CROP" if now < t_det + (st.get("crop_s") or 0)
                      else "ORDER" if t_skim is not None and now < t_skim else "DECIDE" if (pick and now >= pick[1]) or now >= t_end
                      else "READ")
            for j, name in enumerate(STAGES):
                x = rx + 400 + (j % 3) * 82
                y = 10 + (j // 3) * 26
                on = name == active
                cv2.rectangle(img, (x, y), (x + 76, y + 22), (200, 150, 60) if on else PANEL, -1)
                cv2.rectangle(img, (x, y), (x + 76, y + 22), LINE, 1)
                text(img, name, (x + 8, y + 16), 0.42, (20, 20, 20) if on else GREY)
            # SKIM / ORDER panel
            panel(img, rx, 66, 640, 176, f"SKIM (look, before the request: {info['look_s'] * 1000:.0f} ms)   ORDER")
            for j, (i, txt, hit) in enumerate(skim_lines[:12]):
                y = 100 + j * 12
                if phase == "run" and t_skim is not None and now >= t_skim:
                    text(img, f"{j + 1:>2}. box {i:>2}", (rx + 10, y), 0.36, GREEN if hit else GREY)
                text(img, txt[:62], (rx + 110, y), 0.36, PINK if hit else (205, 205, 205))
            # READ panel
            panel(img, rx, 250, 640, 132, "READ")
            if last:
                e = last[-1]
                bi = box_img.get(e["box"])
                dec = e["decision"]
                col = GREEN if dec == "match" else (120, 170, 255) if dec in ("needs_confirmation", "candidate") else GREY
                text(img, f"box #{e['box']}   t={e['t']} ms   {dec}", (rx + 70, 270), 0.45, col)
                if bi is not None:
                    sc = min(600 / bi.shape[1], 80 / bi.shape[0])
                    r = cv2.resize(bi, (max(1, int(bi.shape[1] * sc)), max(1, int(bi.shape[0] * sc))), interpolation=cv2.INTER_AREA)
                    img[290:290 + r.shape[0], rx + 10:rx + 10 + r.shape[1]] = r
                    text(img, f"input {bi.shape[1]}x{bi.shape[0]}", (rx + 470, 270), 0.4, GREY)
            # events.jsonl
            panel(img, rx, 390, 640, 320 if not (pick and now >= pick[1]) else 200, "events.jsonl")
            shown = [e for t, e in ev if t < 0 or (phase == "run" and t <= now)]
            nmax = 21 if not (pick and now >= pick[1]) else 12
            for j, e in enumerate(shown[-nmax:]):
                s_ = json.dumps(e)
                col = GREEN if e["event"] == "pick" else (120, 170, 255) if e["event"] == "look" else (200, 200, 200)
                text(img, s_[:96], (rx + 8, 430 + j * 13), 0.33, col)
            if pick and now >= pick[1] and phase == "run" and parts:
                for j, (name, im) in enumerate(parts[:4]):
                    x = rx + j * 160
                    text(img, name, (x + 4, 612), 0.38, GREEN)
                    sc = min(150 / im.shape[1], 80 / im.shape[0])
                    r = cv2.resize(im, (max(1, int(im.shape[1] * sc)), max(1, int(im.shape[0] * sc))), interpolation=cv2.INTER_AREA)
                    img[620:620 + r.shape[0], x + 4:x + 4 + r.shape[1]] = r
            if phase == "run" and ((pick and now >= pick[1]) or (not pick and now >= t_end)):
                msg = f"PICK box {pick[0]}  {pick[1]:.2f} s" if pick else f"no box verified  ({t_end:.2f} s)"
                text(img, msg, (14, 712), 0.6, GREEN if pick else (120, 170, 255), 2)
            return img

        put(render(0, "look"), int(1.2 * FPS))
        end = (pick[1] if pick else t_end) + 0.05
        n = int(end * FPS) + 1
        for f in range(n):
            put(render(f / FPS, "run"))
        put(render(end + 1, "run"), int(3.0 * FPS))
    evlog.close()
    ff.stdin.close()
    ff.wait()
    for pool in (T.PPOOL, T.SKIMPOOL, T.CROPPOOL):
        if pool:
            pool.shutdown()
    print("PV_DONE", mode, flush=True)


if __name__ == "__main__":
    main()
