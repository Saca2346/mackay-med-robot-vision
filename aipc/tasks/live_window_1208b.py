"""8 Dec 2026 (owner): process video of the AI PC reader with what happens behind the screen, time-stamped.

Final flags of 8 Dec (final_1208.py: job 103 + --look 1 + 12 OCR processes) + --stop-at-pick 1 (box reads not started
yet are dropped once the PICK is made). Nothing is drawn while the clock runs (drawing slowed the run); only the green
PICK outline is drawn, no other box. After each request the run is replayed at real speed from its own log: the photo
on the left, the green box at its PICK time, and on the right every step with the program's own time stamp (look
before the request, photo read, detection, crops, reading order, each box's read with its decision, PICK, crops).
No narration. Nothing is written outside out/live1208b/.

  OCR_ALGO=HEURISTIC PYTHONPATH=../pylib ~/trse_venv/bin/python live_window_1208b.py
"""
import os
import sys
import time

from final_1208 import FINAL_FLAGS  # noqa: E402

FLAGS = (FINAL_FLAGS + " --stop-at-pick 1 --tag live1208b").split()
WIN, CW, CH, PW = "AI PC reader", 1920, 1080, 1120


def short(d, why):
    d = {"match": "MATCH", "ignored": "other identity", "needs_confirmation": "1 source only",
         "candidate": "1 source only", "expired": "expired"}.get(str(d), str(d))
    why = (why or "").replace("\n", " ")
    return d, why[:48]


def main():
    sys.argv = ["aipc_main.py", "live_window"] + FLAGS
    import cv2
    import numpy as np
    cv2.namedWindow(WIN, cv2.WINDOW_AUTOSIZE | cv2.WINDOW_GUI_NORMAL)
    cv2.moveWindow(WIN, 0, 0)
    font = cv2.FONT_HERSHEY_SIMPLEX
    blank = np.full((CH, CW, 3), (34, 30, 29), np.uint8)
    cv2.imshow(WIN, blank)
    cv2.waitKey(300)
    import aipc_tasks as T

    t3 = {r["id"]: r for r in T.task3_requests()}
    jobs = [("Task 1 - Drive photo", T.SETS["t1_drive"][0], T.SETS["t1_drive"][1], False),
            ("Task 1 - mentor's photo", T.SETS["t1_orig"][0], T.SETS["t1_orig"][1], False),
            ("Task 2 - Drive photo", T.SETS["t2_drive"][0], T.SETS["t2_drive"][1], False)]
    jobs += [(f"Task 3 - shelf, {k}", t3[k]["photo"], t3[k]["request"], True)
             for k in ("K04", "K10", "K16", "K21", "K07", "N02")]
    shelf_look = t3["N01"]["photo"]

    def frame_img(photo_img, pick_poly=None):
        vis = photo_img.copy()
        if pick_poly is not None:
            t = max(3, photo_img.shape[1] // 300)
            cv2.polylines(vis, [np.rint(pick_poly).astype(np.int32)], True, (60, 220, 0), t, cv2.LINE_AA)
        s = min((PW - 40) / vis.shape[1], (CH - 140) / vis.shape[0])
        return cv2.resize(vis, (int(vis.shape[1] * s), int(vis.shape[0] * s)), interpolation=cv2.INTER_AREA)

    def draw(title, line1, col, photo_small, log, crops=()):
        c = blank.copy()
        cv2.putText(c, title, (24, 46), font, 1.0, (190, 196, 204), 2, cv2.LINE_AA)
        cv2.putText(c, line1, (24, 94), font, 1.0, col, 2, cv2.LINE_AA)
        x0 = 20 + (PW - 40 - photo_small.shape[1]) // 2
        c[120:120 + photo_small.shape[0], x0:x0 + photo_small.shape[1]] = photo_small
        lx = PW + 10
        cv2.putText(c, "behind the screen (program clock)", (lx, 46), font, 0.75, (150, 150, 150), 2, cv2.LINE_AA)
        for k, (txt, colr) in enumerate(log[-26:]):
            cv2.putText(c, txt[:62], (lx, 90 + k * 26), font, 0.56, colr, 1, cv2.LINE_AA)
        for j, (label, im) in enumerate(crops[:4]):
            x, y, w, h = lx + (j % 2) * 395, 790 + (j // 2) * 140, 380, 104
            cv2.putText(c, label, (x, y + 20), font, 0.6, (124, 198, 126), 1, cv2.LINE_AA)
            sc = min(w / im.shape[1], h / im.shape[0])
            r = cv2.resize(im, (max(1, int(im.shape[1] * sc)), max(1, int(im.shape[0] * sc))), interpolation=cv2.INTER_AREA)
            c[y + 28:y + 28 + r.shape[0], x:x + r.shape[1]] = r
        cv2.imshow(WIN, c)
        cv2.waitKey(1)

    def hold(sec):
        end = time.time() + sec
        while time.time() < end:
            cv2.waitKey(30)

    f0 = cv2.imread(jobs[0][1])                       # warm-up (builds the GPU kernels), not shown as a result
    T.WEBCAM_FRAME = False
    T._CACHE.clear()
    T.read_all(f0, T.boxes(f0), T.parse_request(jobs[0][2]), time.perf_counter())
    time.sleep(2.0)                                   # let the warm-up's leftover OCR calls finish
    print("warm-up done", flush=True)

    looked_shelf, shelf_info = False, None
    for k, (title, photo, text, webcam) in enumerate(jobs):
        T.WEBCAM_FRAME = webcam
        if webcam and not looked_shelf:
            shelf_info, looked_shelf = T.look(cv2.imread(shelf_look)), True
            info, src = shelf_info, "N01, another take"
        elif webcam:
            info, src = shelf_info, "N01, another take"
        else:
            info, src = T.look(cv2.imread(photo)), "this photo"
        T._CACHE.clear()
        T.SNAPPED.clear()
        req = T.parse_request(text)
        # ---- the timed run: nothing is drawn while the clock runs
        t0 = time.perf_counter()
        frame = cv2.imread(photo)
        t_read = time.perf_counter() - t0
        groups = T.boxes(frame)
        t_det = time.perf_counter() - t0
        pick, done, t_skim = T.read_all(frame, groups, req, t0)
        t_end = time.perf_counter() - t0
        st = dict(T.STAGE)
        print(f"[{k + 1}/{len(jobs)}] {title} | \"{text}\" | " + (f"PICK box {pick[0]} at {pick[1]:.3f} s" if pick
              else "no box verified") + f" | {len(groups)} boxes | reads done {len(done)} | dropped after PICK "
              f"{st.get('stopped_at_pick', 0)} | look {st.get('look_hit')}/{len(groups)}", flush=True)
        crops = []
        if pick:
            infoc = T.save_parts(f"live{k + 1}", pick)
            d = os.path.join(T.OUT, infoc["crops"]["dir"]) if infoc else ""
            for name in ("product", "brand", "detail", "barcode"):
                p = os.path.join(d, name + ".png")
                if d and os.path.exists(p):
                    crops.append((name, cv2.imread(p)))
        # ---- the log of this run, then a real-speed replay of it
        W, G, Y, B = (225, 225, 225), (60, 220, 0), (0, 210, 255), (200, 160, 110)
        ev = [(-1.0, f"look  {info['boxes']} boxes skimmed ahead in {info['look_s']:.2f} s", B),
              (-1.0, f"      ({src}; before the request, untimed)", B),
              (0.0, "t=0.000  request received, photo read from disk", W),
              (t_read, f"t={t_read:.3f}  photo in memory", W),
              (t_det, f"t={t_det:.3f}  detector: {len(groups)} boxes (2 views merged)", W)]
        if st.get("crop_s") is not None:
            ev.append((t_det + st["crop_s"], f"t={t_det + st['crop_s']:.3f}  every box cut and straightened", W))
        if t_skim is not None:
            ev.append((t_skim, f"t={t_skim:.3f}  reading order from the look ({st.get('look_hit')}/{len(groups)} "
                               f"reused)", W))
        for i, dd, t, why in sorted(done, key=lambda x: x[2]):
            dec, w = short(dd, why)
            ev.append((t, f"t={t:.3f}  box {i:2d} read: {dec}", G if dec == "MATCH" else Y if "1 source" in dec else W))
        if pick:
            ev.append((pick[1], f"t={pick[1]:.3f}  PICK box {pick[0]}: two sources agree", G))
            if st.get("snap_s") is not None:
                ev.append((pick[1], f"         outline {st['snap_s'] * 1000:.0f} ms, crops {st.get('crops_s', 0) * 1000:.0f} ms"
                                    " (inside the PICK time)", G))
            if st.get("stopped_at_pick"):
                ev.append((pick[1], f"         {st['stopped_at_pick']} box reads not started: dropped", W))
        else:
            ev.append((t_end, f"t={t_end:.3f}  no box verified: no box with two sources", (120, 160, 255)))
        ev.sort(key=lambda x: x[0])
        small0 = frame_img(frame)
        small1 = frame_img(frame, T.SNAPPED.get(pick[0], groups[pick[0]].box.poly)) if pick else small0
        log = [(s, c) for t, s, c in ev if t < 0]
        draw(title, f'"{text}"', (255, 255, 255), small0, log)
        hold(1.2)
        r0, shown = time.perf_counter(), len(log)
        end_t = max(t for t, _, _ in ev)
        while True:
            now = time.perf_counter() - r0
            while shown < len(ev) and ev[shown][0] <= now:
                log.append(ev[shown][1:])
                shown += 1
            if pick and now >= pick[1]:
                draw(title, f'"{text}"  |  PICK  {pick[1]:.2f} s', G, small1, log, crops)
            else:
                draw(title, f'"{text}"  |  t = {min(now, end_t):.2f} s', (255, 255, 255), small0, log)
            if shown >= len(ev) and now > end_t:
                break
            cv2.waitKey(15)
        if not pick:
            draw(title, f'"{text}"  |  no box verified  ({t_end:.2f} s)', (120, 160, 255), small0, log)
        hold(4.0)
    for pool in (T.PPOOL, T.SKIMPOOL, T.CROPPOOL):
        if pool:
            pool.shutdown()


if __name__ == "__main__":
    main()
